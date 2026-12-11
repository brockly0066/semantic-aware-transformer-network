"""PyTorch Semantic-Aware Transformer Network (SATN) and Abstractive Decoder Engine."""

from __future__ import annotations

import gc
import logging
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.config import SATNConfig
from .features import FixedMemoryVectorizer, split_sentences

logger = logging.getLogger(__name__)


class LinguisticFeatureProjector(nn.Module):
    """Projects 16-d linguistic feature vectors into SATN latent space."""

    def __init__(self, in_dim: int = 16, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim // 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim // 2),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )

    def forward(self, ling_feats: torch.Tensor) -> torch.Tensor:
        return self.net(ling_feats)


class NeuralTopicModelHead(nn.Module):
    """Variational Gaussian-Softmax Neural Topic Model inspired by CMTS (Liu et al., 2026)."""

    def __init__(self, bow_dim: int = 1024, hidden_dim: int = 128, num_topics: int = 8) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(bow_dim, hidden_dim),
            nn.ReLU(),
        )
        self.f_mu = nn.Linear(hidden_dim, num_topics)
        self.f_logvar = nn.Linear(hidden_dim, num_topics)
        self.decoder = nn.Linear(num_topics, bow_dim)

    def forward(
        self, bow_x: torch.Tensor, deterministic: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(bow_x)
        mu = self.f_mu(h)
        logvar = self.f_logvar(h).clamp(min=-6.0, max=4.0)
        if deterministic or not self.training:
            z = mu
        else:
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        theta = F.softmax(z, dim=-1)
        recon_logits = self.decoder(theta)
        return theta, recon_logits


class SemanticAwareAttention(nn.Module):
    """Multi-Head Semantic-Aware Attention modulating token/segment interactions by salience."""

    def __init__(self, hidden_dim: int = 256, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.salience_gate = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(torch.tensor(1.25))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, x: torch.Tensor, ling_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, N, D) segment/token representations
            ling_emb: (B, N, D) projected linguistic features
        Returns:
            context: (B, N, D) semantic-aware attended representations
            salience_scores: (B, N) normalized salience scores in [0, 1]
        """
        bsz, seq_len, _ = x.shape
        fused = x + 0.35 * ling_emb
        salience = self.salience_gate(fused).squeeze(-1)  # (B, N)

        q = self.q_proj(fused).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(fused).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Semantic bias boosts attention toward high-salience key positions
        salience_bias = self.gamma * salience.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
        attn_weights = F.softmax(scores + salience_bias, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attended = torch.matmul(attn_weights, v)
        attended = attended.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_dim)
        out = self.norm(x + self.out_proj(attended))
        return out, salience


class ClusterPatternLayer(nn.Module):
    """ClusterBART-inspired latent cluster separation (Jo et al., 2023).

    Applies:
      1. Salience partition into C_p (salient) and C_n (non-salient)
      2. Cluster generation via w-scaling (w = -1.0 separates salient cluster)
      3. Cluster-wise z-score normalization
      4. Cluster shrinking toward cluster centroids by ratio m:n
    """

    def __init__(
        self,
        reflection_weight: float = -1.0,
        shrink_ratio: float = 0.25,
        salient_ratio: float = 0.55,
    ) -> None:
        super().__init__()
        self.reflection_weight = reflection_weight
        self.shrink_ratio = shrink_ratio
        self.salient_ratio = salient_ratio

    def forward(
        self, vectors: torch.Tensor, salience_scores: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            vectors: (B, N, D)
            salience_scores: (B, N)
        Returns:
            clustered_vectors: (B, N, D)
            salient_mask: (B, N) boolean mask for C_p
        """
        bsz, seq_len, dim = vectors.shape
        if seq_len <= 1:
            return vectors, torch.ones((bsz, seq_len), dtype=torch.bool, device=vectors.device)

        k_salient = max(1, min(seq_len, int(math.ceil(seq_len * self.salient_ratio))))
        topk_idx = torch.topk(salience_scores, k=k_salient, dim=-1).indices
        salient_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=vectors.device)
        salient_mask.scatter_(1, topk_idx, True)

        # Step 1: w-scaling on salient C_p
        scale = torch.where(
            salient_mask.unsqueeze(-1),
            torch.full((bsz, seq_len, 1), self.reflection_weight, device=vectors.device, dtype=vectors.dtype),
            torch.ones((bsz, seq_len, 1), device=vectors.device, dtype=vectors.dtype),
        )
        gen_vecs = vectors * scale

        # Step 2 & 3: Cluster normalization & shrinking per cluster C_p and C_n
        out = gen_vecs.clone()
        for b in range(bsz):
            for mask in (salient_mask[b], ~salient_mask[b]):
                if not mask.any():
                    continue
                cluster_pts = gen_vecs[b, mask]
                mean = cluster_pts.mean(dim=0, keepdim=True)
                if cluster_pts.shape[0] > 1:
                    std = cluster_pts.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-4)
                    normed = (cluster_pts - mean) / std
                else:
                    normed = cluster_pts - mean
                centroid = normed.mean(dim=0, keepdim=True)
                shrunk = normed - self.shrink_ratio * (normed - centroid)
                out[b, mask] = shrunk

        return out, salient_mask


class SemanticAwareTransformerNetwork(nn.Module):
    """Unified SATN Encoder Network combining Linguistic Features, NTM, Semantic Attention & Clustering."""

    def __init__(self, cfg: SATNConfig, input_vec_dim: int = 1024) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_proj = nn.Sequential(
            nn.Linear(input_vec_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.hidden_dim),
        )
        self.ling_proj = LinguisticFeatureProjector(
            in_dim=cfg.linguistic_feature_dim, hidden_dim=cfg.hidden_dim
        )
        self.ntm = NeuralTopicModelHead(
            bow_dim=input_vec_dim, hidden_dim=128, num_topics=cfg.num_latent_topics
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=cfg.num_attention_heads,
            dim_feedforward=cfg.hidden_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.semantic_attention = SemanticAwareAttention(
            hidden_dim=cfg.hidden_dim, num_heads=cfg.num_attention_heads
        )
        self.cluster_layer = ClusterPatternLayer(
            reflection_weight=cfg.cluster_reflection_weight,
            shrink_ratio=cfg.cluster_shrink_ratio,
            salient_ratio=cfg.salient_ratio_lambda,
        )
        self.alpha = cfg.semantic_alpha
        self.beta = cfg.semantic_beta

    def forward(
        self, bow_t: torch.Tensor, ling_t: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Differentiable forward pass returning salience, embeddings, topics, and clusters."""
        h_in = self.input_proj(bow_t)
        h_ling = self.ling_proj(ling_t)
        h_enc = self.transformer_encoder(h_in + 0.25 * h_ling)
        h_sem, neural_salience = self.semantic_attention(h_enc, h_ling)

        doc_vec = F.normalize(h_sem.mean(dim=1, keepdim=True), dim=-1)
        seg_vecs = F.normalize(h_sem, dim=-1)
        f_text = (seg_vecs * doc_vec).sum(dim=-1)  # (B, N)

        theta_segs, recon_logits = self.ntm(bow_t, deterministic=not self.training)
        theta_doc = F.normalize(theta_segs.mean(dim=1, keepdim=True), dim=-1)
        f_topic = (F.normalize(theta_segs, dim=-1) * theta_doc).sum(dim=-1)  # (B, N)

        dual_match = self.alpha * f_text + self.beta * f_topic
        clustered_vecs, salient_mask = self.cluster_layer(h_sem, neural_salience)

        return {
            "salience": neural_salience,
            "dual_match": dual_match,
            "clustered_vecs": clustered_vecs,
            "salient_mask": salient_mask,
            "theta": theta_segs,
            "recon_logits": recon_logits,
            "h_sem": h_sem,
        }

    @torch.no_grad()
    def score_segments(
        self,
        bow_vectors: np.ndarray,
        ling_features: np.ndarray,
        heuristic_scores: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute SATN dual-semantic matching & attention salience scores for segments."""
        if len(bow_vectors) == 0:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=bool)

        device = next(self.parameters()).device
        bow_t = torch.from_numpy(bow_vectors).to(device=device, dtype=torch.float32).unsqueeze(0)
        ling_t = torch.from_numpy(ling_features).to(device=device, dtype=torch.float32).unsqueeze(0)

        out = self.forward(bow_t, ling_t)
        dual_norm = torch.sigmoid(out["dual_match"]).squeeze(0)
        neural_salience = out["salience"].squeeze(0)
        salient_mask = out["salient_mask"].squeeze(0)

        combined = (
            0.35 * heuristic_scores
            + 0.30 * dual_norm.cpu().numpy()
            + 0.35 * neural_salience.cpu().numpy()
        )
        return combined.astype(np.float32), salient_mask.cpu().numpy()


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(requested)


class AbstractiveSummarizerEngine:
    """Wraps PyTorch SATN + Pretrained Transformer Decoder (with fast offline fusion fallback)."""

    def __init__(self, cfg: SATNConfig) -> None:
        self.cfg = cfg
        self.device = _resolve_device(cfg.device)
        self.satn_net = SemanticAwareTransformerNetwork(cfg, input_vec_dim=1024).to(self.device)
        self.trained_checkpoint_loaded: bool = False
        self.trained_datasets: list[str] = []
        ckpt = Path(cfg.checkpoint_path)
        if ckpt.exists():
            try:
                state = torch.load(ckpt, map_location=self.device, weights_only=True)
                self.satn_net.load_state_dict(state["model_state_dict"])
                self.trained_checkpoint_loaded = True
                self.trained_datasets = list(state.get("datasets_used", []))
            except Exception as exc:
                logger.warning("Failed to load SATN checkpoint %s: %s", ckpt, exc)
        self.satn_net.eval()

        self._tokenizer: Any = None
        self._seq2seq: Any = None
        self._loaded_model_name: str = ""
        self._backend_status: str = "uninitialized"
        self._load_attempted: bool = False

    @property
    def backend_name(self) -> str:
        return self._backend_status

    def ensure_decoder_loaded(
        self, use_neural_decoder: bool = True, model_name: str | None = None
    ) -> bool:
        """Lazily load pretrained Transformer abstractive decoder (local cache first)."""
        if not use_neural_decoder:
            self._backend_status = "satn-semantic-fusion"
            return False

        target_model = (model_name or self.cfg.backbone_model_name).strip()
        if self._seq2seq is not None and self._loaded_model_name == target_model:
            return True
        if self._load_attempted and self._loaded_model_name == target_model and self._seq2seq is None:
            return False

        # Release previous decoder weights before swapping on 8GB RAM machines
        if self._seq2seq is not None and self._loaded_model_name != target_model:
            self._seq2seq = None
            self._tokenizer = None
            gc.collect()

        self._loaded_model_name = target_model
        self._load_attempted = True
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    target_model, local_files_only=True
                )
                self._seq2seq = AutoModelForSeq2SeqLM.from_pretrained(
                    target_model, local_files_only=True
                )
            except Exception:
                if not self.cfg.allow_model_download:
                    raise
                self._tokenizer = AutoTokenizer.from_pretrained(
                    target_model, local_files_only=False
                )
                self._seq2seq = AutoModelForSeq2SeqLM.from_pretrained(
                    target_model, local_files_only=False
                )

            target_dev = torch.device("cpu") if os.getenv("SATN_DECODER_CPU", "0") == "1" else self.device
            self._seq2seq.to(target_dev)
            self._seq2seq.eval()
            self._backend_status = f"SATN + {target_model}"
            logger.info("Loaded neural decoder %s on %s", target_model, target_dev)
            return True
        except Exception as exc:
            logger.warning(
                "Pretrained Transformer decoder unavailable (%s). Using SATN-Semantic-Fusion fallback.",
                exc,
            )
            self._backend_status = "satn-semantic-fusion (offline fallback)"
            return False

    def summarize_text_block(
        self,
        text: str,
        target_min_words: int = 45,
        target_max_words: int = 160,
        use_neural_decoder: bool = True,
        key_concepts: list[str] | None = None,
        num_beams: int = 4,
        text_type: str = "article",
        model_name: str | None = None,
    ) -> str:
        """Generate an abstractive summary for a single bounded block."""
        cleaned = text.strip()
        if not cleaned:
            return ""
        word_count = len(cleaned.split())
        # Only return text as-is when it is too short to compress at all (a few words).
        # Previously anything <=45 words was returned verbatim, giving 100% copy overlap.
        if word_count < 12:
            return cleaned
        is_short_input = word_count <= 60 and target_min_words <= 22

        if self.ensure_decoder_loaded(use_neural_decoder=use_neural_decoder, model_name=model_name):
            try:
                if is_short_input:
                    # Headline-style compression for short/single-sentence inputs
                    min_toks = max(6, int(word_count * 0.25))
                    max_toks = max(min_toks + 8, int(word_count * 0.65))
                    num_beams = max(num_beams, 4)
                else:
                    # Dynamic token budget scaling bounded cleanly to preserve multi-paragraph facts
                    scaled_min = max(target_min_words, int(word_count * 0.34))
                    min_toks = max(18, min(scaled_min, int(word_count * 0.72)))
                    max_toks = max(
                        min_toks + 36,
                        min(max(target_max_words + 60, int(word_count * 0.65)), int(word_count * 1.15)),
                    )
                return self._generate_with_transformer(
                    cleaned,
                    min_len=min_toks,
                    max_len=max_toks,
                    num_beams=num_beams,
                    text_type=text_type,
                )
            except Exception as exc:
                logger.warning("Transformer generation failed (%s); falling back to fusion.", exc)

        return self._generate_satn_fusion(
            cleaned, target_max_words=target_max_words, key_concepts=key_concepts
        )

    @staticmethod
    def _build_instruction_prefix(text_type: str) -> str:
        if text_type == "academic_scientific":
            return (
                "Summarize the main purpose, proposed architecture and methods, scope, and key conclusions "
                "of this document in clear prose without focusing on raw table scores:\n\n"
            )
        if text_type == "healthcare_clinical":
            return "Summarize the clinical findings, diagnosis, treatment plan, and outcomes accurately:\n\n"
        if text_type == "legal_financial":
            return "Summarize the key provisions, risks, obligations, and financial takeaways accurately:\n\n"
        return "Write a concise, factually accurate summary of the main ideas and key details:\n\n"

    @staticmethod
    def _postprocess_summary(text: str, text_type: str = "article") -> str:
        """Fix punctuation spacing, convert first-person academic phrasing, and trim cutoffs."""
        cleaned = re.sub(r"\s+([.,!?;:])", r"\1", text.strip())
        # Strip any residual bracketed citation tags like [22]
        cleaned = re.sub(r"\s*\[\d+(?:\s*[,–\-]\s*\d+)*\]", "", cleaned)
        # Enforce space after sentence-ending periods (protecting decimals like 37.76 and URLs/extensions)
        cleaned = re.sub(r"([.!?])([A-Z][a-z])", r"\1 \2", cleaned)
        if text_type == "academic_scientific":
            # Convert first-person academic phrasing to objective third-person style
            replacements = (
                (r"\bWe propose\b", "The authors propose"),
                (r"\bwe propose\b", "the authors propose"),
                (r"\bWe introduce\b", "The authors introduce"),
                (r"\bwe introduce\b", "the authors introduce"),
                (r"\bWe evaluate\b", "The authors evaluate"),
                (r"\bwe evaluate\b", "the authors evaluate"),
                (r"\bWe present\b", "The authors present"),
                (r"\bwe present\b", "the authors present"),
                (r"\bWe also ([a-z]+)\b", r"The authors also \1"),
                (r"\bwe also ([a-z]+)\b", r"the authors also \1"),
                (r"\bOur proposed\b", "The proposed"),
                (r"\bour proposed\b", "the proposed"),
                (r"\bOur method\b", "The proposed method"),
                (r"\bOur framework\b", "The proposed framework"),
                (r"\bOur model\b", "The proposed model"),
                (r"\bOur results\b", "The experimental results"),
                (r"\bOur work\b", "This work"),
            )
            for pat, repl in replacements:
                cleaned = re.sub(pat, repl, cleaned)

        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        # Fix missing space after hyphens ("illicit- pattern" -> "illicit-pattern") and glued function words
        cleaned = re.sub(r"([a-zA-Z0-9])-\s+([a-zA-Z])", r"\1-\2", cleaned)
        cleaned = re.sub(r"\bAMl\b", "AML", cleaned)
        # Remove stray period before lowercase word (e.g. "48. kilobits" or "quantum. entanglement")
        cleaned = re.sub(
            r"(?<!e\.g)(?<!i\.e)(?<!etc)(?<!vs)(?<!al)\b([a-zA-Z0-9-]{2,})\.\s+([a-z])",
            r"\1 \2",
            cleaned,
        )
        # Remove broken periods right after dangling articles or prepositions (e.g. "the. Rich", "for. POS")
        cleaned = re.sub(
            r"\b(the|a|an|for|of|in|on|at|to|by|with|and|or|as|from|into|using)\.\s+",
            r"\1 ",
            cleaned,
            flags=re.IGNORECASE,
        )
        # Split accidental CamelCase token merges (e.g. "fieldQuantumEntanglement") while protecting known brands
        _protected_camel = {
            "CycloneGrid", "MedFuse", "FusionNet", "DistilBART", "PyTorch",
            "TensorFlow", "OpenAI", "DeepMind", "GitHub", "YouTube", "JavaScript",
        }
        cleaned = re.sub(
            r"\b[A-Za-z0-9-]*[a-z][A-Z][A-Za-z0-9]*\b",
            lambda m: (
                m.group(0)
                if any(p in m.group(0) for p in _protected_camel)
                else re.sub(r"([a-z])([A-Z])", r"\1 \2", m.group(0))
            ),
            cleaned,
        )
        cleaned = re.sub(
            r"\b(when|while|after|before|with|from|into|across|upon|over|by)"
            r"(processing|analyzing|evaluating|screening|training|testing|using|running|handling|modulating|decoding|encoding|learning|computing|combining|generating|reducing|improving)\b",
            r"\1 \2",
            cleaned,
            flags=re.IGNORECASE,
        )
        # Fix missing space between word and decimal/percent or known glued subwords
        cleaned = re.sub(r"\b([a-z]{2,})(\d+(?:\.\d+)?)", r"\1 \2", cleaned)
        cleaned = re.sub(
            r"\b(increased|decreased|reduced|improved|achieved|handle)(true|false|morphological)\b",
            r"\1 \2",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\b(combined|total|allocated|installed|peak|annual|daily|average|grid|solar|wind|battery|storage|power|energy|water|carbon|thermal|coastal|regional|national|global)"
            r"(capacity|output|demand|supply|load|consumption|generation|efficiency|latency|throughput|accuracy|precision|recall|bandwidth|threshold|coverage|reduction|production|losses|emissions)\b",
            r"\1 \2",
            cleaned,
            flags=re.IGNORECASE,
        )
        # Clean double punctuation artifacts such as ",." or ";." or ".,"
        cleaned = re.sub(r"[,;:]+\s*\.", ".", cleaned)
        cleaned = re.sub(r"\.\s*,", ".", cleaned)
        cleaned = re.sub(r"(?<!\.)\.{2}(?!\.)", ".", cleaned)
        # Restore leading article on bare collective/team nouns at sentence start
        cleaned = re.sub(
            r"(^|[.!?]\s+)(Engineering team|Research team|Clinical team|Audit team|Development team)\b",
            lambda m: f"{m.group(1)}The {m.group(2).lower()}",
            cleaned,
        )
        # Lowercase common non-proper nouns mistakenly capitalized mid-sentence
        cleaned = re.sub(
            r"([a-z,;]\s|-)(Compliance|Escrow|Parser|Rulebook|Jurisdiction|Alerts|Accounts|Monitoring|Transactions|Deployment|Architecture|Framework|Greens|Quantum|Entanglement|Bombers|Key)\b",
            lambda m: f"{m.group(1)}{m.group(2).lower()}",
            cleaned,
        )
        # Capitalize the first character of each sentence cleanly
        cleaned = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), cleaned)
        # Remove adjacent case-insensitive duplicated tokens (e.g. "mt5 mT5" -> "mT5")
        cleaned = re.sub(r"\b([A-Za-z0-9\-]+)\s+\1\b", r"\1", cleaned, flags=re.IGNORECASE)
        if not cleaned:
            return ""
        # Trim back to final complete sentence boundary (protecting decimals like 4.2 or 37.76)
        sent_ends = [m.start() for m in re.finditer(r"[.!?](?!\d)(?=\s|$|[\"')])", cleaned)]
        if cleaned[-1] not in ".!?\"')":
            valid = [pos for pos in sent_ends if pos >= max(20, int(len(cleaned) * 0.35))]
            if valid:
                cleaned = cleaned[: valid[-1] + 1].strip()
            else:
                cleaned = cleaned.rstrip(",;:- ") + "."
            sent_ends = [m.start() for m in re.finditer(r"[.!?](?!\d)(?=\s|$|[\"')])", cleaned)]

        # Drop incomplete trailing fragments like "...allocated 4." when a preceding complete sentence exists
        if len(sent_ends) >= 2:
            prev_end = sent_ends[-2]
            tail_sent = cleaned[prev_end + 1 :].strip()
            if (
                re.search(r"\b(?:allocated|including|between|around|nearly|about|up to|at|for|of|with|by)\s+\d{1,3}\.?$", tail_sent, flags=re.IGNORECASE)
                or len(tail_sent.split()) <= 2
            ):
                cleaned = cleaned[: prev_end + 1].strip()
        return cleaned

    @torch.no_grad()
    def _generate_with_transformer(
        self,
        text: str,
        min_len: int,
        max_len: int,
        num_beams: int = 4,
        text_type: str = "article",
        length_penalty: float = 1.2,
        no_repeat_ngram_size: int = 4,
        encoder_no_repeat_ngram_size: int = 6,
    ) -> str:
        assert self._tokenizer is not None and self._seq2seq is not None
        model_device = next(self._seq2seq.parameters()).device
        max_input_tokens = min(1024, getattr(self._tokenizer, "model_max_length", 1024))
        if max_input_tokens > 4096:
            max_input_tokens = 1024

        prompt_text = text
        active_name = self._loaded_model_name or self.cfg.backbone_model_name
        if "t5" in active_name.lower():
            max_input_tokens = min(max_input_tokens, 512)
            prompt_text = f"{self._build_instruction_prefix(text_type)}{text}"

        inputs = self._tokenizer(
            prompt_text,
            max_length=max_input_tokens,
            truncation=True,
            return_tensors="pt",
        ).to(model_device)

        output_ids = self._seq2seq.generate(
            **inputs,
            min_length=min_len,
            max_length=max_len,
            num_beams=num_beams,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            encoder_no_repeat_ngram_size=encoder_no_repeat_ngram_size,
            repetition_penalty=1.18,
            early_stopping=True,
        )
        decoded = self._tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        return self._postprocess_summary(decoded, text_type=text_type)

    def _generate_satn_fusion(
        self,
        text: str,
        target_max_words: int = 140,
        key_concepts: list[str] | None = None,
    ) -> str:
        """SATN semantic-aware sentence selection + syntactic compression fallback."""
        sentences = split_sentences(text)
        if len(sentences) <= 2:
            return " ".join(sentences)

        vectorizer = FixedMemoryVectorizer(n_features=1024)
        bow = vectorizer.encode_texts(sentences)
        n = len(sentences)
        ling = np.stack(
            [
                FixedMemoryVectorizer.extract_linguistic_features(
                    s, position_ratio=i / max(n - 1, 1)
                )
                for i, s in enumerate(sentences)
            ],
            axis=0,
        )
        heur = np.array([FixedMemoryVectorizer.heuristic_salience(f) for f in ling], dtype=np.float32)
        if key_concepts:
            lc = [c.lower() for c in key_concepts[:15]]
            for i, s in enumerate(sentences):
                sl = s.lower()
                bonus = sum(0.04 for c in lc if c in sl)
                heur[i] = min(1.0, heur[i] + min(bonus, 0.2))

        scores, _ = self.satn_net.score_segments(bow, ling, heur)

        # Pick diverse high-scoring sentences via MMR within word budget
        chosen_indices: list[int] = []
        used_words = 0
        remaining = list(range(n))
        while remaining and used_words < target_max_words:
            if not chosen_indices:
                best = max(remaining, key=lambda idx: float(scores[idx]))
            else:
                sel_vecs = bow[chosen_indices]
                best = max(
                    remaining,
                    key=lambda idx: 0.72 * float(scores[idx])
                    - 0.28 * float(np.max(sel_vecs @ bow[idx])),
                )
            sent_words = len(sentences[best].split())
            if chosen_indices and used_words + sent_words > target_max_words + 20:
                remaining.remove(best)
                continue
            chosen_indices.append(best)
            used_words += sent_words
            remaining.remove(best)

        chosen_indices.sort()
        # Clean leading discourse fillers for tighter abstractive-style compression
        compressed: list[str] = []
        for idx in chosen_indices:
            s = re.sub(
                r"^(Additionally|Furthermore|Moreover|In addition|Meanwhile|However),\s+",
                "",
                sentences[idx],
            )
            compressed.append(s[0].upper() + s[1:] if s else s)
        return self._postprocess_summary(" ".join(compressed))
