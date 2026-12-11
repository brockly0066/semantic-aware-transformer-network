"""Joint multi-objective trainer for Semantic-Aware Transformer Network (SATN)."""

from __future__ import annotations

import glob
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rouge_score import rouge_scorer

from app.config import BASE_DIR, CHECKPOINT_DIR, SATNConfig, ensure_runtime_dirs
from app.extractors import classify_text_type, iter_segments_from_file
from .features import FixedMemoryVectorizer, split_sentences
from .model import SemanticAwareTransformerNetwork, _resolve_device

BENCHMARK_DATA_DIR = BASE_DIR / "data" / "benchmarks"


CURATED_TRAINING_CORPUS: list[dict[str, str]] = [
    {
        "domain": "scientific",
        "text": (
            "Text summarization enables efficient extraction of important information from large documents. "
            "Traditional sequence-to-sequence models often struggle with long-range contextual dependencies and redundancy. "
            "This work proposes a Semantic-Aware Transformer Network (SATN) integrated with automated knowledge extraction. "
            "The encoder applies semantic-aware attention over linguistic features to prioritize salient entities and concepts. "
            "In addition, a knowledge module extracts named entities, key phrases, and semantic triples for question answering. "
            "Extensive experiments on CNN/DailyMail, XSum, and Gigaword verify higher ROUGE, BERTScore, and factual consistency."
        ),
        "summary": (
            "The proposed Semantic-Aware Transformer Network (SATN) combines semantic-aware attention with automated "
            "knowledge extraction of entities, key phrases, and triples, improving ROUGE, BERTScore, and factual consistency "
            "on CNN/DailyMail, XSum, and Gigaword."
        ),
    },
    {
        "domain": "healthcare",
        "text": (
            "Metropolitan hospitals deployed an AI clinical decision-support summarizer across 4,200 inpatient discharge records in 2025. "
            "Physicians previously spent an average of 42 minutes auditing longitudinal radiology and lab notes before follow-up care. "
            "By grounding extracted dosage schedules, allergies, and ICD diagnoses directly to source spans, clinicians cut review time by 58 percent. "
            "Pharmacy audits also recorded a 34 percent decrease in medication reconciliation errors across intensive care units. "
            "Hospital leadership plans to expand automated triage integration to six rural clinics next quarter."
        ),
        "summary": (
            "In 2025, metropolitan hospitals deployed a grounded clinical summarizer across 4,200 patient records, reducing "
            "physician chart review time by 58 percent and medication reconciliation errors by 34 percent."
        ),
    },
    {
        "domain": "finance_legal",
        "text": (
            "European financial regulators enacted revised climate disclosure mandates requiring commercial banks to report transition risk exposure quarterly. "
            "Compliance teams must quantify portfolio sensitivity across coastal real estate loans, sovereign bonds, and industrial carbon assets. "
            "Under Section 14 of the directive, institutions face strict statutory penalties if third-party audit trails omit materiality methodology. "
            "Early adopters automated regulatory filing workflows using structured entity extraction, reducing manual audit hours by 45 percent."
        ),
        "summary": (
            "European regulators mandated quarterly climate risk disclosures for banks under strict Section 14 audit rules, "
            "prompting automated entity-extraction compliance workflows that cut manual audit hours by 45 percent."
        ),
    },
    {
        "domain": "energy_technology",
        "text": (
            "Researchers at the National Clean Grid Consortium tested a solid-state sodium battery built for utility-scale solar storage. "
            "Benchmarks showed 94 percent energy retention after 3,500 fast charge cycles without thermal runaway incidents. "
            "Because the electrolyte uses abundant mineral precursors, cell manufacturing costs dropped by 29 percent compared with lithium-iron-phosphate packs. "
            "Regional operators expect commercial deployment to curb evening renewable curtailment by 31 percent across Southwestern substations."
        ),
        "summary": (
            "National Clean Grid Consortium researchers developed a solid-state sodium utility battery retaining 94 percent capacity "
            "over 3,500 cycles at 29 percent lower cost, cutting projected solar curtailment by 31 percent."
        ),
    },
    {
        "domain": "nlp_research",
        "text": (
            "Abstractive neural models frequently hallucinate unsupported numerical values or swap entity roles when condensing long articles. "
            "Cluster-guided architectures separate salient context representations from peripheral background tokens before cross-attention decoding. "
            "Furthermore, pairing transformer hidden states with neural topic distributions reduces cross-paragraph repetition and topic drift. "
            "Post-generation token-level fact checkers compare summary predicates against retrieved evidence passages to detect inconsistencies."
        ),
        "summary": (
            "Combining cluster-guided salience separation, neural topic alignment, and token-level evidence verification reduces "
            "hallucinations and repetition in long-document abstractive summarization."
        ),
    },
    {
        "domain": "economics",
        "text": (
            "Semiconductor foundries expanded capital expenditure across Arizona, Dresden, and Kumamoto during fiscal year 2025. "
            "Extreme ultraviolet lithography systems required for 2-nanometer logic nodes exceed $380 million per scanner. "
            "To offset rising water and power intensity, consortium fabs deployed closed-loop reclamation and onsite microgrids, "
            "cutting municipal water demand by 41 percent across pilot wafer lines."
        ),
        "summary": (
            "Global semiconductor foundries expanded 2nm fab capacity across three regions in 2025 while deploying closed-loop water "
            "reclamation and microgrids that cut municipal water use by 41 percent."
        ),
    },
    {
        "domain": "education_research",
        "text": (
            "Digital library consortia indexed 1.8 million peer-reviewed preprints into structured semantic knowledge graphs for rapid discovery. "
            "Instead of keyword-only search, researchers query extracted subject-relation-object triples linking datasets, baselines, and evaluation metrics. "
            "User studies with 240 graduate students showed 63 percent faster literature synthesis when reading verified abstractive overviews alongside triples."
        ),
        "summary": (
            "Indexing 1.8 million preprints into semantic knowledge graphs with verified abstractive summaries helped 240 researchers "
            "synthesize scientific literature 63 percent faster."
        ),
    },
    {
        "domain": "retail_reviews",
        "text": (
            "Customer feedback analysis across 18,500 medical device reviews highlighted strong satisfaction with battery longevity and quiet pump operation. "
            "However, users repeatedly criticized fragile charging clips and confusing Bluetooth pairing steps in mobile companion apps. "
            "Iterative sentiment-aware summarization consolidated recurring defect phrases into engineering priority clusters for firmware updates."
        ),
        "summary": (
            "Analysis of 18,500 medical device reviews praised battery life and quiet operation while flagging fragile charging clips "
            "and Bluetooth pairing issues for firmware prioritization."
        ),
    },
]


@dataclass
class TrainingReport:
    epochs: int
    samples_used: int
    datasets_used: list[str]
    initial_loss: float
    final_loss: float
    val_rouge_l: float
    checkpoint_path: str
    epoch_history: list[dict[str, float]]


def _build_local_self_supervised_samples(workspace_dir: Path, max_docs: int = 8) -> list[dict[str, str]]:
    """Extract clean real-paper segments from local PDFs/DOCX for domain adaptation."""
    samples: list[dict[str, str]] = []
    files = sorted(
        list(workspace_dir.glob("*.pdf")) + list(workspace_dir.glob("*.docx"))
    )[:max_docs]
    for fp in files:
        if "Abstrat" in fp.name:
            continue
        segs: list[str] = []
        for idx, seg in enumerate(iter_segments_from_file(fp, target_chars=2200, overlap_chars=0)):
            if len(seg.text.split()) >= 80:
                segs.append(seg.text)
            if len(segs) >= 3 or idx >= 6:
                break
        if not segs:
            continue
        combined = " ".join(segs[:2])
        sents = split_sentences(combined)[:10]
        if len(sents) < 4:
            continue
        # Self-supervised pseudo-summary from intro + conclusion-like lead sentences
        pseudo_ref = f"{sents[0]} {sents[-1]}"
        samples.append({"domain": "reference_paper", "text": " ".join(sents), "summary": pseudo_ref})
    return samples


def _load_real_benchmark_training_samples(max_per_dataset: int = 80) -> tuple[list[dict[str, str]], list[str]]:
    """Load real CNN/DailyMail, XSum, and Gigaword training pairs if cached."""
    samples: list[dict[str, str]] = []
    datasets_used: list[str] = []

    mapping = [
        ("CNN/DailyMail", "cnn_dailymail_train.json", "article", "highlights"),
        ("XSum", "xsum_train.json", "document", "summary"),
        ("Gigaword", "gigaword_train.json", "article", "summary"),
    ]
    for label, fname, doc_key, sum_key in mapping:
        fpath = BENCHMARK_DATA_DIR / fname
        if not fpath.exists():
            continue
        rows = json.loads(fpath.read_text(encoding="utf-8"))[:max_per_dataset]
        added = 0
        for r in rows:
            doc = (r.get(doc_key) or "").strip()
            ref = (r.get(sum_key) or "").strip()
            if len(doc.split()) >= 25 and len(ref.split()) >= 5:
                samples.append({"domain": label, "text": doc, "summary": ref})
                added += 1
        if added:
            datasets_used.append(f"{label} ({added})")
    return samples, datasets_used


def _oracle_rouge_labels(sentences: list[str], reference: str, scorer: rouge_scorer.RougeScorer) -> np.ndarray:
    """Compute recall-oriented ROUGE-L oracle labels (Dilawari et al., 2023)."""
    scores = []
    for sent in sentences:
        r = scorer.score(reference, sent)["rougeL"].recall
        scores.append(float(r))
    arr = np.array(scores, dtype=np.float32)
    if arr.max() > 0:
        arr = arr / (arr.max() + 1e-6)
    return arr


def train_satn_model(
    cfg: SATNConfig | None = None,
    epochs: int = 18,
    lr: float = 2e-3,
    seed: int = 42,
) -> TrainingReport:
    """Train SATN (Linguistic Projector + Semantic Attention + Transformer + NTM) and save checkpoint."""
    ensure_runtime_dirs()
    cfg = cfg or SATNConfig()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = _resolve_device(cfg.device)
    model = SemanticAwareTransformerNetwork(cfg, input_vec_dim=1024).to(device)
    vec = FixedMemoryVectorizer(n_features=1024)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    workspace_dir = Path(cfg.checkpoint_path).resolve().parent.parent.parent
    real_samples, datasets_used = _load_real_benchmark_training_samples(max_per_dataset=80)
    local_samples = _build_local_self_supervised_samples(workspace_dir)
    if local_samples:
        datasets_used.append(f"Reference PDFs/DOCX ({len(local_samples)})")
    datasets_used.append(f"Curated Multi-Domain ({len(CURATED_TRAINING_CORPUS)})")
    all_samples = real_samples + CURATED_TRAINING_CORPUS + local_samples

    # Prepare tensors per document
    prepared: list[dict[str, object]] = []
    for item in all_samples:
        sents = split_sentences(item["text"])
        if len(sents) < 3:
            continue
        text_type, _, _ = classify_text_type(item["text"])
        bow = vec.encode_texts(sents)
        n = len(sents)
        ling = np.stack(
            [
                vec.extract_linguistic_features(
                    s, position_ratio=i / max(n - 1, 1), text_type=text_type
                )
                for i, s in enumerate(sents)
            ],
            axis=0,
        )
        oracle = _oracle_rouge_labels(sents, item["summary"], scorer)
        prepared.append(
            {
                "sentences": sents,
                "reference": item["summary"],
                "bow": torch.from_numpy(bow).to(device=device, dtype=torch.float32),
                "ling": torch.from_numpy(ling).to(device=device, dtype=torch.float32),
                "oracle": torch.from_numpy(oracle).to(device=device, dtype=torch.float32),
            }
        )

    split_idx = max(2, int(len(prepared) * 0.8))
    train_set = prepared[:split_idx]
    val_set = prepared[split_idx:] if split_idx < len(prepared) else prepared[-2:]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    history: list[dict[str, float]] = []
    initial_loss = 0.0
    final_loss = 0.0
    best_val_rl = -1.0
    best_state_dict: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_set)
        epoch_loss = 0.0

        for sample in train_set:
            bow_t = sample["bow"].unsqueeze(0)  # (1, N, 1024)
            ling_t = sample["ling"].unsqueeze(0)  # (1, N, 16)
            target = sample["oracle"].unsqueeze(0)  # (1, N)

            optimizer.zero_grad()
            out = model(bow_t, ling_t)
            salience = out["salience"]  # (1, N) in [0, 1]
            dual_match = out["dual_match"]  # (1, N)
            recon_logits = out["recon_logits"]  # (1, N, 1024)

            # 1. Salience regression / BCE alignment to ROUGE-L oracle
            l_sal = F.mse_loss(salience, target) + 0.5 * F.binary_cross_entropy(
                salience.clamp(1e-4, 1.0 - 1e-4), (target >= 0.45).float()
            )

            # 2. CMTS Pairwise Contrastive Margin Loss in Dual Semantic Space
            pos_mask = target >= 0.45
            neg_mask = target < 0.45
            if pos_mask.any() and neg_mask.any():
                pos_mean = dual_match[pos_mask].mean()
                neg_mean = dual_match[neg_mask].mean()
                l_margin = F.relu(0.15 - (pos_mean - neg_mean))
            else:
                l_margin = torch.tensor(0.0, device=device)

            # 3. Neural Topic Model reconstruction loss
            recon_prob = F.normalize(F.relu(recon_logits), dim=-1)
            l_ntm = 1.0 - (recon_prob * bow_t).sum(dim=-1).mean()

            loss = l_sal + 0.4 * l_margin + 0.25 * l_ntm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())

        scheduler.step()
        avg_loss = epoch_loss / max(len(train_set), 1)
        if epoch == 1:
            initial_loss = avg_loss
        final_loss = avg_loss

        # Validation ROUGE-L of top-2 SATN-scored sentences
        model.eval()
        val_rl_scores: list[float] = []
        with torch.no_grad():
            for vs in val_set:
                v_out = model(vs["bow"].unsqueeze(0), vs["ling"].unsqueeze(0))
                comb = (
                    0.65 * v_out["salience"].squeeze(0)
                    + 0.35 * torch.sigmoid(v_out["dual_match"].squeeze(0))
                )
                top2 = torch.topk(comb, k=min(2, len(vs["sentences"]))).indices.tolist()
                top2.sort()
                pred = " ".join(vs["sentences"][idx] for idx in top2)
                val_rl_scores.append(scorer.score(vs["reference"], pred)["rougeL"].fmeasure)

        val_rl = float(sum(val_rl_scores) / max(len(val_rl_scores), 1))
        if val_rl >= best_val_rl:
            best_val_rl = val_rl
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(avg_loss, 4),
                "val_rouge_l": round(val_rl, 4),
            }
        )

    ckpt_path = Path(cfg.checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state_dict or model.state_dict(),
            "epochs": epochs,
            "samples_used": len(prepared),
            "datasets_used": datasets_used,
            "final_loss": round(final_loss, 4),
            "val_rouge_l": round(best_val_rl, 4),
        },
        ckpt_path,
    )

    return TrainingReport(
        epochs=epochs,
        samples_used=len(prepared),
        datasets_used=datasets_used,
        initial_loss=round(initial_loss, 4),
        final_loss=round(final_loss, 4),
        val_rouge_l=round(best_val_rl, 4),
        checkpoint_path=str(ckpt_path),
        epoch_history=history,
    )
