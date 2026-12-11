"""Configuration for the Semantic-Aware Transformer Network (SATN) system."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CACHE_DIR = DATA_DIR / "cache"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
DEFAULT_SATN_CHECKPOINT = CHECKPOINT_DIR / "satn_weights.pt"


@dataclass
class SATNConfig:
    """Runtime and architectural configuration for SATN."""

    # Pretrained seq2seq backbone (supports facebook/bart-large-cnn, distilbart, flan-t5, or Colab checkpoint)
    backbone_model_name: str = os.getenv(
        "SATN_BACKBONE_MODEL", "facebook/bart-large-cnn"
    )
    allow_model_download: bool = (
        os.getenv("SATN_ALLOW_DOWNLOAD", "true").lower() == "true"
    )
    device: str = os.getenv("SATN_DEVICE", "auto")

    # Streaming & 200MB+ Memory-Bounded Scaling Parameters
    # Tested to handle >= 200 MB inputs safely on 8 GB RAM systems.
    max_upload_bytes: int = 512 * 1024 * 1024  # 512 MB cap (>= 200 MB requirement)
    stream_read_chunk_bytes: int = 1024 * 1024  # 1 MB streaming read buffer
    segment_target_chars: int = 2400  # ~400-500 tokens per semantic segment
    segment_overlap_chars: int = 200
    max_segments_in_memory_batch: int = 256  # Bounded batch window for O(1) peak RAM
    max_reduce_fanin: int = 12  # Segments combined per hierarchical reduce step
    max_neural_chunks_for_large_doc: int = 24  # Top-K diverse cluster reps fed to abstractive decoder

    # SATN Architecture Hyperparameters (grounded in reference papers)
    # CMTS dual-semantic matching weights: f(x, c) = alpha * f_text + beta * f_topic
    semantic_alpha: float = 0.7
    semantic_beta: float = 0.3
    num_latent_topics: int = 8

    # ClusterBART-inspired cluster separation:
    # Salient ratio lambda, reflection weight w=-1.0, shrink ratio m:n
    salient_ratio_lambda: float = 0.55
    cluster_reflection_weight: float = -1.0
    cluster_shrink_ratio: float = 0.25  # pulls intra-cluster vectors toward centroid

    # Linguistic Feature Space dimension & fusion weights
    linguistic_feature_dim: int = 16
    hidden_dim: int = 256
    num_attention_heads: int = 4

    # Fact-checking & Knowledge Extraction thresholds
    fact_consistency_threshold: float = 0.70
    max_entities_output: int = 80
    max_key_phrases_output: int = 40
    max_triples_output: int = 100
    checkpoint_path: Path = DEFAULT_SATN_CHECKPOINT

    # Supported upload extensions
    supported_extensions: tuple[str, ...] = field(
        default_factory=lambda: (
            ".txt",
            ".md",
            ".rst",
            ".log",
            ".pdf",
            ".docx",
            ".html",
            ".htm",
            ".xml",
            ".csv",
            ".tsv",
            ".json",
            ".jsonl",
        )
    )


def ensure_runtime_dirs() -> None:
    """Create local upload, cache, and checkpoint directories if missing."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
