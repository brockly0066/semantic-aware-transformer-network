"""Linguistic Feature Space and fixed-memory semantic vectorizers for 200MB+ streaming."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
WORD_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9'-]*\b")
NUMERAL_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*%?\b")
PROPER_NOUN_RE = re.compile(r"(?<!^)(?<![.!?]\s)\b[A-Z][a-zA-Z0-9-]{1,}\b")
ACRONYM_RE = re.compile(r"\b[A-Z]{2,8}\b")

DISCOURSE_MARKERS = frozenset(
    {
        "therefore", "consequently", "furthermore", "moreover", "however",
        "despite", "overcome", "address", "nevertheless", "conversely",
        "solution", "notably", "significantly", "importantly", "overall",
        "conclusion", "conclude", "summary", "demonstrate", "demonstrates",
        "findings", "result", "results", "evidence", "propose", "proposed",
        "primary", "critical", "essential", "recommend", "recommended",
        "achieved", "reduced", "quantization", "sensitivity",
    }
)
CONTRAST_SHIFT_RE = re.compile(
    r"\b(?:however|despite|to overcome|to address|in contrast|nevertheless|although|whereas|meanwhile|instead|in conclusion)\b",
    flags=re.IGNORECASE,
)
QUANT_UNIT_RE = re.compile(
    r"\b\d+(?:[.,:/-]\d+)*(?:\s*(?:%|percent|watts?|mw|kw|ms|gb|mb|scans|patients|epochs|bit|x))?\b",
    flags=re.IGNORECASE,
)

DOMAIN_LEXICON = frozenset(
    {
        # Scientific / ML / Technical
        "algorithm", "architecture", "transformer", "attention", "semantic",
        "accuracy", "precision", "recall", "benchmark", "evaluation", "dataset",
        # Healthcare / Clinical
        "patient", "clinical", "treatment", "diagnosis", "therapy", "symptom",
        "efficacy", "dosage", "disease", "medical",
        # Legal / Finance
        "agreement", "clause", "liability", "regulation", "compliance", "revenue",
        "earnings", "quarter", "fiscal", "investment", "capital", "risk",
    }
)

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
        "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that",
        "the", "to", "was", "were", "will", "with", "this", "these", "those",
        "such", "their", "they", "them", "we", "our", "you", "your", "can",
        "may", "might", "could", "would", "should", "also", "which", "who",
        "when", "where", "while", "but", "not", "into", "over", "than", "then",
        "there", "about", "after", "before", "between", "through", "during",
    }
)


@dataclass
class ScoredSegment:
    """Segment paired with its fixed-size semantic embedding and linguistic features."""

    index: int
    text: str
    source_hint: str
    linguistic_features: np.ndarray  # shape (16,)
    semantic_vector: np.ndarray  # shape (vec_dim,), unit-normalized
    salience_score: float


def split_sentences(text: str) -> list[str]:
    """Split text into clean sentences."""
    raw = text.replace("\n", " ").strip()
    if not raw:
        return []
    parts = [s.strip() for s in SENT_SPLIT_RE.split(raw) if len(s.strip()) > 12]
    if not parts and raw:
        return [raw]
    return parts


class FixedMemoryVectorizer:
    """Stateless O(1)-memory vectorizer + 16-d Linguistic Feature Space extractor.

    Using HashingVectorizer keeps peak vocabulary RAM constant even across
    200MB+ corpora with millions of unique tokens.
    """

    def __init__(self, n_features: int = 1024) -> None:
        self.n_features = n_features
        self._vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
            stop_words="english",
        )

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Return dense L2-normalized vectors of shape (len(texts), n_features)."""
        if not texts:
            return np.zeros((0, self.n_features), dtype=np.float32)
        mat = self._vectorizer.transform(texts).astype(np.float32).toarray()
        return mat

    @staticmethod
    def extract_linguistic_features(
        text: str,
        position_ratio: float = 0.5,
        text_type: str = "article",
    ) -> np.ndarray:
        """Extract 16-dimensional linguistic features grounded in Dilawari et al. (2023).

        Features:
          0: lead position bias (1 - position_ratio)
          1: U-shaped boundary salience (intro + conclusion boost)
          2: normalized word count (tanh)
          3: normalized sentence count
          4: average word length ratio
          5: numeral / quantitative ratio
          6: proper noun ratio
          7: acronym / uppercase entity ratio
          8: discourse & conclusion marker density
          9: domain-specific terminology density
         10: lexical diversity (type-token ratio)
         11: punctuation / structural signal density (colons, semicolons, quotes)
         12: question / imperative cue
         13: domain priority bias for legal/healthcare numerals
         14: paragraph structure indicator (newlines)
         15: constant bias = 1.0
        """
        words = WORD_RE.findall(text)
        num_words = max(len(words), 1)
        lower_words = [w.lower() for w in words]
        content_words = [w for w in lower_words if w not in STOPWORDS]

        sentences = split_sentences(text)
        num_sents = max(len(sentences), 1)
        numerals = NUMERAL_RE.findall(text)
        quant_units = QUANT_UNIT_RE.findall(text)
        contrast_hits = len(CONTRAST_SHIFT_RE.findall(text))
        proper_nouns = PROPER_NOUN_RE.findall(text)
        acronyms = ACRONYM_RE.findall(text)

        discourse_hits = sum(1 for w in lower_words if w in DISCOURSE_MARKERS) + 2 * contrast_hits
        domain_hits = sum(1 for w in lower_words if w in DOMAIN_LEXICON)
        avg_word_len = sum(len(w) for w in words) / num_words if words else 0.0
        ttr = len(set(content_words)) / max(len(content_words), 1)

        struct_punct = sum(text.count(ch) for ch in (":", ";", '"', "(", ")"))
        # Balanced U-shaped boundary score (no strong lead bias toward offset 0)
        u_curve = 0.65 + 0.35 * abs(2.0 * position_ratio - 1.0)
        domain_num_bias = (
            1.35 if text_type in ("legal_financial", "healthcare_clinical", "academic_scientific") else 1.0
        )

        feats = np.array(
            [
                1.0 - abs(position_ratio - 0.5),  # center/body coverage balance instead of lead-only bias
                u_curve,
                math.tanh(num_words / 180.0),
                math.tanh(num_sents / 10.0),
                min(avg_word_len / 10.0, 1.0),
                min(((len(numerals) + 0.5 * len(quant_units)) / num_words) * 10.0 * domain_num_bias, 1.0),
                min((len(proper_nouns) / num_words) * 6.0, 1.0),
                min((len(acronyms) / num_words) * 10.0, 1.0),
                min((discourse_hits / num_words) * 20.0, 1.0),
                min((domain_hits / num_words) * 14.0, 1.0),
                min(ttr, 1.0),
                min((struct_punct / num_words) * 6.0, 1.0),
                1.0 if "?" in text else 0.0,
                1.0 if domain_num_bias > 1.0 else 0.0,
                min(text.count("\n") / 12.0, 1.0),
                1.0,
            ],
            dtype=np.float32,
        )
        return feats

    @staticmethod
    def heuristic_salience(feats: np.ndarray) -> float:
        """Compute balanced salience boosting quantitative facts & contrastive shifts over lead bias."""
        weights = np.array(
            [
                0.04,  # body coverage balance (replaces lead bias)
                0.08,  # balanced boundary curve
                0.10,  # informative length
                0.05,  # sentence richness
                0.04,  # word specificity
                0.19,  # boosted quantitative evidence & units
                0.13,  # named entities / proper nouns
                0.07,  # acronyms
                0.16,  # boosted contrastive shifts & discourse markers
                0.10,  # domain density
                0.07,  # lexical diversity
                0.03,  # structure
                0.01,  # questions
                0.03,  # domain precision flag
                0.02,  # paragraph breaks
                0.00,  # bias
            ],
            dtype=np.float32,
        )
        raw = float(np.dot(feats, weights))
        # Downweight numeric table dumps only when nearly devoid of prose/discourse
        if feats[5] >= 0.98 and feats[8] < 0.08 and feats[10] < 0.35:
            raw *= 0.65
        return max(0.0, min(1.0, raw))
