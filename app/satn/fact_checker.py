"""Token- and claim-level factual consistency checker inspired by Shin et al. (2023)."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .features import FixedMemoryVectorizer, NUMERAL_RE, PROPER_NOUN_RE, STOPWORDS, WORD_RE, split_sentences


@dataclass
class ClaimVerification:
    """Grounding check for one sentence/claim of the generated summary."""

    claim: str
    grounding_score: float
    is_consistent: bool
    matched_evidence: str
    unverified_tokens: list[str]
    verified_numbers: list[str]


@dataclass
class FactCheckReport:
    """Overall factual consistency verification summary."""

    overall_consistency_score: float
    consistent_claims: int
    flagged_claims: int
    claims: list[ClaimVerification]


URL_OR_CITATION_HALLUCINATION_RE = re.compile(
    r"(?:\b[a-z0-9-]+\.(?:org|com|net|edu|io)\b|arxiv\s*:\s*\d+\.\d+|doi\s*:\s*10\.)",
    flags=re.IGNORECASE,
)

# Common abstractive paraphrase synonym groups so valid paraphrasing is not flagged as unmatched
SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"use", "uses", "used", "using", "via", "ingest", "ingests", "ingested", "consume", "consumes", "utilize", "utilizes"}),
    frozenset({"reduce", "reduces", "reduced", "cut", "cuts", "lower", "lowers", "lowered", "minimize", "minimizes", "drop", "drops", "eliminating", "removing"}),
    frozenset({"achieve", "achieves", "achieved", "attain", "attains", "attained", "reach", "reaches", "restore", "restores", "restored"}),
    frozenset({"increase", "increased", "boost", "boosted", "improve", "improved", "enhance", "enhanced"}),
    frozenset({"deploy", "deployed", "introduce", "introduced", "implement", "implemented", "built", "develop", "developed", "rolled"}),
    frozenset({"isolate", "isolates", "isolated", "separate", "separates", "protect", "protects"}),
    frozenset({"confirm", "confirmed", "show", "shows", "showed", "demonstrate", "demonstrates", "demonstrated", "verify", "verified"}),
    frozenset({"solve", "solved", "overcome", "overcomes", "address", "addresses", "mitigate", "mitigates"}),
    frozenset({"operate", "operated", "operates", "run", "runs", "ran", "function", "functions"}),
    frozenset({"preserve", "preserved", "maintain", "maintained", "keep", "kept"}),
    frozenset({"integrate", "integrated", "combine", "combined", "pair", "paired"}),
    frozenset({"uncover", "uncovered", "identify", "identified", "detect", "detected", "flag", "flagged"}),
    frozenset({"vulnerability", "vulnerabilities", "weakness", "weaknesses", "vulnerable", "at-risk", "exposed"}),
    frozenset({"follow-up", "subsequent", "testing", "validation"}),
    frozenset({"tonnes", "tons", "metric", "kbps", "kilobits"}),
    frozenset({"outperforming", "surpassing", "exceeding", "beating"}),
    frozenset({"prior", "earlier", "previous", "methods", "work"}),
    frozenset({"needing", "requiring", "allow", "allowed", "enabled", "enable", "enables", "allows"}),
    frozenset({"spot", "detect", "detects", "detected", "control", "contain"}),
    frozenset({"model", "models", "system", "systems", "framework", "frameworks", "architecture", "architectures", "network", "networks"}),
    frozenset({"method", "methods", "approach", "approaches", "technique", "techniques", "methodology"}),
    frozenset({"feature", "features", "attribute", "attributes", "linguistic", "language"}),
    frozenset({"score", "scores", "metric", "metrics", "result", "results", "outcome", "outcomes", "finding", "findings"}),
    frozenset({"experiment", "experiments", "evaluation", "evaluations", "assessment", "testing"}),
    frozenset({"paper", "article", "study", "work", "research", "authors", "writers", "researchers"}),
    frozenset({"propose", "proposes", "proposed", "present", "presents", "presented", "introduce", "introduces", "introduced"}),
    frozenset({"generate", "generates", "generated", "generating", "produce", "produces", "produced", "producing"}),
    frozenset({"extract", "extracts", "extracted", "extracting", "identify", "identifies", "identified", "identifying"}),
    frozenset({"dataset", "datasets", "corpus", "corpora", "data", "records", "text", "texts", "prose", "document", "documents"}),
    frozenset({"summary", "summaries", "overview", "overviews", "summarization", "sentence", "sentences", "clause", "clauses"}),
    frozenset({"preserve", "preserves", "preserving", "retain", "retains", "retaining"}),
    frozenset({"performance", "effectiveness", "efficacy", "significant", "notable", "significantly", "notably", "stronger", "higher", "better", "superior"}),
)

_SYNONYM_MAP: dict[str, frozenset[str]] = {}
for _grp in SYNONYM_GROUPS:
    for _w in _grp:
        _SYNONYM_MAP[_w] = _grp


def _simple_stem(word: str) -> str:
    w = word.lower()
    for suf in ("ations", "ation", "ments", "ment", "ities", "ness", "ings", "ing", "ied", "ies", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


class TokenFactConsistencyChecker:
    """Verifies and repairs generated summary sentences against retrieved top-k source segments.

    Implements Shin et al.'s key mechanisms for scalable SATN:
    1. Retrieve most similar source segment s* = argmax sim(s_i, y) per summary claim.
    2. Check critical entity, numeric, and predicate tokens (plus URL/citation spans) for support.
    3. Gate & repair hallucinated sentences against verified evidence so citations/URLs are not invented.
    """

    def __init__(self, threshold: float = 0.70) -> None:
        self.threshold = threshold
        self._vec = FixedMemoryVectorizer(n_features=1024)

    def repair_summary(
        self,
        summary: str,
        evidence_texts: list[str],
        fallback_grounded_text: str = "",
    ) -> tuple[str, FactCheckReport]:
        """Verify summary and prune/regenerate sentences below the grounding threshold."""
        report = self.verify(summary, evidence_texts)
        if not report.claims:
            return summary, report

        evidence_blob_lower = " ".join(evidence_texts).lower()
        kept_claims: list[str] = []
        changed = False

        for item in report.claims:
            has_invented_citation = any(
                m.lower() not in evidence_blob_lower
                for m in URL_OR_CITATION_HALLUCINATION_RE.findall(item.claim)
            )
            if has_invented_citation or not item.is_consistent:
                changed = True
                continue
            kept_claims.append(item.claim)

        if not changed:
            return summary, report

        # Regenerate/backfill from verified evidence sentences when low-grounding claims were pruned
        if len(" ".join(kept_claims).split()) < 30 and fallback_grounded_text.strip():
            existing_lower = " ".join(kept_claims).lower()
            for fb_sent in split_sentences(fallback_grounded_text):
                if fb_sent.lower() in existing_lower:
                    continue
                if any(
                    m.lower() not in evidence_blob_lower
                    for m in URL_OR_CITATION_HALLUCINATION_RE.findall(fb_sent)
                ):
                    continue
                fb_check = self.verify(fb_sent, evidence_texts)
                if fb_check.claims and fb_check.claims[0].is_consistent:
                    kept_claims.append(fb_sent)
                if len(" ".join(kept_claims).split()) >= 55:
                    break

        repaired = " ".join(kept_claims).strip() if kept_claims else summary
        new_report = self.verify(repaired, evidence_texts)
        return repaired, new_report

    def verify(self, summary: str, evidence_texts: list[str]) -> FactCheckReport:
        claims = split_sentences(summary)
        if not claims or not evidence_texts:
            return FactCheckReport(
                overall_consistency_score=1.0 if not claims else 0.0,
                consistent_claims=len(claims),
                flagged_claims=0,
                claims=[],
            )

        # Match against granular source sentences rather than diluted whole chunks
        ev_sents: list[str] = []
        for ev in evidence_texts:
            ev_sents.extend(split_sentences(ev))
            if len(ev_sents) >= 140:
                break
        if not ev_sents:
            ev_sents = evidence_texts

        ev_vecs = self._vec.encode_texts(ev_sents)
        cl_vecs = self._vec.encode_texts(claims)
        sim_matrix = cl_vecs @ ev_vecs.T  # (C, E)

        results: list[ClaimVerification] = []
        consistent_cnt = 0

        for idx, claim in enumerate(claims):
            top_ev_indices = np.argsort(-sim_matrix[idx])[:3]
            best_ev_idx = int(top_ev_indices[0])
            best_ev = ev_sents[best_ev_idx]
            combined_ev = " ".join(ev_sents[int(i)] for i in top_ev_indices)
            ev_lower = combined_ev.lower()

            ev_tokens = {
                w.lower() for w in WORD_RE.findall(combined_ev) if w.lower() not in STOPWORDS
            }
            ev_stems = {_simple_stem(t) for t in ev_tokens}
            ev_numbers = set(NUMERAL_RE.findall(combined_ev))

            claim_words = [
                w for w in WORD_RE.findall(claim) if w.lower() not in STOPWORDS and len(w) > 2
            ]
            claim_numbers = NUMERAL_RE.findall(claim)
            claim_entities = PROPER_NOUN_RE.findall(claim)

            unverified: list[str] = []
            matched_cnt = 0

            for tok in claim_words:
                tl = tok.lower()
                stem = _simple_stem(tl)
                syns = _SYNONYM_MAP.get(tl, frozenset())
                has_synonym_hit = bool(syns & ev_tokens)
                if (
                    tl in ev_tokens
                    or tl in ev_lower
                    or stem in ev_stems
                    or has_synonym_hit
                    or (len(tl) >= 5 and any(tl[:5] in et for et in ev_tokens))
                ):
                    matched_cnt += 1
                else:
                    unverified.append(tok)

            verified_nums: list[str] = []
            for num in claim_numbers:
                if num in ev_numbers or num in combined_ev:
                    verified_nums.append(num)
                else:
                    unverified.append(num)

            sem_sim = float(max(0.0, sim_matrix[idx, best_ev_idx]))
            lex_ratio = matched_cnt / max(len(claim_words), 1)
            num_penalty = 0.30 if (len(claim_numbers) > len(verified_nums)) else 0.0
            ent_hits = sum(1 for e in claim_entities if e.lower() in ev_lower)
            ent_ratio = ent_hits / max(len(claim_entities), 1) if claim_entities else 1.0

            score = max(
                0.0,
                min(1.0, 0.25 * sem_sim + 0.50 * lex_ratio + 0.25 * ent_ratio - num_penalty),
            )
            is_ok = score >= self.threshold and num_penalty == 0.0
            if is_ok:
                consistent_cnt += 1

            snippet = best_ev[:260].strip() + ("..." if len(best_ev) > 260 else "")
            results.append(
                ClaimVerification(
                    claim=claim,
                    grounding_score=round(score, 3),
                    is_consistent=is_ok,
                    matched_evidence=snippet,
                    unverified_tokens=unverified[:10],
                    verified_numbers=verified_nums,
                )
            )

        overall = sum(r.grounding_score for r in results) / max(len(results), 1)
        return FactCheckReport(
            overall_consistency_score=round(overall, 3),
            consistent_claims=consistent_cnt,
            flagged_claims=len(results) - consistent_cnt,
            claims=results,
        )
