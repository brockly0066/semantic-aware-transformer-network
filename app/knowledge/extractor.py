"""Streaming Automated Knowledge Extraction: NER, Key Phrases, Semantic Triples, and KG."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from app.satn.features import STOPWORDS, split_sentences


MONTH_NAMES = frozenset(
    {
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    }
)
DAY_NAMES = frozenset({"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"})
GENERIC_CAP_STOP = frozenset(
    {
        "utility-scale", "storage", "regional", "meanwhile", "however", "despite",
        "therefore", "furthermore", "moreover", "between", "recently", "berlin",
    }
)
TITLE_PREFIX_RE = r"(?:(?:Dr|Prof|Mr|Mrs|Ms)\.\s+)?"

# Entity extraction patterns (preserving hyphenated compound modifiers & multi-word PROPN spans)
HYPHEN_COMPOUND_RE = re.compile(
    r"\b(?:[a-z]{2,15}-){1,3}[A-Z][A-Za-z0-9]*(?:\s+[a-z][a-zA-Z0-9-]{2,}){0,2}\b"
)
MULTI_CAP_ENTITY_RE = re.compile(
    rf"\b{TITLE_PREFIX_RE}[A-Z][A-Za-z0-9'-]+(?:\s+(?:(?:of|for|the)\s+)?[A-Z][A-Za-z0-9'-]+){{1,4}}\b"
)
SINGLE_CAP_RE = re.compile(r"(?<!^)(?<![.!?—–]\s)(?<!\")\b[A-Z][A-Za-z0-9-]{2,}\b")
ACRONYM_RE = re.compile(r"\b[A-Z]{2,10}(?:-\d+)?\b")
MONEY_PCT_RE = re.compile(
    r"(?:\$|€|£|USD\s?)\d[\d,.]*(?:\s?(?:million|billion|thousand|M|B|K))?|\b\d+(?:\.\d+)?(?:\s?%| percent)\b",
    flags=re.IGNORECASE,
)
METRIC_SPAN_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s+(?:metric\s+tons?|kilobits\s+per\s+second|kbps|gigawatts?|megawatts?|gw|mw|minutes?|hours?|hectares?|kilometers?|watts?|scans?)\b",
    flags=re.IGNORECASE,
)
YEAR_DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b|"
    r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b|"
    r"\bQ[1-4]\s+(?:19|20)\d{2}\b|"
    r"\b(?:19|20)\d{2}\b"
)

# Syntactic SVO & relation patterns anchored on finite verbs (avoiding prenominal adjectives)
RELATION_RE = re.compile(
    r"(?P<subj>\b(?:"
    r"(?:[A-Z][A-Za-z0-9\-]+(?:\s+[a-z\-]+){0,3}\s+(?:across|in|of|for|at)\s+(?:the\s+)?[A-Z][A-Za-z0-9\-]+(?:\s*,?\s*(?:and\s+|&\s+)?(?:the\s+)?[A-Z][A-Za-z0-9\-]+){0,3})|"
    r"(?:(?:Dr|Prof|Mr|Mrs|Ms)\.\s+)?(?:[A-Z][A-Za-z0-9\-]+\s+){1,3}(?:at|in|of|from)\s+(?:the\s+)?(?:[A-Z][A-Za-z0-9\-]+\s*){1,4}|"
    r"(?:[A-Z][a-z\-]+\s+){1,3}(?:installations?|facilities|plants?|stations?|grids?|turbines?|batter(?:y|ies)|sensors?|protocols?|projects?|initiatives?)|"
    r"(?:[a-z]+\s+){0,2}(?:researchers|planners|agencies|engineers|clinicians|auditors)\s+(?:in|across|at)\s+(?:the\s+)?[A-Z][A-Za-z0-9\-]+|"
    r"(?:[Tt]he|[Aa]n?)\s+(?:[A-Za-z0-9()\-/]+\s+){0,4}[A-Za-z0-9()\-/]+|"
    r"(?:(?:Dr|Prof|Mr|Mrs|Ms)\.\s+)?[A-Z][A-Za-z0-9()\-/]*(?:\s+(?:of|for)\s+[A-Z][A-Za-z0-9()\-/]*|\s+[A-Za-z0-9()\-/]+){0,4}|"
    r"(?:engineers|researchers|clinicians|models?|systems?|networks?|frameworks?|algorithms?|platforms?|controllers?|deployments?|installations?)"
    r"))\s+"
    r"(?:have\s+|has\s+|had\s+|successfully\s+|repeatedly\s+|also\s+)?"
    r"(?P<rel>"
    r"is\s+(?:a|an|the)\s+[a-z\-]+(?:\s+[a-z\-]+){0,2}|"
    r"announced\s+plans\s+to\s+(?:coordinate\s+with|build|deploy|expand|upgrade|fund|launch|develop)|"
    r"plans\s+to\s+(?:coordinate\s+with|build|deploy|expand|upgrade|fund|launch|develop)|"
    r"agreed\s+to\s+(?:coordinate\s+with|build|deploy|expand|upgrade|fund|launch|develop)|"
    r"partnered\s+with|collaborated\s+with|upgraded|completed|accelerating|reached|exceeded|surpassed|installed|allocated|expanded|connected|recorded|reported|invested|supplied|delivered|stabilized|funded|operated|"
    r"launched|piloted\s+by|deployed|introduced|created|developed|built|transformed|demonstrated|sustained|"
    r"detected|detects?|contained|contain|boosting|reducing|producing|equipped\s+with|"
    r"proposes?|uses?|ingests?|employs?|utilizes?|integrates?|combines?|enhances?|improves?|"
    r"reduces?|reduced|cuts?|cutting|lowers?|saving|minimizes?|prevents?|isolates?|preserved|"
    r"extracts?|identifies?|evaluates?|outperforms?|knocked\s+out|triggered|replaced|"
    r"supports?|enables?|enabled|generates?|achieves?|achieved|demonstrates?|requires?|contains?|"
    r"causes?|treats?|diagnoses?|regulates?|governs?|monitors?|manages?|"
    r"depends\s+on|leads\s+to|focuses\s+on|consists\s+of|relies\s+on|trained\s+on|based\s+on|paired\s+with"
    r")\s+"
    r"(?P<obj>[A-Za-z0-9$][A-Za-z0-9$()\-/%.]*(?:\s+[A-Za-z0-9$()\-/%.]+){0,9})(?=\.(?!\d)|[,;:\n]|$|\s+(?:to\s+[a-z]{2,}|using|equipped|capable|without|before|while|reducing|boosting|saving)\b)"
)

# Prevent standalone action verbs from leaking into entity/node lists
VERB_BLOCKLIST = frozenset(
    {
        "deployed", "launched", "transformed", "demonstrated", "sustained", "detected",
        "contained", "reducing", "boosting", "producing", "combined", "integrated",
        "introduced", "developed", "achieved", "preserved", "eliminating", "using",
        "meanwhile", "however", "despite", "therefore", "furthermore", "moreover",
    }
)

# Domain-specific concept dictionaries
DOMAIN_CONCEPTS: dict[str, set[str]] = {
    "AI / NLP": {
        "transformer", "semantic attention", "abstractive summarization", "knowledge extraction",
        "knowledge graph", "named entity recognition", "contextual embeddings", "bertscore",
        "rouge", "encoder", "decoder", "self-attention", "seq2seq", "lstm", "clustering",
        "neural network", "fact correction", "tokenization", "question answering", "information retrieval",
    },
    "Infrastructure / Climate": {
        "vertical aeroponic", "nanosatellites", "infrared sensors", "quantum key distribution",
        "power grid", "substation", "lora mesh", "water-bombers", "wildfires", "microgrid",
    },
    "Healthcare": {
        "patient", "clinical trial", "diagnosis", "treatment", "therapy", "medication",
        "dosage", "symptom", "biomarker", "efficacy", "adverse event", "pathology", "hospital",
    },
    "Legal / Compliance": {
        "jurisdiction", "liability", "indemnification", "regulation", "compliance", "statute",
        "arbitration", "contract", "intellectual property", "confidentiality", "amendment",
    },
    "Finance": {
        "revenue", "ebitda", "net income", "operating margin", "cash flow", "fiscal year",
        "valuation", "portfolio", "dividend", "capital expenditure", "inflation", "equity",
    },
}

ORG_HINTS = ("university", "institute", "inc", "corp", "ltd", "llc", "lab", "department", "ministry", "bank", "agency", "association", "hospital", "foundation", "initiative", "consortium", "energy", "grid", "commission", "parliament", "union", "federation", "committee", "regulator", "alliance", "authority", "council", "aiims", "iit")
LOC_HINTS = ("city", "state", "india", "usa", "united states", "europe", "london", "tirupati", "new york", "california", "asia", "china", "uk", "rotterdam", "zurich", "mediterranean", "germany", "netherlands", "spain", "berlin")
PERSON_TITLES = ("dr.", "prof.", "mr.", "mrs.", "ms.")


@dataclass
class KnowledgeExtractionResult:
    named_entities: list[dict[str, object]]
    key_phrases: list[dict[str, object]]
    semantic_relationships: list[dict[str, object]]
    domain_concepts: list[dict[str, object]]
    knowledge_graph: dict[str, object]
    qa_passages: list[dict[str, str]]
    suggested_questions: list[str] = field(default_factory=list)


class StreamingKnowledgeExtractor:
    """Memory-bounded incremental knowledge extractor across arbitrarily large text streams."""

    def __init__(
        self,
        max_entities: int = 80,
        max_phrases: int = 10,
        max_triples: int = 100,
    ) -> None:
        self.max_entities = max_entities
        self.max_phrases = max_phrases
        self.max_triples = max_triples

        self._entity_counts: Counter[tuple[str, str]] = Counter()
        self._phrase_counts: Counter[str] = Counter()
        self._triple_counts: Counter[tuple[str, str, str]] = Counter()
        self._triple_evidence: dict[tuple[str, str, str], str] = {}
        self._concept_counts: Counter[tuple[str, str]] = Counter()
        self._qa_passages: list[dict[str, str]] = []
        self._last_org: str = ""
        self._last_person: str = ""
        self._cap_entity_budget = 6000
        self._cap_phrase_budget = 6000
        self._cap_triple_budget = 4000

    @staticmethod
    def _classify_entity(ent: str) -> str:
        low = ent.lower()
        if any(low.startswith(t) for t in PERSON_TITLES):
            return "PERSON"
        if low in MONTH_NAMES or low in DAY_NAMES:
            return "DATE"
        if any(h in low for h in ORG_HINTS):
            return "ORG"
        if any(h in low for h in LOC_HINTS):
            return "LOC"
        if ent.isupper() and 2 <= len(ent) <= 10:
            return "ACRONYM"
        parts = ent.split()
        non_person_nouns = {
            "hub", "sea", "grid", "energy", "net", "lab", "labs", "ai", "cloud", "system", "network",
            "protocol", "center", "centre", "fund", "trust", "bank", "group", "council", "board",
            "market", "index", "city", "county", "valley", "initiative", "consortium", "park",
            "river", "port", "station", "plant", "project", "program", "engine", "model", "aiims",
        }
        if (
            len(parts) == 2
            and all(p.isalpha() and p[0].isupper() and p[1:].islower() for p in parts)
            and parts[-1].lower() not in non_person_nouns
        ):
            return "PERSON"
        if len(parts) >= 2:
            return "ORG"
        return "PROPN"

    @staticmethod
    def _clean_span(span: str) -> str:
        span = re.sub(r"\s+", " ", span).strip(" ,.;:()[]{}\"'")
        span = re.sub(r"^(?:the|a|an|this|that|these|those|such)\s+", "", span, flags=re.IGNORECASE)
        span = re.sub(
            r"^(?:[A-Z][A-Za-z]+-(?:based|led|backed|funded|owned|headquartered))\s+",
            "",
            span,
        )
        return span.strip()

    @staticmethod
    def _extract_clean_noun_phrases(text: str) -> list[str]:
        """Extract contiguous noun-like phrases split cleanly on stopwords/punctuation (RAKE-style)."""
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9'-]*", text)
        phrases: list[str] = []
        buf: list[str] = []
        for tok in tokens:
            tl = tok.lower()
            if tl in STOPWORDS or tl in VERB_BLOCKLIST or len(tl) <= 2:
                if 2 <= len(buf) <= 4:
                    phrases.append(" ".join(buf).lower())
                buf.clear()
            else:
                buf.append(tok)
                if len(buf) == 4:
                    phrases.append(" ".join(buf).lower())
                    buf.clear()
        if 2 <= len(buf) <= 4:
            phrases.append(" ".join(buf).lower())
        return phrases

    def _prune_counters_if_needed(self) -> None:
        if len(self._entity_counts) > self._cap_entity_budget:
            self._entity_counts = Counter(dict(self._entity_counts.most_common(self._cap_entity_budget // 2)))
        if len(self._phrase_counts) > self._cap_phrase_budget:
            self._phrase_counts = Counter(dict(self._phrase_counts.most_common(self._cap_phrase_budget // 2)))
        if len(self._triple_counts) > self._cap_triple_budget:
            top = dict(self._triple_counts.most_common(self._cap_triple_budget // 2))
            self._triple_counts = Counter(top)
            self._triple_evidence = {k: v for k, v in self._triple_evidence.items() if k in top}

    def ingest_text(self, text: str, source_hint: str = "", weight: int = 1, store_passage: bool = False) -> None:
        if not text.strip():
            return

        if store_passage and len(self._qa_passages) < 60:
            self._qa_passages.append({"source": source_hint or "segment", "text": text[:900]})

        # 1. Named Entities & Metric Spans (full compound spans prioritized over fragments)
        for m in HYPHEN_COMPOUND_RE.findall(text):
            ent = self._clean_span(m)
            if 4 <= len(ent) <= 55 and ent.lower() not in VERB_BLOCKLIST:
                self._entity_counts[(ent, "CONCEPT")] += weight

        for m in MULTI_CAP_ENTITY_RE.findall(text):
            mod_m = re.match(r"^([A-Z][A-Za-z]+)-(?:based|led|backed|funded|owned|headquartered)\s+(.+)$", m)
            if mod_m:
                self._entity_counts[(mod_m.group(1), "LOC")] += weight
            ent = self._clean_span(m)
            toks_low = [t.lower() for t in ent.split()]
            if any(t in MONTH_NAMES for t in toks_low):
                continue
            if 2 <= len(ent) <= 55 and ent.lower() not in STOPWORDS and ent.lower() not in VERB_BLOCKLIST:
                self._entity_counts[(ent, self._classify_entity(ent))] += weight

        for m in SINGLE_CAP_RE.findall(text):
            ent = self._clean_span(m)
            el = ent.lower()
            if re.search(r"-(?:based|led|backed|funded|owned|headquartered)$", el):
                loc = ent.split("-", 1)[0]
                if len(loc) >= 3:
                    self._entity_counts[(loc, "LOC")] += weight
                continue
            if (
                3 <= len(ent) <= 35
                and el not in STOPWORDS
                and el not in VERB_BLOCKLIST
                and el not in MONTH_NAMES
                and el not in DAY_NAMES
                and el not in GENERIC_CAP_STOP
                and not ent.startswith("Earth-")
            ):
                self._entity_counts[(ent, self._classify_entity(ent))] += weight

        for m in ACRONYM_RE.findall(text):
            if m not in {"THE", "AND", "FOR", "WITH", "FROM", "THIS", "THAT"}:
                self._entity_counts[(m, "ACRONYM")] += weight

        for m in MONEY_PCT_RE.findall(text) + METRIC_SPAN_RE.findall(text):
            self._entity_counts[(m.strip(), "METRIC")] += weight

        for m in YEAR_DATE_RE.findall(text):
            self._entity_counts[(m.strip(), "DATE")] += weight

        # 2. Clean RAKE-style Noun Phrases (eliminates sliding-window garbage)
        for np_phrase in self._extract_clean_noun_phrases(text):
            self._phrase_counts[np_phrase] += weight

        # 3. Domain Concepts
        low_text = text.lower()
        for domain, vocab in DOMAIN_CONCEPTS.items():
            for term in vocab:
                if term in low_text:
                    self._concept_counts[(term, domain)] += weight

        # 4. Semantic Relationship Triples (with lightweight ORG/PERSON coreference & infinitive guard)
        org_anaphors = frozenset({"company", "firm", "organization", "organisation", "startup", "vendor", "institution", "agency"})
        person_anaphors = frozenset({"she", "he", "researcher", "author"})
        for sent in split_sentences(text):
            for clause in re.split(
                r";\s*|,\s+(?=(?:which|who|where|while|although|though|whereas|but|so|then|however|meanwhile)\b)",
                sent,
                flags=re.IGNORECASE,
            ):
                for match in RELATION_RE.finditer(clause):
                    # Skip infinitive verb complements ("to allocate ...") so intent stays anchored on finite verbs
                    prefix_before_rel = clause[: match.start("rel")].lower()
                    if re.search(r"\bto\s+$", prefix_before_rel):
                        continue

                    subj = self._clean_span(match.group("subj"))
                    subj = re.sub(
                        r"\s+(?:to|in|on|for|with|and|by|of|from|a|an|the|is|are|was|were|will|recently|currently)\s*$",
                        "",
                        subj,
                        flags=re.IGNORECASE,
                    ).strip()
                    rel = re.sub(r"\s+", "_", match.group("rel").strip().lower())
                    if subj.lower().endswith(" announced") and rel.startswith("plans_to_"):
                        subj = subj[: -len(" announced")].strip()
                        rel = f"announced_{rel}"
                    obj = self._clean_span(match.group("obj"))
                    obj = re.sub(r"\s+(?:to|and|with|while|when|as)$", "", obj, flags=re.IGNORECASE).strip()
                    if subj.lower() in org_anaphors and self._last_org:
                        subj = self._last_org
                        obj = re.sub(r"\bits\s+", "", obj, flags=re.IGNORECASE).strip()
                    elif subj.lower() in person_anaphors and self._last_person:
                        subj = self._last_person
                    if re.search(r"\b(?:reached|installed|allocated|built|deployed)\b", subj, flags=re.IGNORECASE):
                        continue
                    if (
                        2 <= len(subj) <= 110
                        and 2 <= len(obj) <= 110
                        and subj.lower() != obj.lower()
                        and subj.lower() not in STOPWORDS
                        and subj.lower() not in VERB_BLOCKLIST
                        and obj.lower() not in STOPWORDS
                        and not subj.lower().startswith(("in ", "to ", "for ", "at ", "on ", "during "))
                    ):
                        key = (subj, rel, obj)
                        self._triple_counts[key] += weight
                        if key not in self._triple_evidence:
                            self._triple_evidence[key] = sent[:220]

            # Update sentence-level coreference antecedents after processing sentence triples
            for m_ent in MULTI_CAP_ENTITY_RE.findall(sent):
                cleaned_ent = self._clean_span(m_ent)
                if any(t in MONTH_NAMES or t in DAY_NAMES for t in cleaned_ent.lower().split()):
                    continue
                etype = self._classify_entity(cleaned_ent)
                if etype == "ORG":
                    self._last_org = cleaned_ent
                elif etype == "PERSON":
                    self._last_person = cleaned_ent

        self._prune_counters_if_needed()

    @staticmethod
    def _shorten_label(label: str, limit: int = 25) -> str:
        if len(label) <= limit:
            return label
        cut = label.rfind(" ", 8, limit - 1)
        if cut == -1:
            cut = limit - 3
        return label[:cut].rstrip(" ,;-") + "..."

    def build_result(self) -> KnowledgeExtractionResult:
        # Deduplicate case variants and drop single-word tokens subsumed by full multi-word PROPN entities
        merged_entities: dict[str, tuple[str, str, int]] = {}
        for (ent, etype), cnt in self._entity_counts.most_common(self.max_entities * 3):
            kl = ent.lower()
            if kl in VERB_BLOCKLIST:
                continue
            if kl in merged_entities:
                prev_ent, prev_type, prev_cnt = merged_entities[kl]
                merged_entities[kl] = (prev_ent, prev_type, prev_cnt + cnt)
            else:
                merged_entities[kl] = (ent, etype, cnt)

        multi_word_tokens: set[str] = set()
        for ent, etype, _ in merged_entities.values():
            if len(ent.split()) >= 2 and etype in ("ORG", "LOC", "PERSON", "ENTITY"):
                for t in ent.lower().split():
                    if t not in STOPWORDS:
                        multi_word_tokens.add(t)

        filtered_entities = [
            (ent, etype, cnt)
            for ent, etype, cnt in merged_entities.values()
            if not (len(ent.split()) == 1 and etype in ("PROPN", "ORG", "LOC") and ent.lower() in multi_word_tokens)
            and not (
                etype == "PERSON"
                and not any(ent.lower().startswith(t) for t in PERSON_TITLES)
                and any(
                    o_type == "PERSON"
                    and o_ent.lower() != ent.lower()
                    and ent.lower() in o_ent.lower()
                    for o_ent, o_type, _ in merged_entities.values()
                )
            )
        ]
        top_entities = sorted(filtered_entities, key=lambda x: (-x[2], -len(x[0])))[: self.max_entities]
        entities_out = [
            {"text": ent, "type": etype, "mentions": cnt} for ent, etype, cnt in top_entities
        ]

        # Deduplicate overlapping phrases and cap cleanly at 8-10 high-value key phrases
        phrase_candidates: list[tuple[str, float, int]] = []
        for phrase, cnt in self._phrase_counts.most_common(60):
            words = phrase.split()
            score = cnt * (1.3 if len(words) == 2 else 1.5)
            phrase_candidates.append((phrase, round(score, 2), cnt))
        phrase_candidates.sort(key=lambda x: (-x[1], -len(x[0])))

        dedup_phrases: list[tuple[str, float, int]] = []
        for phrase, sc, cnt in phrase_candidates:
            p_words = set(phrase.split())
            if any(len(p_words & set(existing.split())) >= min(2, len(p_words)) for existing, _, _ in dedup_phrases):
                continue
            dedup_phrases.append((phrase, sc, cnt))
            if len(dedup_phrases) >= min(10, self.max_phrases):
                break

        phrases_out = [
            {"phrase": p, "score": sc, "mentions": c}
            for p, sc, c in dedup_phrases
        ]

        # Semantic triples
        top_triples = self._triple_counts.most_common(self.max_triples)
        triples_out: list[dict[str, object]] = []
        for (subj, rel, obj), cnt in top_triples:
            conf = round(min(0.98, 0.58 + 0.12 * min(cnt, 3) + (0.08 if len(subj) > 4 else 0.0)), 2)
            triples_out.append(
                {
                    "subject": subj,
                    "relation": rel,
                    "object": obj,
                    "mentions": cnt,
                    "confidence": conf,
                    "evidence": self._triple_evidence.get((subj, rel, obj), ""),
                }
            )

        concepts_out = [
            {"concept": term, "domain": dom, "mentions": cnt}
            for (term, dom), cnt in self._concept_counts.most_common(12)
        ]

        # Build clean Knowledge Graph: nodes come strictly from triples & top non-verb entities
        node_map: dict[str, dict[str, object]] = {}
        edges_out: list[dict[str, object]] = []

        for t in triples_out[:18]:
            s_raw = str(t["subject"])
            o_raw = str(t["object"])
            for raw_lbl, grp in ((s_raw, "SUBJECT"), (o_raw, "OBJECT")):
                if raw_lbl.lower() in VERB_BLOCKLIST:
                    continue
                if raw_lbl not in node_map and len(node_map) < 28:
                    node_map[raw_lbl] = {
                        "id": raw_lbl,
                        "label": self._shorten_label(raw_lbl, 25),
                        "full_label": raw_lbl,
                        "group": grp,
                        "weight": t["mentions"],
                    }
            if s_raw in node_map and o_raw in node_map:
                edges_out.append(
                    {
                        "source": s_raw,
                        "target": o_raw,
                        "relation": t["relation"],
                        "weight": t["mentions"],
                    }
                )

        # Add top salient entities not already subsumed, linking them to co-occurring triples so KG stays connected
        existing_lower = [k.lower() for k in node_map]
        for e in entities_out[:14]:
            nid = str(e["text"])
            nl = nid.lower()
            if nl in VERB_BLOCKLIST:
                continue
            if any(nl == ex or (len(nid.split()) == 1 and nl in ex.split()) for ex in existing_lower):
                continue
            if nid not in node_map and len(node_map) < 28:
                node_map[nid] = {
                    "id": nid,
                    "label": self._shorten_label(nid, 25),
                    "full_label": nid,
                    "group": e["type"],
                    "weight": e["mentions"],
                }
                existing_lower.append(nl)
                for t in triples_out[:12]:
                    ev = str(t.get("evidence", "")).lower()
                    src_n = str(t["subject"])
                    if nl in ev and src_n in node_map and src_n != nid:
                        edges_out.append(
                            {
                                "source": src_n,
                                "target": nid,
                                "relation": "mentions",
                                "weight": 1,
                            }
                        )
                        break

        if not edges_out and len(node_map) >= 2:
            nodes_list = list(node_map.values())
            hub = str(nodes_list[0]["id"])
            for other in nodes_list[1:8]:
                edges_out.append(
                    {
                        "source": hub,
                        "target": str(other["id"]),
                        "relation": "related_to",
                        "weight": 1,
                    }
                )

        # Generate up to 3 actionable clickable QA questions from triples/entities/passages
        suggested_questions: list[str] = []
        for t in triples_out[:3]:
            subj = str(t["subject"])
            rel = str(t["relation"]).replace("_", " ")
            q = f"What did {subj} {rel}?" if not rel.endswith("s") else f"What {rel} {subj}?"
            if q not in suggested_questions:
                suggested_questions.append(q)
        for e in entities_out:
            if len(suggested_questions) >= 3:
                break
            if e["type"] in ("METRIC", "LOC", "ORG"):
                q = f"What key findings involve {e['text']}?"
                if q not in suggested_questions:
                    suggested_questions.append(q)
        if not suggested_questions and self._qa_passages:
            suggested_questions.append("What are the main findings and results in this document?")

        return KnowledgeExtractionResult(
            named_entities=entities_out,
            key_phrases=phrases_out,
            semantic_relationships=triples_out,
            domain_concepts=concepts_out,
            knowledge_graph={
                "nodes": list(node_map.values()),
                "edges": edges_out,
            },
            qa_passages=self._qa_passages,
            suggested_questions=suggested_questions[:3],
        )
