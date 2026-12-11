"""Memory-bounded streaming content extractors for 200MB+ files and arbitrary text types."""

from __future__ import annotations

import codecs
import csv
import gc
import io
import json
import os
import re
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterator
import xml.etree.ElementTree as ET


WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
HYPHEN_WRAP_RE = re.compile(r"([a-z])-\s*\n\s*([a-z])")
FENCED_CODE_RE = re.compile(r"```[\s\S]*?```", flags=re.MULTILINE)
CLI_COMMAND_LINE_RE = re.compile(
    r"^\s*(?:[!$%>]\s*(?:python\d*|pytest|pip\d*|uvicorn|git|npm|node|curl|bash|sh|cd|ls|cp|mv|mkdir)\b.*|[├└│─]+──.*|[A-Za-z]:\\[^\s]+|/(?:Users|home|opt|var|etc|usr)/[^\s]+)$",
    flags=re.MULTILINE,
)
INLINE_CITATION_RE = re.compile(r"\s*\[\d+(?:\s*[,–\-]\s*\d+)*\]")
ALLCAPS_AUTHOR_LINE_RE = re.compile(
    r"^(?:\d+\s*,\s*)?[A-Z][A-Z\s.\-'\u00C0-\u017F]{4,},?\s*(?:\((?:Senior\s+|Life\s+)?Member,\s*IEEE\),?)?$"
)
AUTHOR_AFFIL_LINE_RE = re.compile(
    r"^(?:"
    r"associate editor.*|"
    r"manuscript received.*|"
    r"this work was supported.*|"
    r"the associate editor.*|"
    r"\d*(?:department|departamento|school|faculty|college|center|centre|universidad|university|institute)\b.*|"
    r".*,\s*university\s+(?:of|in)\b.*|"
    r".*@.*\.(?:edu|org|com|ac\.[a-z]+)"
    r")",
    flags=re.IGNORECASE,
)
BOILERPLATE_LINE_RE = re.compile(
    r"^(?:"
    r"received\s+\d+\s+[A-Za-z]+\s+\d{4}.*accepted|"
    r"digital object identifier\s+10\.|"
    r"authorized licensed use limited to|"
    r"(?:\d{4}\s+the authors\.\s+)?this work is licensed under|"
    r"for more information,\s+see\s+https?://creativecommons|"
    r"\d+\s+volume\s+\d+,\s+\d{4}|"
    r"volume\s+\d+,\s+\d{4}\s*\d*|"
    r"\[\d+\]\s+[A-Z]\.\s*[A-Za-z]|"
    r"(?:[A-Z]\.\s*){1,3}[A-Za-z\-]+\s+et al\.:\s+|"
    r"\d*(?:department|school|faculty)\s+of\s+"
    r")",
    flags=re.IGNORECASE,
)
REFERENCES_HEADING_RE = re.compile(
    r"^(?:references|bibliography|works cited|acknowledg(?:e)?ments?)\s*:?\s*$",
    flags=re.IGNORECASE,
)

WORD_NAMESPACE = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass
class TextSegment:
    """Single bounded semantic segment yielded from a file or text stream."""

    index: int
    text: str
    char_start: int
    char_end: int
    source_hint: str = ""  # e.g., "page 12", "chunk 4", "records 100-140"


@dataclass
class DocumentProfile:
    """Metadata and detected document type for an input source."""

    source_name: str
    file_format: str
    byte_size: int
    text_type: str
    confidence: float
    detected_domains: list[str]
    estimated_segments: int


class _StreamingHTMLStripper(HTMLParser):
    """Incremental HTML/XML text extractor ignoring script/style blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1
        elif tag_l in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"):
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in ("script", "style", "noscript", "svg") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag_l in ("p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"):
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._chunks.append(data)

    def drain(self) -> str:
        if not self._chunks:
            return ""
        text = "".join(self._chunks)
        self._chunks.clear()
        return text


def _clean_text(text: str) -> str:
    """Normalize PDF hyphen wraps, strip code/CLI noise, and normalize whitespace."""
    normalized = text.replace("\r\n", "\n")
    if "-\n" in normalized or "- \n" in normalized:
        normalized = HYPHEN_WRAP_RE.sub(r"\1\2", normalized)
    unwrapped = normalized
    # Fast guard so 200MB+ clean prose pays zero regex overhead
    if "[" in unwrapped:
        unwrapped = INLINE_CITATION_RE.sub("", unwrapped)
    if "```" in unwrapped:
        unwrapped = FENCED_CODE_RE.sub(" ", unwrapped)
    if any(
        tok in unwrapped
        for tok in ("!python", "!pip", "$ ", "/Users/", "/home/", "├──", "└──", "REFERENCES", "References", "ACKNOWLEDG", "Acknowled")
    ):
        no_cli = CLI_COMMAND_LINE_RE.sub("", unwrapped)
        lines_out: list[str] = []
        for ln in no_cli.split("\n"):
            if REFERENCES_HEADING_RE.match(ln.strip()):
                break
            lines_out.append(ln)
        candidate = "\n".join(lines_out).strip()
        if len(candidate) >= 20:
            unwrapped = candidate
    cleaned = WHITESPACE_RE.sub(" ", unwrapped)
    return MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()


def _clean_academic_pdf_page(text: str) -> tuple[str, bool]:
    """Strip IEEE/journal headers, hyphen wraps, and detect Bibliography/Author-Bio sections.

    Returns (cleaned_text, hit_references_section).
    """
    text = HYPHEN_WRAP_RE.sub(r"\1\2", text.replace("\r\n", "\n"))
    kept_lines: list[str] = []
    hit_refs = False
    citation_lines = 0

    for raw_ln in text.split("\n"):
        ln = raw_ln.strip()
        if not ln:
            kept_lines.append("")
            continue
        if REFERENCES_HEADING_RE.match(ln):
            hit_refs = True
            break
        if BOILERPLATE_LINE_RE.match(ln) or AUTHOR_AFFIL_LINE_RE.match(ln) or ALLCAPS_AUTHOR_LINE_RE.match(ln):
            if ln.startswith("["):
                citation_lines += 1
            continue
        # Drop isolated page numbers, ISSN, email, or affiliation noise lines
        if (
            re.fullmatch(r"\d{1,6}", ln)
            or ln.lower().startswith(("issn", "corresponding author", "index terms", "keywords"))
            or ("@" in ln and len(ln) < 120)
        ):
            continue
        # Drop pure numeric table rows (e.g. "41.11 19.54 38.18 32.94")
        toks = ln.split()
        if len(toks) >= 3 and sum(1 for t in toks if re.fullmatch(r"[\d.,%+-]+", t)) / len(toks) >= 0.55:
            continue
        # Strip inline bracketed citation tags like [22], [1, 2], [3-5]
        ln = INLINE_CITATION_RE.sub("", ln).strip()
        if ln:
            kept_lines.append(ln)

    if citation_lines >= 3:
        hit_refs = True

    return "\n".join(kept_lines).strip(), hit_refs


DOMAIN_PROTOTYPES: dict[str, str] = {
    "healthcare": (
        "patient clinical trial diagnosis therapy treatment symptom physician medication dosage "
        "radiology pathology cardiology oncology hospital outpatient morbidity surgical biopsy retinopathy"
    ),
    "energy_infrastructure": (
        "power grid substation transmission wind radar cyclone cellular outage lora mesh battery "
        "solar microgrid voltage megawatt kilowatt outage infrastructure distribution utility grid scada feeder"
    ),
    "legal": (
        "pursuant whereas plaintiff defendant jurisdiction jurisdictions statute statutory contract liability clause court "
        "arbitration compliance indemnification regulation enforcement litigation exemptions mandate"
    ),
    "finance": (
        "revenue ebitda quarter fiscal shareholder portfolio inflation dividend equity valuation aml clearing "
        "capital expenditure earnings margin cash flow liquidity investment bank banks swift transactions audit"
    ),
    "scientific": (
        "abstract methodology experiment hypothesis dataset baseline transformer architecture "
        "evaluation rouge bertscore attention neural network ablation empirical preprint framework"
    ),
    "technology_ai": (
        "model neural quantization latency gpu inference edge transformer decoder tokenizer "
        "pipeline benchmark software algorithm throughput parameter edge server"
    ),
}


def classify_text_type(sample_text: str, file_ext: str = "") -> tuple[str, float, list[str]]:
    """Detect document style and primary domain using TF-IDF prototype similarity + structure."""
    lower = sample_text[:30000].lower()
    ext = file_ext.lower()

    if ext in (".csv", ".tsv", ".json", ".jsonl", ".log"):
        return "structured_report", 0.92, ["structured-data"]

    from sklearn.feature_extraction.text import TfidfVectorizer

    labels = list(DOMAIN_PROTOTYPES.keys())
    corpus = [DOMAIN_PROTOTYPES[k] for k in labels] + [lower]
    mat = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(corpus)
    doc_vec = mat[-1]
    sims = (mat[:-1] @ doc_vec.T).toarray().ravel()

    ranked = sorted(zip(labels, sims), key=lambda x: -x[1])
    top_domain, top_sim = ranked[0]
    domains = [dom for dom, sc in ranked[:2] if sc >= 0.08 and sc >= top_sim * 0.65]
    if not domains:
        domains = ["general"]

    lines = [ln.strip() for ln in sample_text.splitlines() if ln.strip()]
    avg_line_len = sum(len(ln) for ln in lines) / max(len(lines), 1)
    speaker_turns = sum(
        1 for ln in lines[:80] if re.match(r"^[A-Z][a-zA-Z0-9_ ]{1,24}:\s+", ln)
    )

    review_hits = len(re.findall(r"\b(?:stars|rating|review:|pros:|cons:)\b", lower))
    if speaker_turns >= 4 or review_hits >= 2:
        return "conversational_review", 0.85, domains
    if top_domain == "scientific" and top_sim >= 0.08 or "abstract" in lower[:1200]:
        return "academic_scientific", round(float(max(0.78, min(0.96, 0.72 + top_sim))), 2), domains
    if top_domain in ("legal", "finance") and top_sim >= 0.055:
        return "legal_financial", round(float(max(0.76, min(0.95, 0.72 + top_sim))), 2), domains
    if top_domain == "healthcare" and top_sim >= 0.10:
        return "healthcare_clinical", round(float(max(0.78, min(0.95, 0.72 + top_sim))), 2), domains
    if top_domain == "energy_infrastructure" and top_sim >= 0.06:
        return "technical_infrastructure", round(float(max(0.78, min(0.95, 0.72 + top_sim))), 2), domains
    if len(lines) >= 5 and avg_line_len > 90:
        return "article", 0.82, domains
    if len(sample_text) < 2500:
        return "paragraph", 0.80, domains
    return "mixed_prose", 0.75, domains


def _split_buffer_at_boundary(buf: str, start: int, target_chars: int) -> tuple[str, int]:
    """Split buffer cleanly from `start` near target_chars without copying the whole tail."""
    buf_len = len(buf)
    limit = min(buf_len, start + target_chars + 250)
    end_cap = min(buf_len, start + target_chars)
    if target_chars <= 800:
        # In compact multi-paragraph mode, isolate individual paragraphs cleanly so unrelated topics don't merge.
        para_cut = buf.find("\n\n", start + 100, end_cap)
        if para_cut != -1:
            head = buf[start:para_cut].strip()
            next_pos = para_cut
            while next_pos < buf_len and buf[next_pos] in " \n\t":
                next_pos += 1
            return head, next_pos

    min_cut = start + 40 if target_chars <= 800 else start + int(target_chars * 0.55)

    cut = buf.rfind("\n\n", min_cut, end_cap)
    if cut == -1:
        cut = buf.rfind(". ", min_cut, end_cap)
        if cut != -1:
            cut += 1
    if cut == -1:
        cut = buf.rfind(" ", start + int(target_chars * 0.65), end_cap)
    if cut == -1 or cut <= start:
        cut = min(end_cap, limit)

    head = buf[start:cut].strip()
    next_pos = cut
    while next_pos < buf_len and buf[next_pos] in " \n\t":
        next_pos += 1
    return head, next_pos


def _emit_buffered_segments(
    raw_chunks: Iterator[tuple[str, str]],
    target_chars: int = 2400,
    overlap_chars: int = 180,
) -> Iterator[TextSegment]:
    """Assemble arbitrarily sized raw text pieces into bounded semantic segments in O(n) time."""
    buffer = ""
    last_hint = ""
    idx = 0
    char_cursor = 0

    for piece, hint in raw_chunks:
        if not piece:
            continue
        cleaned = _clean_text(piece)
        if not cleaned:
            continue
        buffer = f"{buffer}\n\n{cleaned}" if buffer else cleaned
        if hint:
            last_hint = hint

        pos = 0
        buf_len = len(buffer)
        split_threshold = 220 if (target_chars <= 800 and "\n\n" in buffer) else target_chars
        while (buf_len - pos) >= split_threshold:
            if target_chars <= 800 and "\n\n" not in buffer[pos:] and (buf_len - pos) < target_chars:
                break
            emit_text, next_pos = _split_buffer_at_boundary(buffer, pos, target_chars)
            if not emit_text or next_pos <= pos:
                break
            yield TextSegment(
                index=idx,
                text=emit_text,
                char_start=char_cursor,
                char_end=char_cursor + len(emit_text),
                source_hint=last_hint,
            )
            idx += 1
            char_cursor += max(next_pos - pos, 1)
            if overlap_chars > 0 and (next_pos - pos) > overlap_chars:
                back = max(pos, next_pos - overlap_chars)
                sp = buffer.find(" ", back, next_pos)
                pos = (sp + 1) if sp != -1 else next_pos
            else:
                pos = next_pos
            split_threshold = 220 if (target_chars <= 800 and "\n\n" in buffer[pos:]) else target_chars

        if pos > 0:
            buffer = buffer[pos:]

    if target_chars <= 800 and "\n\n" in buffer:
        while "\n\n" in buffer:
            para_cut = buffer.find("\n\n", 100)
            if para_cut == -1:
                break
            head = buffer[:para_cut].strip()
            if not head:
                break
            yield TextSegment(
                index=idx,
                text=head,
                char_start=char_cursor,
                char_end=char_cursor + len(head),
                source_hint=last_hint,
            )
            idx += 1
            char_cursor += para_cut + 2
            buffer = buffer[para_cut + 2 :].lstrip(" \n\t")

    if buffer.strip():
        final_text = buffer.strip()
        yield TextSegment(
            index=idx,
            text=final_text,
            char_start=char_cursor,
            char_end=char_cursor + len(final_text),
            source_hint=last_hint,
        )


def _stream_plain_text_file(path: Path, chunk_bytes: int = 65536) -> Iterator[tuple[str, str]]:
    """Stream text/markdown/log files in bounded binary chunks with zero whole-file buffering."""
    read_size = min(chunk_bytes, 131072)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    chunk_num = 0
    with path.open("rb") as fh:
        while True:
            raw = fh.read(read_size)
            if not raw:
                tail = decoder.decode(b"", final=True)
                if tail:
                    yield tail, f"block {chunk_num}"
                break
            chunk_num += 1
            decoded = decoder.decode(raw, final=False)
            if decoded:
                yield decoded, f"block {chunk_num}"


def _stream_pdf_file(path: Path) -> Iterator[tuple[str, str]]:
    """Stream PDF page-by-page using PyMuPDF (fast) with pypdf fallback."""
    try:
        import pymupdf

        doc = pymupdf.open(str(path))
        in_trailing_refs = False
        try:
            for page_idx in range(len(doc)):
                if in_trailing_refs:
                    break
                page = doc.load_page(page_idx)
                raw = page.get_text("text") or ""
                text, hit_refs = _clean_academic_pdf_page(raw)
                if text:
                    yield text, f"page {page_idx + 1}"
                if hit_refs and page_idx >= max(1, int(len(doc) * 0.55)):
                    in_trailing_refs = True
                if (page_idx + 1) % 100 == 0:
                    gc.collect()
        finally:
            doc.close()
        return
    except ImportError:
        pass

    from pypdf import PdfReader

    reader = PdfReader(str(path))
    in_trailing_refs = False
    total_pages = len(reader.pages)
    for page_idx, page in enumerate(reader.pages):
        if in_trailing_refs:
            break
        raw = page.extract_text() or ""
        text, hit_refs = _clean_academic_pdf_page(raw)
        if text:
            yield text, f"page {page_idx + 1}"
        if hit_refs and page_idx >= max(1, int(total_pages * 0.55)):
            in_trailing_refs = True
        if (page_idx + 1) % 100 == 0:
            gc.collect()


def _stream_docx_file(path: Path) -> Iterator[tuple[str, str]]:
    """Stream DOCX paragraphs via XML iterparse without loading full XML DOM."""
    para_tag = f"{WORD_NAMESPACE}p"
    text_tag = f"{WORD_NAMESPACE}t"
    batch: list[str] = []
    para_count = 0

    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return
        with zf.open("word/document.xml") as xml_stream:
            context = ET.iterparse(xml_stream, events=("end",))
            for _, elem in context:
                if elem.tag == para_tag:
                    para_text = "".join(t.text or "" for t in elem.iter(text_tag)).strip()
                    elem.clear()
                    if para_text:
                        batch.append(para_text)
                        para_count += 1
                        if len(batch) >= 25:
                            yield "\n\n".join(batch), f"paragraphs {para_count - len(batch) + 1}-{para_count}"
                            batch.clear()
            if batch:
                yield "\n\n".join(batch), f"paragraphs {para_count - len(batch) + 1}-{para_count}"


def _stream_html_file(path: Path, chunk_bytes: int = 512 * 1024) -> Iterator[tuple[str, str]]:
    """Stream HTML/XML through incremental parser."""
    stripper = _StreamingHTMLStripper()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    block_idx = 0
    with path.open("rb") as fh:
        while True:
            raw = fh.read(chunk_bytes)
            if not raw:
                tail = decoder.decode(b"", final=True)
                if tail:
                    stripper.feed(tail)
                stripper.close()
                drained = stripper.drain()
                if drained.strip():
                    yield drained, f"html block {block_idx}"
                break
            block_idx += 1
            stripper.feed(decoder.decode(raw, final=False))
            drained = stripper.drain()
            if drained.strip():
                yield drained, f"html block {block_idx}"


def _stream_csv_file(path: Path, delimiter: str = ",") -> Iterator[tuple[str, str]]:
    """Convert streaming CSV/TSV rows into readable prose records."""
    batch: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter=delimiter)
        headers = next(reader, None)
        if not headers:
            return
        for row_idx, row in enumerate(reader, start=1):
            pairs = [
                f"{headers[i].strip() if i < len(headers) else f'col_{i}'}: {val.strip()}"
                for i, val in enumerate(row)
                if val and val.strip()
            ]
            if pairs:
                batch.append("; ".join(pairs) + ".")
            if len(batch) >= 40:
                yield "\n".join(batch), f"rows {row_idx - len(batch) + 1}-{row_idx}"
                batch.clear()
        if batch:
            yield "\n".join(batch), "final rows"


def _flatten_json_obj(obj: object, prefix: str = "") -> str:
    """Flatten JSON dict/list into concise prose sentence."""
    if isinstance(obj, dict):
        parts = []
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                nested = _flatten_json_obj(v, key)
                if nested:
                    parts.append(nested)
            elif v is not None and str(v).strip():
                parts.append(f"{key}: {v}")
        return "; ".join(parts) + ("." if parts else "")
    if isinstance(obj, list):
        items = [_flatten_json_obj(item, prefix) for item in obj[:50]]
        return " ".join(i for i in items if i)
    return str(obj)


def _stream_json_file(path: Path, is_jsonl: bool) -> Iterator[tuple[str, str]]:
    """Stream JSONL line-by-line or safely chunk standard JSON files."""
    if is_jsonl:
        batch: list[str] = []
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    prose = _flatten_json_obj(obj)
                except json.JSONDecodeError:
                    prose = line
                if prose:
                    batch.append(prose)
                if len(batch) >= 30:
                    yield "\n".join(batch), f"records {idx - len(batch) + 1}-{idx}"
                    batch.clear()
            if batch:
                yield "\n".join(batch), "final records"
        return

    # For regular JSON up to moderate size load normally; for huge JSON extract top-level strings streamingly
    size = path.stat().st_size
    if size <= 40 * 1024 * 1024:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            batch: list[str] = []
            for idx, item in enumerate(data, start=1):
                prose = _flatten_json_obj(item)
                if prose:
                    batch.append(prose)
                if len(batch) >= 30:
                    yield "\n".join(batch), f"items {idx - len(batch) + 1}-{idx}"
                    batch.clear()
            if batch:
                yield "\n".join(batch), "final items"
        else:
            yield _flatten_json_obj(data), "json document"
    else:
        # Huge single-file JSON fallback: stream quoted text blocks safely without OOM
        for chunk, hint in _stream_plain_text_file(path):
            yield re.sub(r'[{}\[\]"]+', " ", chunk), hint


def iter_segments_from_text(
    text: str,
    target_chars: int = 2400,
    overlap_chars: int = 180,
) -> Iterator[TextSegment]:
    """Yield bounded segments from an in-memory string (split streamingly)."""
    step = 1024 * 1024

    def _raw() -> Iterator[tuple[str, str]]:
        for offset in range(0, len(text), step):
            yield text[offset : offset + step], f"offset {offset}"

    yield from _emit_buffered_segments(_raw(), target_chars=target_chars, overlap_chars=overlap_chars)


def iter_segments_from_file(
    file_path: str | Path,
    target_chars: int = 2400,
    overlap_chars: int = 180,
    stream_chunk_bytes: int = 1024 * 1024,
) -> Iterator[TextSegment]:
    """Stream extracted semantic segments from TXT, PDF, DOCX, HTML, CSV, JSON, etc."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        raw_iter = _stream_pdf_file(path)
    elif ext == ".docx":
        raw_iter = _stream_docx_file(path)
    elif ext in (".html", ".htm", ".xml"):
        raw_iter = _stream_html_file(path)
    elif ext == ".csv":
        raw_iter = _stream_csv_file(path, delimiter=",")
    elif ext == ".tsv":
        raw_iter = _stream_csv_file(path, delimiter="\t")
    elif ext == ".jsonl":
        raw_iter = _stream_json_file(path, is_jsonl=True)
    elif ext == ".json":
        raw_iter = _stream_json_file(path, is_jsonl=False)
    else:
        raw_iter = _stream_plain_text_file(path, chunk_bytes=stream_chunk_bytes)

    yield from _emit_buffered_segments(
        raw_iter, target_chars=target_chars, overlap_chars=overlap_chars
    )


def profile_text(text: str, source_name: str = "Direct Text Input") -> DocumentProfile:
    """Profile an in-memory text input."""
    byte_size = len(text.encode("utf-8", errors="replace"))
    text_type, conf, domains = classify_text_type(text[:30000])
    est = max(1, (len(text) + 2199) // 2200)
    return DocumentProfile(
        source_name=source_name,
        file_format="raw_text",
        byte_size=byte_size,
        text_type=text_type,
        confidence=conf,
        detected_domains=domains,
        estimated_segments=est,
    )


def profile_file(file_path: str | Path) -> DocumentProfile:
    """Inspect a file's size, format, and sample text without reading it entirely into RAM."""
    path = Path(file_path)
    byte_size = os.path.getsize(path)
    ext = path.suffix.lower() or ".txt"

    sample_parts: list[str] = []
    collected = 0
    for seg in iter_segments_from_file(path, target_chars=2400, overlap_chars=0):
        sample_parts.append(seg.text)
        collected += len(seg.text)
        if collected >= 20000:
            break

    sample_text = "\n\n".join(sample_parts)
    text_type, conf, domains = classify_text_type(sample_text, file_ext=ext)
    # Approximate segment count from byte size if text/structured, or conservative floor
    est_segments = max(len(sample_parts), int(byte_size / 2200) if ext not in (".pdf", ".docx") else int(byte_size / 4500))
    return DocumentProfile(
        source_name=path.name,
        file_format=ext.lstrip(".") or "txt",
        byte_size=byte_size,
        text_type=text_type,
        confidence=conf,
        detected_domains=domains,
        estimated_segments=max(1, est_segments),
    )
