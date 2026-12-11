"""FastAPI streaming backend for SATN (no Streamlit)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import BASE_DIR, SATNConfig, UPLOAD_DIR, ensure_runtime_dirs
from app.evaluation import evaluate_summary, run_comparative_benchmark
from app.evaluation.benchmark import get_precomputed_benchmark
from app.satn import SATNPipeline, SummarizationOptions, SummarizationResult
from app.satn.features import FixedMemoryVectorizer


FRONTEND_DIR = BASE_DIR / "frontend"

ensure_runtime_dirs()
CONFIG = SATNConfig()
PIPELINE = SATNPipeline(CONFIG)

app = FastAPI(
    title="SATN — Semantic-Aware Transformer Network",
    description="Abstractive Text Summarization (200MB+ streaming) and Automated Knowledge Extraction API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# In-memory job store (lightweight metadata + finished results)
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


class TextSummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source_name: str = "Direct Text Input"
    summary_length: str = "medium"
    use_neural_decoder: bool = True
    extract_knowledge: bool = True
    run_fact_check: bool = True
    focus_query: str = ""
    backbone_model: str | None = None


class QARequest(BaseModel):
    question: str = Field(..., min_length=2)


class EvaluateRequest(BaseModel):
    prediction: str = Field(..., min_length=1)
    reference: str = Field(..., min_length=1)
    use_bertscore_model: bool = False


class BenchmarkRequest(BaseModel):
    use_neural_decoder: bool = False
    use_bertscore_model: bool = False


def _serialize_result(res: SummarizationResult) -> dict[str, Any]:
    return {
        "summary": res.summary,
        "profile": asdict(res.profile),
        "backend_used": res.backend_used,
        "processing_seconds": res.processing_seconds,
        "segments_processed": res.segments_processed,
        "clusters_formed": res.clusters_formed,
        "representative_chunks_used": res.representative_chunks_used,
        "selected_highlights": res.selected_highlights,
        "knowledge": asdict(res.knowledge) if res.knowledge else None,
        "fact_check": asdict(res.fact_check) if res.fact_check else None,
        "pipeline_stats": res.pipeline_stats,
    }


def _create_job(source_name: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "source_name": source_name,
            "status": "queued",
            "progress": {
                "stage": "queued",
                "percent": 0.0,
                "message": "Queued for SATN processing...",
                "segments_processed": 0,
            },
            "result": None,
            "error": None,
            "created_at": time.time(),
        }
    return job_id


def _update_job_progress(job_id: str, payload: dict[str, Any]) -> None:
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id]["status"] = "running"
            _JOBS[job_id]["progress"] = payload


def _run_text_job(job_id: str, req: TextSummarizeRequest) -> None:
    try:
        opts = SummarizationOptions(
            summary_length=req.summary_length,
            use_neural_decoder=req.use_neural_decoder,
            extract_knowledge=req.extract_knowledge,
            run_fact_check=req.run_fact_check,
            focus_query=req.focus_query,
            backbone_model=req.backbone_model,
        )
        res = PIPELINE.summarize_text(
            req.text,
            options=opts,
            progress_cb=lambda p: _update_job_progress(job_id, p),
            source_name=req.source_name,
        )
        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "completed"
            _JOBS[job_id]["result"] = _serialize_result(res)
    except Exception as exc:
        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "failed"
            _JOBS[job_id]["error"] = str(exc)


def _run_file_job(job_id: str, file_path: Path, opts: SummarizationOptions, cleanup: bool = True) -> None:
    try:
        res = PIPELINE.summarize_file(
            file_path,
            options=opts,
            progress_cb=lambda p: _update_job_progress(job_id, p),
        )
        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "completed"
            _JOBS[job_id]["result"] = _serialize_result(res)
    except Exception as exc:
        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "failed"
            _JOBS[job_id]["error"] = str(exc)
    finally:
        if cleanup and file_path.exists():
            try:
                file_path.unlink()
            except OSError:
                pass


async def _stream_upload_to_disk(upload: UploadFile, dest_path: Path) -> int:
    """Write uploaded file in 1MB chunks to keep RAM flat even for 200MB-512MB files."""
    total_bytes = 0
    chunk_size = CONFIG.stream_read_chunk_bytes
    with dest_path.open("wb") as out_fh:
        while True:
            chunk = await upload.read(chunk_size)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > CONFIG.max_upload_bytes:
                out_fh.close()
                dest_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds configured {CONFIG.max_upload_bytes // (1024*1024)} MB limit.",
                )
            out_fh.write(chunk)
    return total_bytes


@app.get("/")
async def serve_ui():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "SATN API is running. Frontend index.html not found."})
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "device": str(PIPELINE.engine.device),
        "backbone_model": CONFIG.backbone_model_name,
        "active_backend": PIPELINE.engine.backend_name,
        "trained_checkpoint_loaded": PIPELINE.engine.trained_checkpoint_loaded,
        "trained_datasets": PIPELINE.engine.trained_datasets,
        "max_upload_mb": CONFIG.max_upload_bytes // (1024 * 1024),
        "supported_extensions": list(CONFIG.supported_extensions),
    }


@app.post("/api/summarize/text")
async def summarize_text_sync(req: TextSummarizeRequest):
    opts = SummarizationOptions(
        summary_length=req.summary_length,
        use_neural_decoder=req.use_neural_decoder,
        extract_knowledge=req.extract_knowledge,
        run_fact_check=req.run_fact_check,
        focus_query=req.focus_query,
        backbone_model=req.backbone_model,
    )
    res = await asyncio.to_thread(
        PIPELINE.summarize_text, req.text, opts, None, req.source_name
    )
    return _serialize_result(res)


@app.post("/api/summarize/file")
async def summarize_file_sync(
    file: UploadFile = File(...),
    summary_length: str = Form("medium"),
    use_neural_decoder: bool = Form(True),
    extract_knowledge: bool = Form(True),
    run_fact_check: bool = Form(True),
    focus_query: str = Form(""),
    backbone_model: str = Form(""),
):
    filename = file.filename or "uploaded.txt"
    ext = Path(filename).suffix.lower() or ".txt"
    if ext not in CONFIG.supported_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported extension '{ext}'. Supported: {', '.join(CONFIG.supported_extensions)}",
        )

    dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:10]}_{Path(filename).name}"
    await _stream_upload_to_disk(file, dest)
    try:
        opts = SummarizationOptions(
            summary_length=summary_length,
            use_neural_decoder=use_neural_decoder,
            extract_knowledge=extract_knowledge,
            run_fact_check=run_fact_check,
            focus_query=focus_query,
            backbone_model=backbone_model or None,
        )
        res = await asyncio.to_thread(PIPELINE.summarize_file, dest, opts)
        return _serialize_result(res)
    finally:
        dest.unlink(missing_ok=True)


@app.post("/api/jobs/text")
async def create_text_job(req: TextSummarizeRequest):
    job_id = _create_job(req.source_name)
    t = threading.Thread(target=_run_text_job, args=(job_id, req), daemon=True)
    t.start()
    return {"job_id": job_id}


@app.post("/api/jobs/file")
async def create_file_job(
    file: UploadFile = File(...),
    summary_length: str = Form("medium"),
    use_neural_decoder: bool = Form(True),
    extract_knowledge: bool = Form(True),
    run_fact_check: bool = Form(True),
    focus_query: str = Form(""),
    backbone_model: str = Form(""),
):
    filename = file.filename or "uploaded.txt"
    ext = Path(filename).suffix.lower() or ".txt"
    if ext not in CONFIG.supported_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported extension '{ext}'. Supported: {', '.join(CONFIG.supported_extensions)}",
        )

    dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:10]}_{Path(filename).name}"
    await _stream_upload_to_disk(file, dest)

    job_id = _create_job(filename)
    opts = SummarizationOptions(
        summary_length=summary_length,
        use_neural_decoder=use_neural_decoder,
        extract_knowledge=extract_knowledge,
        run_fact_check=run_fact_check,
        focus_query=focus_query,
        backbone_model=backbone_model or None,
    )
    t = threading.Thread(target=_run_file_job, args=(job_id, dest, opts, True), daemon=True)
    t.start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job


@app.get("/api/jobs/{job_id}/stream")
async def stream_job(job_id: str):
    async def event_generator():
        last_sent = ""
        while True:
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
                if not job:
                    yield f"event: error\ndata: {json.dumps({'error': 'Job not found'})}\n\n"
                    return
                snapshot = {
                    "status": job["status"],
                    "progress": job["progress"],
                    "error": job["error"],
                }
            payload = json.dumps(snapshot)
            if payload != last_sent:
                yield f"data: {payload}\n\n"
                last_sent = payload
            if snapshot["status"] in ("completed", "failed"):
                return
            await asyncio.sleep(0.35)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/jobs/{job_id}/qa")
async def answer_from_extracted_knowledge(job_id: str, req: QARequest):
    """Information Retrieval & QA over sentence-level passages, summary, and KG triples."""
    from app.satn.features import STOPWORDS, WORD_RE, split_sentences

    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job or not job.get("result"):
            raise HTTPException(status_code=404, detail="Completed job result not found")
        res = job["result"]

    knowledge = res.get("knowledge") or {}
    passages = knowledge.get("qa_passages") or []
    triples = knowledge.get("semantic_relationships") or []
    query = req.question.strip()

    # Granular sentence-level passage pool (from document passages + summary) for precise QA
    candidate_sents: list[dict[str, str]] = []
    seen_s: set[str] = set()
    for p in passages:
        for s in split_sentences(p.get("text", "")):
            sl = s.lower()
            if sl not in seen_s:
                seen_s.add(sl)
                candidate_sents.append({"source": p.get("source", "document"), "text": s})
    for s in split_sentences(res.get("summary", "")):
        sl = s.lower()
        if sl not in seen_s:
            seen_s.add(sl)
            candidate_sents.append({"source": "SATN Summary", "text": s})

    vec = FixedMemoryVectorizer(n_features=1024)
    q_vec = vec.encode_texts([query])[0]
    q_words = {w.lower() for w in WORD_RE.findall(query) if w.lower() not in STOPWORDS and len(w) > 2}

    is_solution_query = any(
        w in query.lower() for w in ("what", "which", "replaced", "solution", "protocol", "model", "method", "used")
    )

    matched_passages = []
    if candidate_sents:
        p_texts = [c["text"] for c in candidate_sents]
        p_vecs = vec.encode_texts(p_texts)
        sims = p_vecs @ q_vec
        scored = []
        for idx, sim in enumerate(sims):
            txt_l = p_texts[idx].lower()
            kw_hits = sum(1 for qw in q_words if qw[:4] in txt_l)
            kw_bonus = 0.16 * (kw_hits / max(len(q_words), 1))
            has_metric_or_solution = bool(
                re.search(r"\b\d+(?:\.\d+)?\b|deployed|introduced|overcome|replaced|network|protocol|predictor|quantization", txt_l)
            )
            detail_bonus = 0.18 if (is_solution_query and has_metric_or_solution) else (0.08 if has_metric_or_solution else 0.0)
            total_sc = float(sim) + kw_bonus + detail_bonus
            if total_sc > 0.03:
                scored.append((total_sc, idx))
        scored.sort(key=lambda x: -x[0])
        for sc, idx in scored[:4]:
            matched_passages.append(
                {
                    "source": candidate_sents[idx]["source"],
                    "score": round(sc, 3),
                    "text": candidate_sents[idx]["text"],
                }
            )

    matched_triples = []
    if triples:
        t_strs = [f"{t['subject']} {t['relation'].replace('_', ' ')} {t['object']}" for t in triples]
        t_vecs = vec.encode_texts(t_strs)
        t_sims = t_vecs @ q_vec
        t_scored = []
        for idx, sim in enumerate(t_sims):
            tl = t_strs[idx].lower()
            kw_hits = sum(1 for qw in q_words if qw[:4] in tl)
            sc = float(sim) + 0.12 * (kw_hits / max(len(q_words), 1))
            if sc > 0.04:
                t_scored.append((sc, idx))
        t_scored.sort(key=lambda x: -x[0])
        for sc, idx in t_scored[:5]:
            matched_triples.append({**triples[idx], "match_score": round(sc, 3)})

    direct_answer = matched_passages[0]["text"] if matched_passages else res.get("summary", "")

    return {
        "question": query,
        "direct_answer": direct_answer,
        "summary_excerpt": res.get("summary", ""),
        "matched_triples": matched_triples,
        "matched_passages": matched_passages,
    }


@app.post("/api/evaluate")
async def evaluate_endpoint(req: EvaluateRequest):
    scores = await asyncio.to_thread(
        evaluate_summary, req.prediction, req.reference, req.use_bertscore_model
    )
    return asdict(scores)


@app.get("/api/benchmark/summary")
async def benchmark_summary_endpoint():
    return await asyncio.to_thread(get_precomputed_benchmark)


@app.post("/api/benchmark")
async def benchmark_endpoint(req: BenchmarkRequest):
    return await asyncio.to_thread(
        run_comparative_benchmark,
        req.use_neural_decoder,
        req.use_bertscore_model,
        PIPELINE,
    )
