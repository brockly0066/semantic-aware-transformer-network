"""Comprehensive test suite including 200MB+ streaming verification for SATN."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import psutil
import pytest
from fastapi.testclient import TestClient

from app.api.server import app
from app.config import SATNConfig
from app.evaluation import evaluate_summary, run_comparative_benchmark
from app.extractors import classify_text_type, iter_segments_from_file, profile_file
from app.satn import SATNPipeline, SummarizationOptions


def test_text_type_classification_variants():
    assert classify_text_type(
        "Patient 54 presented with clinical symptoms, fever, diagnosis, therapy, and prescribed dosage at hospital."
    )[0] == "healthcare_clinical"
    assert classify_text_type(
        "Pursuant to Section 4, defendant retains liability under contract clause, arbitration, and court statute."
    )[0] == "legal_financial"
    assert classify_text_type(
        "Abstract: We propose a Transformer architecture evaluated on a benchmark dataset using ROUGE and BERTScore."
    )[0] == "academic_scientific"
    # Energy grid passage mentioning hospitals once must classify as infrastructure, not healthcare
    grid_type, _, grid_domains = classify_text_type(
        "CycloneGrid-AI monitors coastal substations and power grid wind speeds to protect regional hospitals "
        "during storm outages, using LoRa mesh telemetry across transmission lines."
    )
    assert grid_type == "technical_infrastructure"
    assert "energy_infrastructure" in grid_domains
    assert classify_text_type("col1,col2\n1,2", file_ext=".csv")[0] == "structured_report"


def test_fact_checker_synonym_and_stem_paraphrase():
    from app.satn.fact_checker import TokenFactConsistencyChecker

    checker = TokenFactConsistencyChecker(threshold=0.70)
    rep = checker.verify(
        "CycloneGrid-AI uses real-time radar data to isolate vulnerable lines.",
        ["CycloneGrid-AI ingests real-time Doppler radar and wind-speed telemetry to isolate vulnerable lines."],
    )
    assert rep.claims[0].is_consistent is True
    assert "uses" not in rep.claims[0].unverified_tokens


def test_multi_format_file_extraction_html_csv_jsonl_pdf_docx(tmp_path: Path):
    # HTML
    html_file = tmp_path / "sample.html"
    html_file.write_text(
        "<html><head><script>var bad=1;</script></head>"
        "<body><h1>SATN Report</h1><p>Semantic Attention improves abstractive summarization.</p></body></html>",
        encoding="utf-8",
    )
    html_text = " ".join(s.text for s in iter_segments_from_file(html_file))
    assert "Semantic Attention improves" in html_text
    assert "var bad" not in html_text

    # CSV
    csv_file = tmp_path / "metrics.csv"
    csv_file.write_text("Model,ROUGE1,BERTScore\nSATN,44.2,90.6\nLSTM,31.4,82.1\n", encoding="utf-8")
    csv_text = " ".join(s.text for s in iter_segments_from_file(csv_file))
    assert "Model: SATN" in csv_text and "ROUGE1: 44.2" in csv_text

    # JSONL
    jsonl_file = tmp_path / "records.jsonl"
    jsonl_file.write_text(
        json.dumps({"domain": "finance", "finding": "Revenue grew 18 percent in Q4"}) + "\n",
        encoding="utf-8",
    )
    jsonl_text = " ".join(s.text for s in iter_segments_from_file(jsonl_file))
    assert "Revenue grew 18 percent" in jsonl_text

    # Real DOCX from workspace
    docx_path = Path("/Users/ysreevardhanreddy/Desktop/p/Sample_paper.docx")
    if docx_path.exists():
        docx_segs = list(iter_segments_from_file(docx_path))
        assert len(docx_segs) >= 1
        assert "Knowledge-Aware" in docx_segs[0].text or "Summarization" in docx_segs[0].text

    # Real PDF from workspace
    pdf_path = Path("/Users/ysreevardhanreddy/Desktop/p/Abstrat b3 -3.pdf")
    if pdf_path.exists():
        pdf_segs = list(iter_segments_from_file(pdf_path))
        assert len(pdf_segs) >= 1
        assert "Semantic-Aware Transformer Network" in pdf_segs[0].text


def test_satn_pipeline_knowledge_and_fact_check():
    cfg = SATNConfig(allow_model_download=False)
    pipeline = SATNPipeline(cfg)

    article = (
        "Mohan Babu University researchers proposed the Semantic-Aware Transformer Network (SATN) in 2026 "
        "for abstractive text summarization and automated knowledge extraction. "
        "The SATN architecture employs a Transformer encoder with a semantic-aware attention mechanism "
        "to capture deep contextual meaning and minimize redundancy. "
        "Furthermore, the knowledge extraction module identifies named entities, key phrases, and semantic "
        "relationships across healthcare, legal analytics, finance, and scientific literature. "
        "Evaluations on CNN/DailyMail, XSum, and Gigaword using ROUGE, BERTScore, Precision, Recall, and F1-score "
        "demonstrate stronger factual consistency than baseline LSTM and vanilla Transformer models."
    )

    res = pipeline.summarize_text(
        article,
        options=SummarizationOptions(
            summary_length="medium",
            use_neural_decoder=False,
            extract_knowledge=True,
            run_fact_check=True,
        ),
    )

    assert len(res.summary) > 40
    assert res.segments_processed >= 1
    assert res.knowledge is not None
    assert len(res.knowledge.named_entities) >= 3
    assert len(res.knowledge.key_phrases) >= 3
    assert len(res.knowledge.semantic_relationships) >= 1
    assert len(res.knowledge.knowledge_graph["nodes"]) >= 2
    assert res.fact_check is not None
    assert res.fact_check.overall_consistency_score >= 0.38


def test_205mb_streaming_summarization_memory_and_speed(tmp_path: Path):
    """Generate a real 205 MB mixed-article text file and verify bounded RAM & throughput."""
    big_file = tmp_path / "corpus_205mb.txt"

    base_paragraphs = [
        (
            "In 2025, clean grid consortiums expanded solid-state utility storage across Arizona and Nevada, "
            "achieving 94 percent cycle retention across 3,500 charge cycles while reducing curtailment by 31 percent. "
            "Grid engineers integrated predictive weather models with distributed substation batteries.\n\n"
        ),
        (
            "Clinical oncology trials conducted across 18 hospitals evaluated targeted biomarker therapy for "
            "early-stage patients, observing a 42 percent improvement in progression-free survival with minimal toxicity. "
            "Electronic health record extractors aligned patient dosage histories against trial inclusion criteria.\n\n"
        ),
        (
            "Financial compliance auditors updated cross-border reporting guidelines for institutional asset managers, "
            "mandating transparent climate credit disclosures, quarterly liquidity ratios, and automated anomaly alerts.\n\n"
        ),
    ]
    block = "".join(base_paragraphs) * 200  # ~170 KB per block
    block_bytes = block.encode("utf-8")
    target_bytes = 205 * 1024 * 1024

    written = 0
    with big_file.open("wb") as fh:
        while written < target_bytes:
            fh.write(block_bytes)
            written += len(block_bytes)

    actual_mb = os.path.getsize(big_file) / (1024 * 1024)
    assert actual_mb >= 200.0

    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)

    cfg = SATNConfig(allow_model_download=False)
    pipeline = SATNPipeline(cfg)

    t0 = time.perf_counter()
    res = pipeline.summarize_file(
        big_file,
        options=SummarizationOptions(
            summary_length="medium",
            use_neural_decoder=False,
            extract_knowledge=True,
            run_fact_check=True,
        ),
    )
    elapsed = time.perf_counter() - t0
    rss_after_mb = proc.memory_info().rss / (1024 * 1024)

    print(
        f"\n[205MB Test] Size={actual_mb:.1f}MB | Segments={res.segments_processed} | "
        f"Clusters={res.clusters_formed} | Time={elapsed:.2f}s | RSS before={rss_before_mb:.1f}MB -> after={rss_after_mb:.1f}MB"
    )
    assert res.profile.byte_size >= 200 * 1024 * 1024
    assert res.segments_processed >= 10000
    assert res.pipeline_stats["extracted_mb"] >= 195.0
    assert len(res.summary) > 50
    assert res.knowledge is not None and len(res.knowledge.named_entities) > 0
    assert res.fact_check is not None
    # Verify streaming kept memory delta safely bounded (well below 1.2 GB even on 205 MB raw input)
    assert (rss_after_mb - rss_before_mb) < 1200.0


def test_knowledge_triples_and_qa_retrieval():
    client = TestClient(app)
    cyclone = (
        "Coastal utilities and IIT Madras launched CycloneGrid-AI across 140 regional substations in 2025. "
        "The platform ingests real-time Doppler radar telemetry to isolate vulnerable transmission lines, "
        "cutting outage restoration times from 19 hours to 28 minutes.\n\n"
        "However, heavy cyclone winds knocked out local cellular backhaul towers.\n\n"
        "To overcome cellular outages, engineers deployed a LoRa mesh relay network paired with a lightweight "
        "recurrent state-space predictor, reducing false grid trips to 1.4 percent."
    )
    job_id = client.post(
        "/api/jobs/text",
        json={"text": cyclone, "use_neural_decoder": False},
    ).json()["job_id"]
    for _ in range(40):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] == "completed":
            break
        time.sleep(0.1)
    res = j["result"]
    triples = res["knowledge"]["semantic_relationships"]
    assert len(triples) >= 3
    for t in triples:
        assert not t["subject"].lower().endswith(" to")
    assert len(res["knowledge"]["key_phrases"]) <= 10
    assert len(res["knowledge"]["suggested_questions"]) >= 1
    node_labels = {n["label"].lower() for n in res["knowledge"]["knowledge_graph"]["nodes"]}
    assert "deployed" not in node_labels

    qa1 = client.post(f"/api/jobs/{job_id}/qa", json={"question": "How much did restoration time drop?"}).json()
    assert "28 minutes" in qa1["direct_answer"] or "19 hours" in qa1["direct_answer"]

    qa2 = client.post(f"/api/jobs/{job_id}/qa", json={"question": "What radio protocol replaced cellular towers?"}).json()
    assert "lora mesh" in qa2["direct_answer"].lower()


def test_fastapi_endpoints_and_ui_serving():
    client = TestClient(app)

    # Custom HTML UI served (not Streamlit)
    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "SATN Studio" in r_ui.text
    assert "streamlit" not in r_ui.text.lower()

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["max_upload_mb"] >= 200

    # Text summarization + QA job flow
    r_sync = client.post(
        "/api/summarize/text",
        json={
            "text": (
                "Aurora Labs developed a battery thermal controller in 2025 that lowers peak cell "
                "heat by 27 percent during fast charging across electric delivery vans."
            ),
            "use_neural_decoder": False,
        },
    )
    assert r_sync.status_code == 200
    body = r_sync.json()
    assert "summary" in body and len(body["summary"]) > 20

    # Benchmark endpoint (real per-dataset + exact harmonic F1)
    r_bench = client.post(
        "/api/benchmark",
        json={"use_neural_decoder": False, "use_bertscore_model": False},
    )
    assert r_bench.status_code == 200
    bench_json = r_bench.json()
    assert len(bench_json["summary_table"]) == 3
    assert len(bench_json["per_dataset_summary"]) >= 6
    for row in bench_json["summary_table"] + bench_json["per_dataset_summary"]:
        p, r = row["precision"], row["recall"]
        expected_f1 = round((2 * p * r / (p + r)), 4) if (p + r) > 0 else 0.0
        assert abs(row["f1_score"] - expected_f1) <= 1e-4


def test_preprocessing_filters_code_cli_and_references():
    from app.extractors import iter_segments_from_text

    noisy_technical_doc = (
        "We propose the SATN framework combining linguistic features with semantic attention [22] "
        "to summarize long multi-domain documents without losing entity grounding [1, 4].\n\n"
        "```python\n"
        "def bad_code_noise():\n"
        "    return SATEN.forward(data.pry)\n"
        "```\n\n"
        "!python /Users/ysreevardhanreddy/Desktop/p/scripts/train_satn.py --epochs 20\n"
        "├── app/satn/model.py\n"
        "In evaluation, technol-\nogy pipelines enforce 70 percent claim grounding.\n\n"
        "ACKNOWLEDGMENTS\n"
        "We thank anonymous reviewers.\n\n"
        "REFERENCES\n"
        "[1] Author A, Comput.comcomputing.org, arXiv:1704.04530.\n"
    )
    extracted = " ".join(s.text for s in iter_segments_from_text(noisy_technical_doc))
    assert "bad_code_noise" not in extracted
    assert "data.pry" not in extracted
    assert "!python" not in extracted
    assert "[22]" not in extracted
    assert "[1, 4]" not in extracted
    assert "technology" in extracted
    assert "1704.04530" not in extracted
    assert "anonymous reviewers" not in extracted


def test_academic_pdf_boilerplate_and_hallucination_guard():
    pdf_path = Path(
        "/Users/ysreevardhanreddy/Desktop/p/Neural_Attention_Model_for_Abstractive_Text_Summarization_Using_Linguistic_Feature_Space.pdf"
    )
    if not pdf_path.exists():
        pytest.skip("Reference PDF not found")
    cfg = SATNConfig(allow_model_download=False)
    pipeline = SATNPipeline(cfg)
    res = pipeline.summarize_file(
        pdf_path,
        options=SummarizationOptions(
            summary_length="medium",
            use_neural_decoder=True,
            extract_knowledge=True,
            run_fact_check=True,
            backbone_model="facebook/bart-large-cnn",
        ),
    )
    assert "comput.com" not in res.summary.lower()
    assert "1704.04530" not in res.summary
    assert " ." not in res.summary
    assert res.summary.strip()[-1] in ".!?\"')"
    assert res.fact_check is not None
    assert res.fact_check.overall_consistency_score >= 0.70
    assert res.pipeline_stats["verbatim_plagiarism_pct"] < 10.0


def test_multi_paragraph_no_lead_bias_coverage():
    two_para = (
        "In 2025, Dr. Aravind Menon and clinical AI researchers at AIIMS deployed MedFuse-Net across "
        "regional radiology centers to screen chest radiographs and pathology summaries. Across 48,500 scans, "
        "the dual-encoder pipeline achieved 94.2 percent diagnostic sensitivity and flagged urgent anomalies "
        "within 18 seconds. However, rural clinics lacked high-wattage GPU servers capable of sustaining the "
        "250-watt model footprint during daily outpatient triage, and domain shift degraded recall by 7.6 percent.\n\n"
        "To overcome these hardware and generalization limits, the team introduced MedFuse-Lite using 4-bit "
        "weight quantization and adaptive domain normalization. Field trials confirmed that the compressed model "
        "operated below 15 watts on edge clinical tablets while restoring 93.8 percent sensitivity across rural hospitals."
    )
    cfg = SATNConfig(allow_model_download=False)
    pipeline = SATNPipeline(cfg)
    res = pipeline.summarize_text(
        two_para,
        options=SummarizationOptions(
            summary_length="medium",
            use_neural_decoder=True,
            extract_knowledge=True,
            run_fact_check=True,
            backbone_model="facebook/bart-large-cnn",
        ),
    )
    assert res.segments_processed >= 2
    assert len(res.summary.split()) >= 35
    # Verify both paragraphs and numerical metrics are preserved without truncation corruption
    low = res.summary.lower()
    assert "94.2" in res.summary or "48,500" in res.summary
    assert ("medfuse-lite" in low) or ("quantization" in low) or ("15 watt" in low) or ("93.8" in res.summary)
    assert res.fact_check is not None
    assert res.fact_check.overall_consistency_score >= 0.70
    assert res.pipeline_stats["verbatim_plagiarism_pct"] < 10.0


def test_query_focused_summarization_ranking():
    three_topic = (
        "Municipal planners in Rotterdam have transformed twelve decommissioned industrial warehouses into "
        "automated vertical aeroponic farms producing 420 metric tons of leafy greens annually using 94% less water.\n\n"
        "Meanwhile, forestry agencies across the Mediterranean basin deployed low-Earth-orbit nanosatellites with "
        "short-wave infrared sensors to detect sub-hectare forest fires within four minutes, containing 88% of wildfires.\n\n"
        "In an unrelated telecommunications breakthrough, researchers in Zurich demonstrated a 180-kilometer "
        "fiber-optic quantum key distribution network using twin-field quantum entanglement protocols at 48 kilobits per second."
    )
    cfg = SATNConfig(allow_model_download=False)
    pipeline = SATNPipeline(cfg)

    res_q = pipeline.summarize_text(
        three_topic,
        options=SummarizationOptions(
            summary_length="short",
            use_neural_decoder=False,
            focus_query="quantum encryption",
        ),
    )
    assert "quantum" in res_q.selected_highlights[0]["preview"].lower()
    assert "quantum" in res_q.summary.lower()

    res_w = pipeline.summarize_text(
        three_topic,
        options=SummarizationOptions(
            summary_length="short",
            use_neural_decoder=False,
            focus_query="wildfire detection",
        ),
    )
    assert "wildfire" in res_w.selected_highlights[0]["preview"].lower() or "forest fires" in res_w.selected_highlights[0]["preview"].lower()
    assert "wildfire" in res_w.summary.lower() or "forest fires" in res_w.summary.lower()
