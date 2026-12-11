# SATN — Semantic-Aware Transformer Network for Abstractive Text Summarization and Automated Knowledge Extraction

An end-to-end NLP system implementing the **Semantic-Aware Transformer Network (SATN)** with **streaming ≥200 MB file ingestion**, **automated knowledge extraction**, **token-level fact verification**, and a **custom FastAPI + interactive Web UI** (**no Streamlit**).

## Architecture & Reference Alignment

Grounded in the SATN project abstract and reference papers:

1. **Streaming Multi-Format Extractor (`app/extractors/streaming_reader.py`)**
   - Supports `.txt`, `.md`, `.rst`, `.log`, `.pdf` (PyMuPDF / pypdf), `.docx` (streaming `ET.iterparse` over `word/document.xml`), `.html`/`.htm`/`.xml`, `.csv`/`.tsv`, and `.json`/`.jsonl`.
   - Reads uploads in 1 MB chunks and yields bounded semantic segments so **≥200 MB files** process safely within 8 GB RAM.
   - Automatically classifies text types (`article`, `paragraph`, `academic_scientific`, `legal_financial`, `healthcare_clinical`, `conversational_review`, `structured_report`).

2. **SATN Neural Engine (`app/satn/features.py`, `clustering.py`, `model.py`, `pipeline.py`)**
   - **Linguistic Feature Space**: 16-d position, boundary, numeral, proper-noun, acronym, discourse, and domain terminology vectors + fixed-memory `HashingVectorizer`.
   - **Neural Topic Model + Dual Semantic Matching**: Variational topic projection + `alpha * f_text + beta * f_topic` matching (`0.7 / 0.3`).
   - **Semantic-Aware Attention & Cluster Pattern Layer**: Multi-head attention biased by salience gates + ClusterBART-inspired $C_p/C_n$ separation, cluster normalization, and centroid shrinking.
   - **Streaming Cluster Reservoir + MMR**: $O(n)$ memory-bounded semantic clustering across 200 MB+ corpora before hierarchical Map-Reduce abstractive generation (`sshleifer/distilbart-cnn-12-6` with fast `SATN-Semantic-Fusion` fallback).

3. **Token-Level Fact Consistency Verification (`app/satn/fact_checker.py`)**
   - Verifies summary claims, entities, and numbers against retrieved top-k evidence spans (`argmax sim(s_i, y)`).

4. **Automated Knowledge Extraction (`app/knowledge/extractor.py`)**
   - Incrementally extracts **Named Entities**, **Key Phrases**, **Semantic Relationships (`Subject -> Relation -> Object`)**, **Domain Concepts**, **Knowledge Graph JSON**, and **QA/IR evidence passages**.

5. **Evaluation & Benchmarks (`app/evaluation/`)**
   - Computes **ROUGE-1**, **ROUGE-2**, **ROUGE-L**, **Precision**, **Recall**, **F1-score**, and **BERTScore / Semantic Overlap** across Lead-2, TF-IDF, and SATN.

## Running the Web App

```bash
/Users/username/Desktop/p/.venv/bin/python3 /Users/username/Desktop/p/run_server.py
```

Then open **http://127.0.0.1:8088** in your browser (override port with `SATN_PORT`).

### Optional Pre-download of Abstractive Backbone

When online, the first neural summarization request automatically caches `sshleifer/distilbart-cnn-12-6` from Hugging Face (or set `SATN_ALLOW_DOWNLOAD=false` for instant offline fusion mode).

## Running Tests (Including 205 MB Streaming Benchmark)

```bash
/Users/username/Desktop/p/.venv/bin/python3 -m pytest -v -s /Users/username/Desktop/p/tests/test_satn_system.py
```
##REMBER TO RUN USE THE run_server.py AND FOR TESTING USE test_satn_system.py
