# NovaCloud Engineering Handbook RAG & Evaluation Harness

Retrieval-Augmented Generation system over **120 internal engineering documents**, evaluated end-to-end with a **42-question test harness** (32 answerable + 10 unanswerable hallucination probes), chunking ablation, 3 prompt template versions, and measured cost/latency telemetry.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate the 120-document corpus & 42-question eval set
python build_corpus_and_eval.py

# 2. Run chunking ablation, 3-prompt evaluation, and 60-query latency/cost benchmark
python eval_harness.py

# 3. Run the FastAPI demo server
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Key Results Summary

See [`EVAL.md`](EVAL.md) for the full methodology, tables, plots, and failure analysis:
- **Retrieval**: `100.0%` Recall@1 / Recall@3 / MRR across 120 documents (`Small 220/40` selected).
- **Prompt iteration (`v1_basic` -> `v2_grounded` -> `v3_strict_cited`)**: Key-term accuracy improved from `56.25%` to `68.75%`; unanswerable hallucination decline rate improved from `0.0%` to `70.0%`.
- **Latency & Cost (60 queries, CPU)**: `p50 = 432.92 ms`, `p95 = 1958.30 ms`, `$0.00` local (`$4.08e-5 / query` equivalent cloud token cost).
