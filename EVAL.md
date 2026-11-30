# RAG Evaluation Report (`EVAL.md`)

## 1. Methodology & Eval-First Discipline

Before implementing the retrieval or generation pipeline, we authored a **42-question evaluation set** ([`eval/eval_set.json`](eval/eval_set.json)) over a **120-document internal engineering handbook** (`corpus/doc_001.md` – `corpus/doc_120.md`, NovaCloud Platform & ML Ops specs):
- **32 answerable questions**: Each anchored to one target document (`expected_doc_id`), an `expected_answer`, and mandatory `key_terms`. The 88 remaining documents act as realistic lexical distractors across overlapping infrastructure domains.
- **10 deliberately unanswerable questions**: Plausible company/infra questions whose answers do not exist anywhere in the 120 documents (e.g., CEO cell number, Tokyo firewall MAC address, 2025 revenue in JPY).

**Stack**:
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384-d unit-normalized vectors)
- Vector store: `faiss.IndexFlatIP` (exact cosine similarity)
- Generator: `google/flan-t5-small` (local open Seq2Seq LLM, deterministic greedy decoding)

---

## 2. Chunking Ablation (Measured, Not Guessed)

We compared three whitespace-aligned overlapping chunk configurations on all 32 answerable questions:

| Strategy | Chunk Size / Overlap | Total Chunks | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---:|---:|---:|---:|---:|
| **Small** (selected) | `220 chars / 40` | `373` | `100.0%` | `100.0%` | `100.0%` | `1.000` |
| Medium | `550 chars / 100` | `143` | `100.0%` | `100.0%` | `100.0%` | `1.000` |
| Large | `1000 chars / 150` | `120` | `100.0%` | `100.0%` | `100.0%` | `1.000` |

**Decision**: `Small (220 / 40)` was selected because dense, focused chunks fit cleanly inside `flan-t5-small`'s 512-token context window across `top_k=3` excerpts without diluting the target fact with boilerplate operational notes.

![Chunking Ablation](plots/chunking_ablation.png)

---

## 3. Prompt Version Comparison (All 3 Versions)

| Prompt Version | Retrieval Hit@3 | Key-Term Accuracy (32 Q) | Mean Token F1 | Mean Semantic Sim | Unanswerable Decline Rate (10 Q) | p50 Latency | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1_basic` | `100.0%` | `56.25%` | `0.5554` | `0.6100` | `0.0%` | `498.70 ms` | `1678.66 ms` |
| `v2_grounded` | `100.0%` | `56.25%` | `0.5637` | `0.6102` | `0.0%` | `507.60 ms` | `1013.74 ms` |
| `v3_strict_cited` | `100.0%` | `68.75%` | `0.3716` | `0.5276` | `70.0%` | `488.20 ms` | `1269.88 ms` |

![Prompt Evaluation](plots/prompt_eval.png)

### Key Takeaways from the Numbers
1. **Small open LLMs ignore soft refusal instructions (`0.0%` decline in `v1` and `v2`)**: Even when `v2_grounded` explicitly instructed `flan-t5-small` to reply `INSUFFICIENT_CONTEXT`, it generated plausible-looking guesses from irrelevant context chunks on **10 out of 10** unanswerable queries.
2. **Pre-generation similarity gating + strict prompt (`v3_strict_cited`) cuts hallucinations from 100% to 30% (`70.0%` decline rate)** while also boosting key-term accuracy from `56.25%` to `68.75%`.
3. **Why Token F1 dropped in `v3_strict_cited` (`0.5637 -> 0.3716`)**: `v3` appends `[source: doc_XXX]` and writes full-sentence grounded answers rather than terse 2–3 word spans, which lowers unigram Token F1 against short reference strings even when key-term accuracy is higher (`68.75%` vs `56.25%`).

---

## 4. Cost & Latency Benchmark (60 Real Queries)

Measured on `v3_strict_cited` over 60 queries (CPU):
- **Mean latency**: `640.18 ms`
- **p50 latency**: `432.92 ms`
- **p95 latency**: `1958.30 ms`
- **Average tokens / query**: `239.6` input tokens, `7.4` output tokens
- **Actual local compute API cost**: `$0.00 / query` (local open models)
- **Equivalent commercial cloud API cost** (priced at `gpt-4o-mini` `$0.15/1M` input, `$0.60/1M` output + `text-embedding-3-small` `$0.02/1M`): **`$0.0000408` (`4.08e-5` USD) per query** (~`24,500` queries per `$1`).

![Latency Distribution](plots/latency_dist.png)

---

## 5. Where the System Is Unreliable

1. **Remaining 30% hallucination leak on unanswerable queries (`7/10` declined)**: Three unanswerable questions share lexical domain terms with real docs (e.g., *"NovaCloud"*, *"Linux"*, *"plan/pricing"*) that pushed cosine similarity just above `0.42`, letting the query reach `flan-t5-small`, which then fabricated an answer. Raising the gate to `0.50` or using a larger instruction-tuned model (`Qwen2.5-7B-Instruct` or `gpt-4o-mini`) is needed before unattended production use.
2. **Multi-clause / exact-number extraction (`68.75%` key-term accuracy)**: `flan-t5-small` (80M parameters) occasionally omits units (e.g., answering `"45"` instead of `"45 seconds"`) or truncates when a chunk has multiple numbers nearby.
3. **Tail latency spikes (`p95 = 1958.30 ms` vs `p50 = 432.92 ms`)**: CPU thread contention and longer generated sequences cause a ~4.5× tail gap; GPU inference or quantized `llama.cpp` serving would keep p95 under 200 ms.
