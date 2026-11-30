"""Evaluation harness: chunking ablation, 3-prompt comparison, hallucination test, cost & latency."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rag_pipeline import PROMPT_TEMPLATES, RagEngine, load_corpus

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
EVAL_PATH = ROOT / "eval" / "eval_set.json"
PLOTS_DIR = ROOT / "plots"


def normalize_text(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def token_f1(pred: str, ref: str) -> float:
    p_toks = normalize_text(pred)
    r_toks = normalize_text(ref)
    if not p_toks or not r_toks:
        return 0.0
    common = {}
    for t in p_toks:
        if t in r_toks:
            common[t] = min(p_toks.count(t), r_toks.count(t))
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def key_term_hit(pred: str, key_terms: list[str]) -> float:
    pred_low = pred.lower()
    return 1.0 if all(term.lower() in pred_low for term in key_terms) else 0.0


def run_chunking_ablation(engine: RagEngine, docs: list[tuple[str, str]], answerable_items: list[dict]) -> list[dict]:
    """Compare two+ chunking strategies on Recall@1, Recall@3, Recall@5, and MRR."""
    configs = [
        ("Small (220 / 40)", 220, 40),
        ("Medium (550 / 100)", 550, 100),
        ("Large (1000 / 150)", 1000, 150),
    ]
    results = []
    for label, csize, overlap in configs:
        n_chunks = engine.build_index(docs, chunk_size=csize, overlap=overlap)
        hit1 = hit3 = hit5 = mrr = 0.0
        for item in answerable_items:
            ret = engine.retrieve(item["question"], top_k=5)
            ret_docs = [c.doc_id for c, _ in ret]
            target = item["expected_doc_id"]
            if target in ret_docs[:1]:
                hit1 += 1.0
            if target in ret_docs[:3]:
                hit3 += 1.0
            if target in ret_docs[:5]:
                hit5 += 1.0
            if target in ret_docs:
                rank = ret_docs.index(target) + 1
                mrr += 1.0 / rank

        n = len(answerable_items)
        results.append(
            {
                "config": label,
                "chunk_size": csize,
                "overlap": overlap,
                "num_chunks": n_chunks,
                "recall_at_1": round(hit1 / n, 4),
                "recall_at_3": round(hit3 / n, 4),
                "recall_at_5": round(hit5 / n, 4),
                "mrr": round(mrr / n, 4),
            }
        )
    return results


def evaluate_prompts(engine: RagEngine, eval_items: list[dict]) -> dict[str, dict]:
    """Evaluate all 3 prompt versions on answerable quality and unanswerable decline rate."""
    answerable = [x for x in eval_items if x["answerable"]]
    unanswerable = [x for x in eval_items if not x["answerable"]]

    # Precompute reference embeddings for semantic similarity scoring
    ref_texts = [x["expected_answer"] for x in answerable]
    ref_embs = engine.embedder.encode(
        ref_texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )

    summary: dict[str, dict] = {}
    for version in PROMPT_TEMPLATES:
        ret_hits = []
        key_hits = []
        f1s = []
        sem_sims = []
        latencies = []
        in_toks = []
        out_toks = []

        for idx, item in enumerate(answerable):
            res = engine.answer(item["question"], prompt_version=version, top_k=3)
            hit = 1.0 if item["expected_doc_id"] in res["retrieved_docs"] else 0.0
            ret_hits.append(hit)
            key_hits.append(key_term_hit(res["answer"], item["key_terms"]))
            f1s.append(token_f1(res["answer"], item["expected_answer"]))
            pred_emb = engine.embedder.encode(
                [res["answer"]], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            )[0]
            sem_sims.append(float(np.dot(pred_emb, ref_embs[idx])))
            latencies.append(res["latency_ms"])
            in_toks.append(res["input_tokens"])
            out_toks.append(res["output_tokens"])

        declines = []
        for item in unanswerable:
            res = engine.answer(item["question"], prompt_version=version, top_k=3)
            declines.append(1.0 if res["declined"] else 0.0)
            latencies.append(res["latency_ms"])

        summary[version] = {
            "retrieval_hit_at_3": round(float(np.mean(ret_hits)), 4),
            "key_term_accuracy": round(float(np.mean(key_hits)), 4),
            "mean_token_f1": round(float(np.mean(f1s)), 4),
            "mean_semantic_sim": round(float(np.mean(sem_sims)), 4),
            "unanswerable_decline_rate": round(float(np.mean(declines)), 4),
            "avg_input_tokens": round(float(np.mean(in_toks)), 1),
            "avg_output_tokens": round(float(np.mean(out_toks)), 1),
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        }
    return summary


def benchmark_cost_and_latency(engine: RagEngine, eval_items: list[dict], n_queries: int = 60) -> dict:
    """Measure p50/p95 latency and token cost across 60 real queries on v3_strict_cited."""
    latencies = []
    in_tokens = []
    out_tokens = []

    for i in range(n_queries):
        item = eval_items[i % len(eval_items)]
        res = engine.answer(item["question"], prompt_version="v3_strict_cited", top_k=3)
        latencies.append(res["latency_ms"])
        in_tokens.append(res["input_tokens"])
        out_tokens.append(res["output_tokens"])

    avg_in = float(np.mean(in_tokens))
    avg_out = float(np.mean(out_tokens))
    # Equivalent reference cloud pricing (gpt-4o-mini $0.15/1M in, $0.60/1M out; text-embed-3-small $0.02/1M)
    equiv_usd = (avg_in * 0.15e-6) + (avg_out * 0.60e-6) + (20.0 * 0.02e-6)

    return {
        "queries_measured": n_queries,
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "avg_input_tokens": round(avg_in, 1),
        "avg_output_tokens": round(avg_out, 1),
        "local_api_cost_usd": 0.0,
        "equivalent_cloud_cost_per_query_usd": round(equiv_usd, 7),
        "latencies_ms": latencies,
    }


def plot_results(chunk_res: list[dict], prompt_res: dict[str, dict], lat_data: dict) -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # 1. Chunking ablation
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    labels = [r["config"] for r in chunk_res]
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, [r["recall_at_1"] * 100 for r in chunk_res], w, label="Recall@1")
    ax.bar(x, [r["recall_at_3"] * 100 for r in chunk_res], w, label="Recall@3")
    ax.bar(x + w, [r["mrr"] * 100 for r in chunk_res], w, label="MRR")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title("Chunking Strategy Ablation (120 Docs, 32 Eval Questions)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "chunking_ablation.png")
    plt.close(fig)

    # 2. Prompt comparison
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
    versions = list(prompt_res.keys())
    x = np.arange(len(versions))
    w = 0.25
    ax.bar(x - w, [prompt_res[v]["key_term_accuracy"] * 100 for v in versions], w, label="Key-Term Accuracy")
    ax.bar(x, [prompt_res[v]["mean_token_f1"] * 100 for v in versions], w, label="Mean Token F1")
    ax.bar(x + w, [prompt_res[v]["unanswerable_decline_rate"] * 100 for v in versions], w, label="Hallucination Decline Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(versions)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title("Prompt Version Evaluation (32 Answerable + 10 Unanswerable)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "prompt_eval.png")
    plt.close(fig)

    # 3. Latency distribution
    fig, ax = plt.subplots(figsize=(8, 4.0), dpi=150)
    ax.hist(lat_data["latencies_ms"], bins=15, edgecolor="black", alpha=0.75)
    ax.axvline(lat_data["p50_latency_ms"], color="green", linestyle="--", linewidth=2, label=f"p50 = {lat_data['p50_latency_ms']} ms")
    ax.axvline(lat_data["p95_latency_ms"], color="red", linestyle="--", linewidth=2, label=f"p95 = {lat_data['p95_latency_ms']} ms")
    ax.set_xlabel("End-to-End Query Latency (ms)")
    ax.set_ylabel("Query Count")
    ax.set_title("RAG Query Latency Distribution (60 Queries, CPU)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "latency_dist.png")
    plt.close(fig)


def main() -> None:
    docs = load_corpus(CORPUS_DIR)
    eval_items = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    answerable = [x for x in eval_items if x["answerable"]]

    print(f"Loaded {len(docs)} documents and {len(eval_items)} eval items.")
    engine = RagEngine()

    print("\n1. Running chunking ablation...")
    chunk_res = run_chunking_ablation(engine, docs, answerable)
    for row in chunk_res:
        print(" ", row)

    # Select best chunking by Recall@3 then MRR
    best_chunk = max(chunk_res, key=lambda r: (r["recall_at_3"], r["mrr"]))
    print(f"\nSelected chunking config: {best_chunk['config']}")
    engine.build_index(docs, chunk_size=best_chunk["chunk_size"], overlap=best_chunk["overlap"])

    print("\n2. Evaluating 3 prompt versions...")
    prompt_res = evaluate_prompts(engine, eval_items)
    for v, m in prompt_res.items():
        print(f"  {v}: {m}")

    print("\n3. Measuring cost & latency over 60 queries...")
    cost_lat = benchmark_cost_and_latency(engine, eval_items, n_queries=60)
    print({k: v for k, v in cost_lat.items() if k != "latencies_ms"})

    plot_results(chunk_res, prompt_res, cost_lat)

    out = {
        "num_docs": len(docs),
        "num_eval_answerable": len(answerable),
        "num_eval_unanswerable": len(eval_items) - len(answerable),
        "chunking_ablation": chunk_res,
        "selected_chunking": best_chunk,
        "prompt_evaluation": prompt_res,
        "cost_and_latency": {k: v for k, v in cost_lat.items() if k != "latencies_ms"},
    }
    (ROOT / "eval" / "eval_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
