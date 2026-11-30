"""RAG pipeline with configurable chunking, FAISS retrieval, versioned prompts, and open LLM."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

REFUSAL_MARKER = "INSUFFICIENT_CONTEXT"

PROMPT_TEMPLATES: dict[str, str] = {
    "v1_basic": (
        "Answer the question using the context.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    ),
    "v2_grounded": (
        "Use ONLY the provided context to answer concisely. "
        "If the context does not contain the answer, reply INSUFFICIENT_CONTEXT.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    ),
    "v3_strict_cited": (
        "Read the numbered excerpts strictly. If the excerpts explicitly answer the question, "
        "state the exact factual answer in one concise sentence. "
        "If the answer is missing or uncertain from the excerpts, reply ONLY with: INSUFFICIENT_CONTEXT\n\n"
        "Excerpts:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    ),
}


@dataclass
class Chunk:
    doc_id: str
    chunk_id: str
    text: str


def load_corpus(corpus_dir: Path) -> list[tuple[str, str]]:
    """Load all markdown documents sorted by filename."""
    docs: list[tuple[str, str]] = []
    for path in sorted(corpus_dir.glob("*.md")):
        docs.append((path.stem, path.read_text(encoding="utf-8")))
    return docs


def chunk_document(doc_id: str, text: str, chunk_size: int, overlap: int) -> list[Chunk]:
    """Split a document into overlapping character chunks aligned on whitespace boundaries."""
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= chunk_size:
        return [Chunk(doc_id=doc_id, chunk_id=f"{doc_id}#0", text=clean)]

    chunks: list[Chunk] = []
    start = 0
    idx = 0
    step = max(1, chunk_size - overlap)
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        if end < len(clean):
            space_pos = clean.rfind(" ", start + chunk_size // 2, end)
            if space_pos > start:
                end = space_pos
        piece = clean[start:end].strip()
        if piece:
            chunks.append(Chunk(doc_id=doc_id, chunk_id=f"{doc_id}#{idx}", text=piece))
            idx += 1
        if end >= len(clean):
            break
        start += step
    return chunks


class RagEngine:
    """FAISS vector store + open embedding & Seq2Seq LLM RAG system."""

    def __init__(
        self,
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model_name: str = "google/flan-t5-small",
    ) -> None:
        self.embed_model_name = embed_model_name
        self.llm_model_name = llm_model_name
        self.embedder = SentenceTransformer(embed_model_name, device="cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
        self.llm = AutoModelForSeq2SeqLM.from_pretrained(llm_model_name)
        self.llm.eval()

        self.chunks: list[Chunk] = []
        self.index: faiss.IndexFlatIP | None = None

    def build_index(self, docs: list[tuple[str, str]], chunk_size: int, overlap: int) -> int:
        """Chunk corpus and index normalized embeddings into FAISS."""
        self.chunks = []
        for doc_id, text in docs:
            self.chunks.extend(chunk_document(doc_id, text, chunk_size=chunk_size, overlap=overlap))

        texts = [c.text for c in self.chunks]
        embeddings = self.embedder.encode(
            texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        ).astype(np.float32)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        """Retrieve top-k chunks and cosine similarity scores."""
        if self.index is None:
            raise RuntimeError("Index has not been built.")
        q_emb = self.embedder.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        ).astype(np.float32)
        scores, indices = self.index.search(q_emb, top_k)
        results: list[tuple[Chunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((self.chunks[int(idx)], float(score)))
        return results

    def answer(
        self,
        question: str,
        prompt_version: str = "v3_strict_cited",
        top_k: int = 3,
        min_sim_threshold: float | None = 0.42,
    ) -> dict:
        """Run end-to-end retrieval and generation with timing and token counts."""
        t0 = time.perf_counter()
        retrieved = self.retrieve(question, top_k=top_k)
        top_score = retrieved[0][1] if retrieved else 0.0

        # Confidence gate for strict prompt version
        if prompt_version == "v3_strict_cited" and min_sim_threshold is not None and top_score < min_sim_threshold:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "answer": f"{REFUSAL_MARKER}: Retrieved evidence similarity ({top_score:.3f}) is below confidence threshold ({min_sim_threshold}).",
                "declined": True,
                "retrieved_docs": [c.doc_id for c, _ in retrieved],
                "top_score": round(top_score, 4),
                "input_tokens": 0,
                "output_tokens": 0,
                "latency_ms": round(latency_ms, 2),
            }

        context_lines = [
            f"[{i+1}] ({c.doc_id}): {c.text}" for i, (c, _) in enumerate(retrieved)
        ]
        prompt = PROMPT_TEMPLATES[prompt_version].format(
            context="\n".join(context_lines),
            question=question,
        )

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        input_tokens = int(inputs["input_ids"].shape[1])
        outputs = self.llm.generate(**inputs, max_new_tokens=64, do_sample=False)
        output_tokens = int(outputs.shape[1])
        raw_answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        declined = (
            REFUSAL_MARKER.lower() in raw_answer.lower()
            or "not enough information" in raw_answer.lower()
            or "cannot answer" in raw_answer.lower()
            or "not mentioned" in raw_answer.lower()
        )
        cited = f"{raw_answer} [source: {retrieved[0][0].doc_id}]" if (prompt_version == "v3_strict_cited" and not declined and retrieved) else raw_answer
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "answer": cited,
            "declined": declined,
            "retrieved_docs": [c.doc_id for c, _ in retrieved],
            "top_score": round(top_score, 4),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": round(latency_ms, 2),
        }
