"""FastAPI demo server for the NovaCloud RAG assistant."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag_pipeline import RagEngine, load_corpus

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="NovaCloud Engineering Handbook RAG", version="1.0.0")

engine = RagEngine()
engine.build_index(load_corpus(ROOT / "corpus"), chunk_size=550, overlap=100)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    prompt_version: str = Field(default="v3_strict_cited")
    top_k: int = Field(default=3, ge=1, le=8)


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "indexed_chunks": len(engine.chunks)}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    return engine.answer(req.question, prompt_version=req.prompt_version, top_k=req.top_k)
