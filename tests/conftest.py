"""Shared test fixtures: deterministic fakes for every external dependency.

The fakes are deliberately simple but *behave* like the real thing:
the hashing embedder puts texts that share words close together, so retrieval
tests exercise real ranking logic without downloading a model.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from rag.generation import Generation
from rag.ingestion import approx_token_count
from rag.models import RetrievedChunk
from rag.pipeline import RAGPipeline
from rag.retrieval import HybridRetriever
from rag.store import InMemoryStore

DIM = 256
SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


class HashingEmbedder:
    """Bag-of-words hashed into a fixed-size vector. Deterministic, instant."""

    model_name = "test-hashing-embedder"
    dim = DIM

    def __init__(self) -> None:
        self.calls = 0  # number of texts embedded, to test caching

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(DIM, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            if len(word) > 2:
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                vec[h % DIM] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += len(texts)
        return np.stack([self._embed(t) for t in texts]) if texts else np.zeros((0, DIM))

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)


class ScriptedGenerator:
    """Returns a fixed reply, recording what it was asked."""

    def __init__(self, reply: str = "The answer is in the first source [1]."):
        self.reply = reply
        self.calls: list[tuple[str, list[RetrievedChunk]]] = []

    def generate(self, question: str, chunks: Sequence[RetrievedChunk]) -> Generation:
        self.calls.append((question, list(chunks)))
        return Generation(text=self.reply, usage={"input_tokens": 100, "output_tokens": 20})


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def generator() -> ScriptedGenerator:
    return ScriptedGenerator()


@pytest.fixture
def pipeline(embedder: HashingEmbedder, generator: ScriptedGenerator) -> RAGPipeline:
    store = InMemoryStore(DIM)
    retriever = HybridRetriever(store, embedder, candidates=20, top_k=4, max_chunks_per_source=3)
    return RAGPipeline(
        store=store,
        embedder=embedder,
        retriever=retriever,
        generator=generator,
        chunk_size_tokens=120,
        chunk_overlap_tokens=20,
        token_counter=approx_token_count,
    )


@pytest.fixture
def sample_dir() -> Path:
    return SAMPLE_DIR
