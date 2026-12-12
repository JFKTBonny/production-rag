"""Wire every stage together. This is the file to read first after the README.

Two flows live here:

INGEST   path -> load -> (unchanged? skip) -> chunk -> embed (reusing cached
         vectors) -> atomically replace in store -> (optionally) prune deleted files

ANSWER   question -> retrieve -> (nothing relevant? abstain without calling the
         LLM) -> generate -> (model abstained? say so) -> validate citations -> log

The pipeline depends only on interfaces (VectorStore, Embedder, Reranker,
Generator), so tests construct it with fakes and production builds it from
Settings via ``RAGPipeline.from_settings``.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rag.config import Settings
from rag.embeddings import Embedder, build_embedder
from rag.generation import (
    PROMPT_VERSION,
    Generator,
    build_generator,
    extract_citations,
    is_no_answer,
)
from rag.ingestion import TokenCounter, chunk_document, default_token_counter, iter_documents
from rag.ingestion.loaders import source_id
from rag.models import Answer, Citation, Document
from rag.observability import stage_timer
from rag.retrieval import CrossEncoderReranker, HybridRetriever, PassthroughReranker
from rag.store.base import SearchFilters, VectorStore

log = logging.getLogger(__name__)

NO_CONTEXT_MESSAGE = (
    "I couldn't find anything in the knowledge base that answers this question. "
    "Try rephrasing it, or check that the relevant documents have been ingested."
)
NO_ANSWER_MESSAGE = (
    "The documents I found don't contain enough information to answer this question reliably."
)


@dataclass(slots=True)
class IngestReport:
    indexed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    chunks_written: int = 0
    embeddings_computed: int = 0
    embeddings_reused: int = 0

    def summary(self) -> dict[str, int]:
        return {
            "indexed": len(self.indexed),
            "skipped_unchanged": len(self.skipped),
            "deleted": len(self.deleted),
            "errors": len(self.errors),
            "chunks_written": self.chunks_written,
            "embeddings_computed": self.embeddings_computed,
            "embeddings_reused": self.embeddings_reused,
        }


class RAGPipeline:
    def __init__(
        self,
        *,
        store: VectorStore,
        embedder: Embedder,
        retriever: HybridRetriever,
        generator: Generator | None,
        chunk_size_tokens: int,
        chunk_overlap_tokens: int,
        token_counter: TokenCounter,
    ):
        self.store = store
        self.embedder = embedder
        self.retriever = retriever
        self.generator = generator
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.count_tokens = token_counter

    @classmethod
    def from_settings(
        cls, settings: Settings, *, with_generator: bool = True, init_schema: bool = True
    ) -> RAGPipeline:
        from rag.store.postgres import PostgresStore  # imported lazily: needs psycopg

        store = PostgresStore(
            settings.database_url,
            settings.embedding_dim,
            pool_min=settings.db_pool_min,
            pool_max=settings.db_pool_max,
            hnsw_ef_search=settings.hnsw_ef_search,
            hnsw_iterative_scan=settings.hnsw_iterative_scan,
        )
        if init_schema:
            store.init_schema()
        embedder = build_embedder(settings)
        reranker = (
            CrossEncoderReranker(settings.reranker_model)
            if settings.rerank_enabled
            else PassthroughReranker()
        )
        retriever = HybridRetriever(
            store,
            embedder,
            reranker,
            candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
            rerank_pool=settings.rerank_pool,
            min_rerank_score=settings.min_rerank_score if settings.rerank_enabled else 0.0,
            top_k=settings.final_top_k,
            max_chunks_per_source=settings.max_chunks_per_source,
        )
        return cls(
            store=store,
            embedder=embedder,
            retriever=retriever,
            generator=build_generator(settings) if with_generator else None,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
            token_counter=default_token_counter(),
        )

    def close(self) -> None:
        self.store.close()

    # =================================================================== INGEST
    def ingest_document(self, doc: Document, *, force: bool = False) -> tuple[str, int, int]:
        """Index one document. Returns (status, computed, reused).

        status is "skipped" when the document's content and embedding model are
        unchanged since the last ingest, else "indexed".
        """
        model = self.embedder.model_name
        if not force and self.store.document_state(doc.source) == (doc.content_hash, model):
            return "skipped", 0, 0

        chunks = chunk_document(
            doc, self.chunk_size_tokens, self.chunk_overlap_tokens, self.count_tokens
        )
        if not chunks:
            log.warning("document produced no chunks", extra={"source": doc.source})
            self.store.delete_document(doc.source)
            return "indexed", 0, 0

        # Reuse vectors for chunks whose exact embedding text was seen before.
        cache = {} if force else self.store.cached_embeddings(doc.source, model)
        vectors = np.zeros((len(chunks), self.embedder.dim), dtype=np.float32)
        missing = []
        for i, chunk in enumerate(chunks):
            cached = cache.get(chunk.embedding_hash)
            if cached is not None:
                vectors[i] = cached
            else:
                missing.append(i)
        if missing:
            fresh = self.embedder.embed_documents([chunks[i].embedding_text() for i in missing])
            vectors[missing] = fresh

        self.store.replace_document(doc, chunks, vectors, model)
        return "indexed", len(missing), len(chunks) - len(missing)

    def ingest_path(
        self, path: str | Path, *, force: bool = False, prune: bool = False
    ) -> IngestReport:
        """Ingest every supported file under ``path``.

        prune=True also deletes stored documents under ``path`` whose files no
        longer exist - without it, deleted files keep being retrieved forever.
        """
        report = IngestReport()
        seen: set[str] = set()
        for doc in iter_documents(Path(path), errors=report.errors):
            seen.add(doc.source)
            try:
                status, computed, reused = self.ingest_document(doc, force=force)
            except Exception as exc:
                log.exception("failed to ingest document", extra={"source": doc.source})
                report.errors.append(f"{doc.source}: {exc}")
                continue
            if status == "skipped":
                report.skipped.append(doc.source)
            else:
                report.indexed.append(doc.source)
                report.embeddings_computed += computed
                report.embeddings_reused += reused
                report.chunks_written += computed + reused

        if prune:
            root = Path(path)
            prefix = source_id(root)
            if root.is_dir():
                prefix = prefix.rstrip("/") + "/"
            # Safety: never prune if loading failed, or we might wipe the index
            # because of a transient error (e.g. an unmounted volume).
            if report.errors:
                log.warning("prune skipped because ingestion had errors")
            else:
                for source in self.store.list_sources(prefix):
                    if source not in seen:
                        self.store.delete_document(source)
                        report.deleted.append(source)

        log.info("ingest complete", extra={"path": str(path), **report.summary()})
        return report

    # =================================================================== ANSWER
    def retrieve(
        self, question: str, *, top_k: int | None = None, filters: SearchFilters | None = None
    ):
        return self.retriever.retrieve(question, top_k=top_k, filters=filters)

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        filters: SearchFilters | None = None,
    ) -> Answer:
        if self.generator is None:
            raise RuntimeError("pipeline was built without a generator")
        request_id = uuid.uuid4().hex[:12]
        timings: dict[str, float] = {}

        with stage_timer(timings, "total"):
            with stage_timer(timings, "retrieve"):
                contexts = self.retriever.retrieve(
                    question, top_k=top_k, filters=filters, timings=timings
                )

            # Abstain early: no relevant context means no LLM call. This is both
            # the cheapest and the most honest response.
            if not contexts:
                result = Answer(question, NO_CONTEXT_MESSAGE, False, [], [], timings, request_id)
            else:
                with stage_timer(timings, "generate"):
                    generation = self.generator.generate(question, contexts)
                citations: list[Citation]
                if is_no_answer(generation.text):
                    text, citations, answered = NO_ANSWER_MESSAGE, [], False
                else:
                    text, citations = extract_citations(generation.text, contexts)
                    answered = True
                    if not citations:
                        log.warning("answer has no citations", extra={"request_id": request_id})
                result = Answer(
                    question,
                    text,
                    answered,
                    citations,
                    contexts,
                    timings,
                    request_id,
                    usage=generation.usage,
                )

        log.info(
            "answer",
            extra={
                "request_id": request_id,
                "answered": result.answered,
                "prompt_version": PROMPT_VERSION,
                "contexts": [(c.id, c.document_source, round(c.score, 4)) for c in result.contexts],
                "cited": [c.number for c in result.citations],
                "timings_ms": timings,
                "usage": result.usage,
            },
        )
        return result
