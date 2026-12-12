"""End-to-end tests of ingest + answer, using the in-memory store and fakes."""

import shutil

from rag.pipeline import NO_ANSWER_MESSAGE, NO_CONTEXT_MESSAGE


def test_ingest_sample_corpus(pipeline, sample_dir):
    report = pipeline.ingest_path(sample_dir)
    assert len(report.indexed) == 3
    assert not report.errors
    assert pipeline.store.stats()["chunks"] == report.chunks_written > 3


def test_reingest_unchanged_is_skipped(pipeline, sample_dir, embedder):
    pipeline.ingest_path(sample_dir)
    calls_after_first = embedder.calls
    report = pipeline.ingest_path(sample_dir)
    assert len(report.skipped) == 3 and not report.indexed
    assert embedder.calls == calls_after_first  # nothing re-embedded


def test_changed_document_reuses_unchanged_chunk_embeddings(
    pipeline, sample_dir, embedder, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    corpus = tmp_path / "corpus"
    shutil.copytree(sample_dir, corpus)
    pipeline.ingest_path(corpus)

    target = corpus / "refund-policy.md"
    target.write_text(target.read_text() + "\n\n## New section\n\nA brand new paragraph.\n")
    before = embedder.calls
    report = pipeline.ingest_path(corpus)

    assert report.indexed == ["corpus/refund-policy.md"]
    assert report.embeddings_reused > 0
    assert embedder.calls - before == report.embeddings_computed < report.chunks_written


def test_prune_removes_deleted_files(pipeline, sample_dir, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    corpus = tmp_path / "corpus"
    shutil.copytree(sample_dir, corpus)
    pipeline.ingest_path(corpus)
    (corpus / "security-policy.md").unlink()

    report = pipeline.ingest_path(corpus, prune=True)
    assert report.deleted == ["corpus/security-policy.md"]
    assert "corpus/security-policy.md" not in pipeline.store.list_sources()


def test_retrieval_finds_exact_identifier(pipeline, sample_dir):
    pipeline.ingest_path(sample_dir)
    results = pipeline.retrieve("what does error E-4012 mean")
    target = next(r for r in results if "E-4012" in r.header)
    # Keyword search nails the rare identifier...
    assert target.scores["keyword_rank"] == 1
    # ...and fusion keeps it near the top even though the (toy) embedder
    # barely notices it. In production the cross-encoder then moves it to #1.
    assert results.index(target) < 3


def test_answer_with_citations(pipeline, sample_dir, generator):
    pipeline.ingest_path(sample_dir)
    answer = pipeline.answer("How long do I have to get a refund on an annual plan?")
    assert answer.answered
    assert [c.number for c in answer.citations] == [1]
    assert answer.citations[0].source == answer.contexts[0].document_source
    assert {"retrieve", "generate", "total"} <= answer.timings_ms.keys()
    assert len(generator.calls) == 1


def test_no_context_means_no_llm_call(pipeline, generator):
    answer = pipeline.answer("anything at all")  # empty store
    assert not answer.answered
    assert answer.text == NO_CONTEXT_MESSAGE
    assert generator.calls == []


def test_model_abstention_is_surfaced(pipeline, sample_dir, generator):
    pipeline.ingest_path(sample_dir)
    generator.reply = "NO_ANSWER"
    answer = pipeline.answer("How much does the Team plan cost?")
    assert not answer.answered
    assert answer.text == NO_ANSWER_MESSAGE
    assert answer.citations == []


def test_metadata_filter(pipeline, sample_dir):
    pipeline.ingest_path(sample_dir)
    security = [s for s in pipeline.store.list_sources() if s.endswith("security-policy.md")]
    # The question is about refunds, but the filter restricts search to one document.
    results = pipeline.retrieve("refund annual plan", filters={"sources": security})
    assert results and all(r.document_source in security for r in results)
