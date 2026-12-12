"""production-rag: a teaching-oriented, production-grade RAG service.

Read the code in the order a request flows through it:

    ingestion/loaders.py   -> files become Documents
    ingestion/chunking.py  -> Documents become Chunks
    embeddings.py          -> Chunks become vectors
    store/postgres.py      -> vectors + text are indexed
    retrieval/retriever.py -> a question becomes ranked Chunks (hybrid + rerank)
    generation/            -> ranked Chunks become a cited Answer
    pipeline.py            -> wires all of the above together
    api.py / cli.py        -> the two ways in
"""

__version__ = "0.1.0"
