"""Module 11 exercises: build a small search API with FastAPI.

python prerequisites/11_web_apis_with_fastapi/exercises.py
"""

from __future__ import annotations

from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field


def create_app(
    documents: dict[str, str], api_key: str | None = None, files_root: Path | None = None
) -> FastAPI:
    """Return a FastAPI app serving `documents` (name -> text). Store them in
    app.state and read them through a dependency (not a global).

    Endpoints
    ---------
    GET  /healthz
        -> {"status": "ok"}; never requires a key.

    POST /search      body: {"query": str (1..200 chars), "top_k": int (1..20, default 3)}
        -> list of {"name": str, "snippet": str} for documents whose text
           contains the query (case-insensitive), sorted by name, at most top_k.
           snippet = the first 40 characters of the text.
        -> 422 on an invalid body (FastAPI does this for you with a pydantic model).

    GET  /documents/{name}
        -> {"name": name, "text": text}, or 404 with detail "document not found".

    GET  /files/{relative_path:path}
        -> {"path": relative_path, "content": <file text>} for a file under
           `files_root`. 400 if the resolved path escapes files_root (path
           traversal), 404 if it doesn't exist or is not a file.

    Authentication
    --------------
    If api_key is not None, /search, /documents and /files require the header
    X-API-Key to equal it (compare with secrets.compare_digest); otherwise
    respond 401. /healthz is always open.

    Use plain `def` endpoints (the work is synchronous).
    """
    raise NotImplementedError


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
