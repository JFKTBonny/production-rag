"""Module 11 reference solutions. Try the exercises first!"""

from __future__ import annotations

import secrets
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)
    top_k: int = Field(3, ge=1, le=20)


class Hit(BaseModel):
    name: str
    snippet: str


def create_app(
    documents: dict[str, str], api_key: str | None = None, files_root: Path | None = None
) -> FastAPI:
    app = FastAPI(title="mini-rag")
    app.state.documents = dict(documents)
    app.state.files_root = Path(files_root).resolve() if files_root else None

    # ------------------------------------------------------------ dependencies
    def get_documents(request: Request) -> dict[str, str]:
        return request.app.state.documents

    def require_key(x_api_key: str | None = Header(None)) -> None:
        if api_key is None:
            return
        if not x_api_key or not secrets.compare_digest(x_api_key, api_key):
            raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")

    protected = [Depends(require_key)]

    # --------------------------------------------------------------- endpoints
    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/search", response_model=list[Hit], dependencies=protected)
    def search(req: SearchRequest, docs: dict[str, str] = Depends(get_documents)) -> list[Hit]:
        needle = req.query.lower()
        names = sorted(name for name, text in docs.items() if needle in text.lower())
        return [Hit(name=n, snippet=docs[n][:40]) for n in names[: req.top_k]]

    @app.get("/documents/{name}", dependencies=protected)
    def get_document(name: str, docs: dict[str, str] = Depends(get_documents)) -> dict[str, str]:
        if name not in docs:
            raise HTTPException(status_code=404, detail="document not found")
        return {"name": name, "text": docs[name]}

    @app.get("/files/{relative_path:path}", dependencies=protected)
    def get_file(relative_path: str, request: Request) -> dict[str, str]:
        root: Path | None = request.app.state.files_root
        if root is None:
            raise HTTPException(status_code=404, detail="file serving disabled")
        target = (root / relative_path).resolve()
        if not target.is_relative_to(root):
            raise HTTPException(status_code=400, detail="path escapes the files root")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="file not found")
        return {"path": relative_path, "content": target.read_text(encoding="utf-8")}

    return app


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
