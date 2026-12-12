import tempfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

DOCS = {
    "refunds.md": "Annual plans are refundable within 14 days of purchase or renewal.",
    "runbook.md": "E-4012 means storage quorum lost. Do not restart storage nodes.",
    "security.md": "Refund requests never require sharing passwords.",
}
KEY = {"X-API-Key": "secret"}


def _client(m, api_key=None, files_root=None):
    app = m.create_app(DOCS, api_key=api_key, files_root=files_root)
    assert isinstance(app, FastAPI), "create_app must return a FastAPI instance"
    return TestClient(app)


def check_health(m):
    """GET /healthz works without a key"""
    c = _client(m, api_key="secret")
    r = c.get("/healthz")
    assert r.status_code == 200 and r.json() == {"status": "ok"}, r.text


def check_search(m):
    """POST /search filters case-insensitively, sorts, limits, snippets"""
    c = _client(m)
    r = c.post("/search", json={"query": "REFUND"})
    assert r.status_code == 200, r.text
    assert r.json() == [
        {"name": "refunds.md", "snippet": DOCS["refunds.md"][:40]},
        {"name": "security.md", "snippet": DOCS["security.md"][:40]},
    ], r.json()
    assert len(c.post("/search", json={"query": "e", "top_k": 1}).json()) == 1
    assert c.post("/search", json={"query": "zzz"}).json() == []


def check_search_validation(m):
    """POST /search returns 422 for invalid bodies"""
    c = _client(m)
    for body in (
        {"query": ""},
        {"query": "x" * 201},
        {"query": "a", "top_k": 0},
        {"query": "a", "top_k": 21},
        {},
    ):
        r = c.post("/search", json=body)
        assert r.status_code == 422, f"{body} -> {r.status_code}, expected 422"


def check_documents(m):
    """GET /documents/{name} returns the document or 404"""
    c = _client(m)
    r = c.get("/documents/runbook.md")
    assert r.status_code == 200 and r.json() == {"name": "runbook.md", "text": DOCS["runbook.md"]}
    r = c.get("/documents/missing.md")
    assert r.status_code == 404 and r.json()["detail"] == "document not found", r.text


def check_auth(m):
    """protected endpoints require the right X-API-Key"""
    c = _client(m, api_key="secret")
    assert c.post("/search", json={"query": "a"}).status_code == 401
    assert c.post("/search", json={"query": "a"}, headers={"X-API-Key": "nope"}).status_code == 401
    assert c.post("/search", json={"query": "a"}, headers=KEY).status_code == 200
    assert c.get("/documents/refunds.md").status_code == 401
    assert c.get("/documents/refunds.md", headers=KEY).status_code == 200


def check_state_not_global(m):
    """each app keeps its own documents (app.state, not a global)"""
    a = TestClient(m.create_app({"a.md": "alpha"}))
    b = TestClient(m.create_app({"b.md": "beta"}))
    assert a.get("/documents/a.md").status_code == 200
    assert b.get("/documents/a.md").status_code == 404


def check_files_and_traversal(m):
    """GET /files serves files under the root and blocks traversal"""
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        root = base / "public"
        (root / "sub").mkdir(parents=True)
        (root / "sub" / "a.txt").write_text("hello")
        (base / "secret.txt").write_text("TOP SECRET")
        c = _client(m, api_key="secret", files_root=root)
        r = c.get("/files/sub/a.txt", headers=KEY)
        assert r.status_code == 200 and r.json() == {"path": "sub/a.txt", "content": "hello"}
        assert c.get("/files/sub/a.txt").status_code == 401
        r = c.get("/files/..%2Fsecret.txt", headers=KEY)
        assert r.status_code == 400 and "TOP SECRET" not in r.text, f"traversal: {r.status_code}"
        assert c.get("/files/nope.txt", headers=KEY).status_code == 404
        assert c.get("/files/sub", headers=KEY).status_code == 404, "directories are not files"


CHECKS = [
    check_health,
    check_search,
    check_search_validation,
    check_documents,
    check_auth,
    check_state_not_global,
    check_files_and_traversal,
]
