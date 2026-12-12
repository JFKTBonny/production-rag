"""Runnable tour of FastAPI, exercised with TestClient (no server needed).

    python prerequisites/11_web_apis_with_fastapi/examples.py

To explore the interactive docs instead, run:
    uvicorn examples:app --app-dir prerequisites/11_web_apis_with_fastapi --reload
and open http://localhost:8000/docs
"""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

API_KEY = "demo-key"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    print("  [lifespan] loading the 'model' once at start-up")
    app.state.docs = {"refunds.md": "Annual plans are refundable within 14 days."}
    yield
    print("  [lifespan] shutting down")


app = FastAPI(title="examples", lifespan=lifespan)


class EchoRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50)
    times: int = Field(1, ge=1, le=3)


def require_key(x_api_key: str | None = Header(None)) -> None:
    if not x_api_key or not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


def docs(request: Request) -> dict[str, str]:
    return request.app.state.docs


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/echo", dependencies=[Depends(require_key)])
def echo(req: EchoRequest) -> dict[str, str]:
    return {"echo": " ".join([req.text] * req.times)}


@app.get("/documents/{name}")
def get_document(name: str, d: dict[str, str] = Depends(docs)) -> dict[str, str]:
    if name not in d:
        raise HTTPException(status_code=404, detail="document not found")
    return {"name": name, "text": d[name]}


@app.get("/items")
def list_items(limit: int = 2) -> list[int]:  # `limit` is a QUERY parameter: /items?limit=3
    return list(range(limit))


def show(label: str, response) -> None:
    print(f"{label:<38} -> {response.status_code} {response.json()}")


if __name__ == "__main__":
    with TestClient(app) as client:  # `with` runs the lifespan
        show("GET /healthz", client.get("/healthz"))
        show("POST /echo (no key)", client.post("/echo", json={"text": "hi"}))
        show(
            "POST /echo (key)",
            client.post("/echo", json={"text": "hi", "times": "2"}, headers={"X-API-Key": API_KEY}),
        )
        bad = client.post("/echo", json={"text": "", "times": 9}, headers={"X-API-Key": API_KEY})
        print(f"{'POST /echo (invalid body)':<38} -> {bad.status_code}")
        for err in bad.json()["detail"]:
            print(f"      {err['loc']}: {err['msg']}")
        show("GET /documents/refunds.md", client.get("/documents/refunds.md"))
        show("GET /documents/missing.md", client.get("/documents/missing.md"))
        show("GET /items?limit=4", client.get("/items", params={"limit": 4}))
        schema = client.get("/openapi.json").json()
        print("OpenAPI paths:", list(schema["paths"]))
