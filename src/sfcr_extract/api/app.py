"""HTTP API over the knowledge base, plus the built frontend (frontend/dist).

uv run sfcr-extract serve          # http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from sfcr_extract.kb import store
from sfcr_extract.kb.corpus import PROJECT_ROOT
from sfcr_extract.kb.index import HybridIndex
from sfcr_extract.rag.answer import ask, resume_pending
from sfcr_extract.rag.llm import get_provider

app = FastAPI(title="SFCR Knowledge Base", version="0.2.0")
conn = store.connect()
CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "pages"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


@lru_cache(maxsize=1)
def get_index() -> HybridIndex:
    return HybridIndex(conn)


def _rows(sql: str, params=()) -> list[dict]:
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


# ------------------------------------------------------------------ documents


@app.get("/api/documents")
def documents():
    return _rows(
        "SELECT d.id, d.insurer, d.entity, d.fiscal_year, d.n_pages, d.path, d.ingested_at, "
        "(SELECT COUNT(*) FROM pages p WHERE p.doc_id = d.id AND p.method LIKE 'ocr%') AS ocr_pages, "
        "(SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS chunks "
        "FROM documents d ORDER BY d.entity, d.fiscal_year"
    )


@app.get("/api/documents/{doc_id}/pages/{page}")
def page_info(doc_id: str, page: int):
    rows = _rows(
        "SELECT page, width, height, method, n_chars, seconds, text FROM pages WHERE doc_id = ? AND page = ?",
        (doc_id, page),
    )
    if not rows:
        raise HTTPException(404, "page not found")
    return rows[0]


@app.get("/api/documents/{doc_id}/pages/{page}/image")
def page_image(doc_id: str, page: int, dpi: int = Query(110, ge=50, le=200)):
    cached = CACHE_DIR / doc_id / f"{page}_{dpi}.png"
    if not cached.exists():
        import pymupdf

        doc = conn.execute("SELECT path FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not doc:
            raise HTTPException(404, "document not found")
        with pymupdf.open(PROJECT_ROOT / doc["path"]) as pdf:
            if not 1 <= page <= len(pdf):
                raise HTTPException(404, "page out of range")
            pix = pdf[page - 1].get_pixmap(dpi=dpi)
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(pix.tobytes("png"))
    return FileResponse(cached, media_type="image/png")


@app.get("/api/chunks/{chunk_id}")
def chunk(chunk_id: str):
    rows = _rows(
        "SELECT id, doc_id, section, section_title, kind, page_start, page_end, boxes, text FROM chunks WHERE id = ?",
        (chunk_id,),
    )
    if not rows:
        raise HTTPException(404, "chunk not found")
    rows[0]["boxes"] = json.loads(rows[0]["boxes"])
    return rows[0]


# ------------------------------------------------------------------ RAG


class AskRequest(BaseModel):
    question: str
    llm: str | None = None  # "ollama:mistral" | "anthropic" | "manual" | "extractive"
    k: int = 8


@app.post("/api/ask")
def api_ask(req: AskRequest):
    try:
        provider = get_provider(req.llm)
    except (ValueError, ImportError) as e:
        raise HTTPException(400, str(e))
    try:
        return ask(conn, get_index(), req.question, provider, k=req.k).to_dict()
    except httpx.HTTPError as e:
        raise HTTPException(502, f"LLM provider error: {e}")


@app.get("/api/ask/{request_id}")
def api_ask_status(request_id: str):
    try:
        return resume_pending(request_id).to_dict()
    except FileNotFoundError:
        raise HTTPException(404, "unknown request id")


@app.get("/api/llm/providers")
def providers():
    out = [
        {"id": "extractive", "label": "Extractif (sans LLM)", "available": True},
        {"id": "manual", "label": "Manuel (réponse humaine / agent)", "available": True},
    ]
    try:
        tags = httpx.get(f"{os.environ.get('OLLAMA_URL', 'http://localhost:11434')}/api/tags", timeout=2).json()
        for m in tags.get("models", []):
            if "embed" in m["name"] or m["name"].startswith("bge"):
                continue
            out.append(
                {
                    "id": f"ollama:{m['name'].removesuffix(':latest')}",
                    "label": f"Ollama – {m['name']}",
                    "available": True,
                }
            )
    except httpx.HTTPError:
        out.append({"id": "ollama:mistral", "label": "Ollama (non démarré)", "available": False})
    out.append(
        {
            "id": "anthropic:claude-opus-5-5",
            "label": "Claude Opus 5.5 (API)",
            "available": bool(os.environ.get("ANTHROPIC_API_KEY")),
        }
    )
    return out


# ------------------------------------------------------------------ graph & facts


@app.get("/api/facts")
def facts(metric: str | None = None, primary_only: bool = True):
    sql = (
        "SELECT f.id, f.doc_id, d.entity, d.fiscal_year, f.metric, f.value, f.unit, f.raw, f.page, f.box, "
        "f.chunk_id, f.method, f.is_primary FROM facts f JOIN documents d ON d.id = f.doc_id WHERE 1=1"
    )
    params: list = []
    if primary_only:
        sql += " AND f.is_primary = 1"
    if metric:
        sql += " AND f.metric = ?"
        params.append(metric)
    rows = _rows(sql + " ORDER BY d.entity, d.fiscal_year, f.metric", params)
    for r in rows:
        r["box"] = json.loads(r["box"])
    return rows


@app.get("/api/graph")
def graph(doc_id: str | None = None, include_sections: bool = True):
    nodes = _rows("SELECT id, type, label, props FROM nodes")
    if doc_id:
        keep = {f"report:{doc_id}"}
        keep |= {n["id"] for n in nodes if json.loads(n["props"] or "{}").get("doc_id") == doc_id}
        edges_all = _rows("SELECT src, rel, dst FROM edges")
        keep |= {e["src"] for e in edges_all if e["dst"] in keep and e["rel"] in ("PUBLISHED", "HAS_ENTITY")}
        keep |= {e["src"] for e in edges_all if e["dst"] in keep and e["rel"] == "HAS_ENTITY"}
        keep |= {e["dst"] for e in edges_all if e["src"] in keep and e["rel"] == "OF_METRIC"}
        nodes = [n for n in nodes if n["id"] in keep]
    if not include_sections:
        nodes = [n for n in nodes if n["type"] != "Section"]
    ids = {n["id"] for n in nodes}
    edges = [e for e in _rows("SELECT src, rel, dst FROM edges") if e["src"] in ids and e["dst"] in ids]
    for n in nodes:
        n["props"] = json.loads(n["props"] or "{}")
    return {"nodes": nodes, "edges": edges}


# ------------------------------------------------------------------ performance


@app.get("/api/metrics")
def metrics():
    per_doc = _rows(
        "SELECT r.stage, r.doc_id, r.seconds, r.metrics, r.started_at FROM runs r "
        "WHERE r.doc_id IS NOT NULL AND r.id IN (SELECT MAX(id) FROM runs WHERE doc_id IS NOT NULL GROUP BY stage, doc_id) "
        "ORDER BY r.doc_id, r.stage"
    )
    for r in per_doc:
        r["metrics"] = json.loads(r["metrics"] or "{}")
    history = _rows("SELECT stage, seconds, metrics, started_at FROM runs WHERE doc_id IS NULL ORDER BY id")
    for r in history:
        r["metrics"] = json.loads(r["metrics"] or "{}")
    evals = {}
    for name in ("ocr", "facts", "retrieval"):
        p = PROJECT_ROOT / "data" / "eval" / f"{name}.json"
        if p.exists():
            evals[name] = json.loads(p.read_text())
    return {"per_document": per_doc, "history": history, "evals": evals}


# ------------------------------------------------------------------ frontend

if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        file = FRONTEND_DIST / path
        return FileResponse(file if path and file.is_file() else FRONTEND_DIST / "index.html")
