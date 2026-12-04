"""SQLite knowledge base: documents, pages, chunks, tables, graph and run metrics.

One file (`data/kb.sqlite` by default) holds everything, so the whole system
runs with no database server. The knowledge graph lives in two generic
tables (`nodes`, `edges`); every node or edge that comes from a document
carries its provenance (document, page, bounding box), which is what lets
an answer cite exactly where a fact came from.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,            -- e.g. "axa-sa-2022"
    sha256 TEXT UNIQUE NOT NULL,
    path TEXT NOT NULL,
    insurer TEXT NOT NULL,          -- group / brand, e.g. "AXA"
    entity TEXT NOT NULL,           -- legal entity reporting, e.g. "AXA SA"
    fiscal_year INTEGER,            -- exercise the SFCR covers
    n_pages INTEGER,
    ingested_at TEXT
);

CREATE TABLE IF NOT EXISTS pages (
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL,          -- 1-based
    width REAL, height REAL,        -- PDF points
    method TEXT NOT NULL,           -- "native" | "ocr:<engine>"
    n_chars INTEGER,
    seconds REAL,                   -- time spent reading this page
    text TEXT,
    PRIMARY KEY (doc_id, page)
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,            -- "<doc_id>:c<n>"
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section TEXT,                   -- SFCR code, e.g. "E.2"
    section_title TEXT,
    kind TEXT NOT NULL,             -- "text" | "table"
    page_start INTEGER, page_end INTEGER,
    boxes TEXT,                     -- JSON [[page, x0, y0, x1, y1], ...]
    text TEXT NOT NULL,
    embedding BLOB                  -- float32 vector, NULL until indexed
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);

CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,            -- "<type>:<key>"
    type TEXT NOT NULL,             -- Insurer | Entity | Report | Section | Metric | Fact
    label TEXT NOT NULL,
    props TEXT                      -- JSON
);
CREATE INDEX IF NOT EXISTS nodes_type ON nodes(type);

CREATE TABLE IF NOT EXISTS edges (
    src TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    rel TEXT NOT NULL,
    dst TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    props TEXT,
    PRIMARY KEY (src, rel, dst)
);
CREATE INDEX IF NOT EXISTS edges_dst ON edges(dst);

-- Extracted quantitative facts, denormalised for direct querying.
-- Each one is also a Fact node in the graph.
CREATE TABLE IF NOT EXISTS facts (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    metric TEXT NOT NULL,           -- canonical metric key, e.g. "scr"
    value REAL NOT NULL,            -- normalised: euros, or ratio as a fraction
    unit TEXT NOT NULL,             -- "EUR" | "ratio"
    raw TEXT,                       -- the text the value was read from
    page INTEGER, box TEXT,         -- JSON [x0, y0, x1, y1]
    chunk_id TEXT,
    method TEXT,                    -- "rule" | "llm:<model>"
    confidence REAL,
    is_primary INTEGER DEFAULT 0    -- the value elected for this doc+metric
);
CREATE INDEX IF NOT EXISTS facts_doc_metric ON facts(doc_id, metric);

-- OCR is the slow step (seconds per page): results are cached per file content + page + engine.
CREATE TABLE IF NOT EXISTS ocr_cache (
    sha256 TEXT NOT NULL,
    page INTEGER NOT NULL,
    engine TEXT NOT NULL,
    blocks TEXT NOT NULL,           -- JSON [[x0, y0, x1, y1, text, kind], ...]
    seconds REAL,
    PRIMARY KEY (sha256, page, engine)
);

-- One row per pipeline step per document: what the performance dashboard reads.
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT DEFAULT (datetime('now')),
    stage TEXT NOT NULL,            -- "parse" | "chunk" | "facts" | "embed" | "eval:*"
    doc_id TEXT,
    seconds REAL,
    metrics TEXT                    -- JSON
);
"""


DEFAULT_DB = Path(__file__).resolve().parents[3] / "data" / "kb.sqlite"


def connect(db_path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection):
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def upsert_node(conn: sqlite3.Connection, node_id: str, type_: str, label: str, **props) -> str:
    conn.execute(
        "INSERT INTO nodes(id, type, label, props) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(id) DO UPDATE SET label = excluded.label, props = excluded.props",
        (node_id, type_, label, json.dumps(props, ensure_ascii=False)),
    )
    return node_id


def add_edge(conn: sqlite3.Connection, src: str, rel: str, dst: str, **props) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO edges(src, rel, dst, props) VALUES (?, ?, ?, ?)",
        (src, rel, dst, json.dumps(props, ensure_ascii=False) if props else None),
    )


def log_run(conn: sqlite3.Connection, stage: str, doc_id: str | None, seconds: float, **metrics) -> None:
    conn.execute(
        "INSERT INTO runs(stage, doc_id, seconds, metrics) VALUES (?, ?, ?, ?)",
        (stage, doc_id, seconds, json.dumps(metrics, ensure_ascii=False)),
    )
