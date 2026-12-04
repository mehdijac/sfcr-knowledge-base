"""Ingest the corpus into the knowledge base: parse -> chunk -> facts -> graph.

Graph schema (all nodes carry provenance in their props where relevant):

    (Insurer)-[HAS_ENTITY]->(Entity)-[PUBLISHED]->(Report)
    (Report)-[HAS_SECTION]->(Section)
    (Report)-[HAS_FACT]->(Fact)-[OF_METRIC]->(Metric)
    (Fact)-[IN_SECTION]->(Section)

Every stage's duration and quality counters go to the `runs` table, which
the performance dashboard reads. Ingestion is idempotent per document: a
document whose sha256 is already ingested is skipped unless `force`.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from datetime import UTC, datetime

from sfcr_extract.kb import store
from sfcr_extract.kb.chunk import SECTION_TITLES, chunk_pages
from sfcr_extract.kb.corpus import PROJECT_ROOT, CorpusDoc
from sfcr_extract.kb.facts import LABELS, extract_from_chunks
from sfcr_extract.kb.parse import Block, parse_pdf

logger = logging.getLogger(__name__)


def ingest_document(conn, doc: CorpusDoc, ocr_engine: str = "tesseract", force: bool = False) -> bool:
    row = conn.execute("SELECT sha256, ingested_at FROM documents WHERE id = ?", (doc.id,)).fetchone()
    if row and row["sha256"] == doc.sha256 and row["ingested_at"] and not force:
        logger.info("[%s] already ingested, skipping", doc.id)
        return False

    # --- parse -----------------------------------------------------------
    t0 = time.perf_counter()
    pages = parse_pdf(PROJECT_ROOT / doc.path, ocr_engine=ocr_engine, ocr_cache=OcrCache(conn, doc.sha256, ocr_engine))
    t_parse = time.perf_counter() - t0
    methods = Counter(p.method for p in pages)
    ocr_pages = [p for p in pages if p.method.startswith("ocr")]

    # --- chunk -----------------------------------------------------------
    t0 = time.perf_counter()
    chunks = chunk_pages(pages)
    t_chunk = time.perf_counter() - t0

    # --- facts -----------------------------------------------------------
    t0 = time.perf_counter()
    facts = extract_from_chunks(chunks, {p.page: p.text for p in pages}, fiscal_year=doc.fiscal_year)
    t_facts = time.perf_counter() - t0

    # Keep embeddings of chunks whose text is unchanged, so re-ingesting after a
    # rule change doesn't re-embed the whole document.
    old_vectors = {
        r["text"]: r["embedding"]
        for r in conn.execute(
            "SELECT text, embedding FROM chunks WHERE doc_id = ? AND embedding IS NOT NULL", (doc.id,)
        )
    }

    with store.transaction(conn):
        conn.execute("DELETE FROM documents WHERE id = ?", (doc.id,))  # cascades
        conn.execute(
            "INSERT INTO documents(id, sha256, path, insurer, entity, fiscal_year, n_pages, ingested_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                doc.id,
                doc.sha256,
                doc.path,
                doc.insurer,
                doc.entity,
                doc.fiscal_year,
                len(pages),
                datetime.now(UTC).isoformat(timespec="seconds"),
            ),
        )
        conn.executemany(
            "INSERT INTO pages(doc_id, page, width, height, method, n_chars, seconds, text) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(doc.id, p.page, p.width, p.height, p.method, len(p.text), p.seconds, p.text) for p in pages],
        )
        chunk_ids = []
        for i, c in enumerate(chunks):
            cid = f"{doc.id}:c{i}"
            chunk_ids.append(cid)
            p0, p1 = c.pages
            conn.execute(
                "INSERT INTO chunks(id, doc_id, section, section_title, kind, page_start, page_end, boxes, text, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cid,
                    doc.id,
                    c.section,
                    c.section_title,
                    c.kind,
                    p0,
                    p1,
                    json.dumps(c.boxes),
                    c.text,
                    old_vectors.get(c.text),
                ),
            )
        for i, f in enumerate(facts):
            conn.execute(
                "INSERT INTO facts(id, doc_id, metric, value, unit, raw, page, box, chunk_id, method, confidence, is_primary) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'rule', ?, ?)",
                (
                    f"{doc.id}:f{i}",
                    doc.id,
                    f.metric,
                    f.value,
                    f.unit,
                    f.raw,
                    f.page,
                    json.dumps(f.box),
                    chunk_ids[f.chunk_index],
                    0.9 if f.in_table else 0.7,
                    int(f.primary),
                ),
            )
        _write_graph(conn, doc, chunks, chunk_ids, facts)

        store.log_run(
            conn,
            "parse",
            doc.id,
            t_parse,
            pages=len(pages),
            native_pages=methods.get("native", 0) + methods.get("native-blocks", 0),
            block_fallback_pages=methods.get("native-blocks", 0),
            ocr_pages=len(ocr_pages),
            sec_per_native_page=_mean([p.seconds for p in pages if p.method.startswith("native")]),
            sec_per_ocr_page=_mean([p.seconds for p in ocr_pages]),
            chars=sum(len(p.text) for p in pages),
        )
        sections = {c.section for c in chunks if c.section}
        store.log_run(
            conn,
            "chunk",
            doc.id,
            t_chunk,
            chunks=len(chunks),
            table_chunks=sum(c.kind == "table" for c in chunks),
            sections_found=len(sections),
            main_sections_found=len({s[0] for s in sections}),
            unsectioned_share=round(sum(c.section is None for c in chunks) / max(1, len(chunks)), 3),
        )
        store.log_run(
            conn,
            "facts",
            doc.id,
            t_facts,
            candidates=len(facts),
            metrics_found=len({f.metric for f in facts if f.primary}),
        )

    logger.info(
        "[%s] %d pages (%s), %d chunks, %d fact candidates in %.1fs",
        doc.id,
        len(pages),
        dict(methods),
        len(chunks),
        len(facts),
        t_parse + t_chunk + t_facts,
    )
    return True


def _write_graph(conn, doc: CorpusDoc, chunks, chunk_ids, facts) -> None:
    insurer = store.upsert_node(conn, f"insurer:{doc.insurer}", "Insurer", doc.insurer)
    entity = store.upsert_node(conn, f"entity:{doc.entity}", "Entity", doc.entity, insurer=doc.insurer)
    report = store.upsert_node(
        conn,
        f"report:{doc.id}",
        "Report",
        f"SFCR {doc.entity} {doc.fiscal_year}",
        doc_id=doc.id,
        fiscal_year=doc.fiscal_year,
        path=doc.path,
    )
    store.add_edge(conn, insurer, "HAS_ENTITY", entity)
    store.add_edge(conn, entity, "PUBLISHED", report, fiscal_year=doc.fiscal_year)

    section_pages: dict[str, list[int]] = {}
    for c in chunks:
        if c.section:
            section_pages.setdefault(c.section, []).extend(c.pages)
    for code, pages in section_pages.items():
        title = next((c.section_title for c in chunks if c.section == code), None) or SECTION_TITLES.get(code[0])
        sid = store.upsert_node(
            conn,
            f"section:{doc.id}:{code}",
            "Section",
            f"{code} {title}",
            doc_id=doc.id,
            code=code,
            page_start=min(pages),
            page_end=max(pages),
        )
        store.add_edge(conn, report, "HAS_SECTION", sid)

    for metric, label in LABELS.items():
        store.upsert_node(conn, f"metric:{metric}", "Metric", label)
    for i, f in enumerate(facts):
        if not f.primary:
            continue
        fid = store.upsert_node(
            conn,
            f"fact:{doc.id}:{f.metric}",
            "Fact",
            f"{LABELS[f.metric]} = {format_value(f.value, f.unit)}",
            doc_id=doc.id,
            metric=f.metric,
            value=f.value,
            unit=f.unit,
            page=f.page,
            box=f.box,
            raw=f.raw,
            chunk_id=chunk_ids[f.chunk_index],
        )
        store.add_edge(conn, report, "HAS_FACT", fid)
        store.add_edge(conn, fid, "OF_METRIC", f"metric:{f.metric}")
        section = chunks[f.chunk_index].section
        if section:
            store.add_edge(conn, fid, "IN_SECTION", f"section:{doc.id}:{section}")


class OcrCache:
    """Per-page OCR results stored in SQLite, keyed by file hash + engine."""

    def __init__(self, conn, sha256: str, engine: str):
        self.conn, self.sha256, self.engine = conn, sha256, engine

    def get(self, page: int):
        row = self.conn.execute(
            "SELECT blocks, seconds FROM ocr_cache WHERE sha256 = ? AND page = ? AND engine = ?",
            (self.sha256, page, self.engine),
        ).fetchone()
        if not row:
            return None
        blocks = [Block(page, tuple(b[:4]), b[4], b[5]) for b in json.loads(row["blocks"])]
        return blocks, row["seconds"]

    def put(self, page: int, blocks: list[Block], seconds: float) -> None:
        payload = json.dumps([[*b.bbox, b.text, b.kind] for b in blocks], ensure_ascii=False)
        self.conn.execute(
            "INSERT OR REPLACE INTO ocr_cache(sha256, page, engine, blocks, seconds) VALUES (?, ?, ?, ?, ?)",
            (self.sha256, page, self.engine, payload, seconds),
        )
        self.conn.commit()


def format_value(value: float, unit: str) -> str:
    """French formatting, no rounding beyond the source precision: '2 799,4 M€', '150,5 %'."""

    def fr(x: float, decimals: int) -> str:
        return f"{x:,.{decimals}f}".replace(",", " ").replace(".", ",")

    if unit == "ratio":
        pct = value * 100
        return f"{fr(pct, 0 if abs(pct - round(pct)) < 0.05 else 1)} %"
    millions = value / 1e6
    return f"{fr(millions, 0 if abs(millions - round(millions)) < 0.05 else 1)} M€"


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 3) if xs else None
