"""Question -> retrieval (graph facts + hybrid search) -> prompt -> answer -> citation check.

The answer must cite its sources as [S1], [S2]...; each source maps back to
a document, page(s) and bounding boxes, so the UI can open the PDF on the
exact spot. After generation we verify the answer:

- every cited id exists among the sources given to the model;
- every number written in the answer appears in at least one cited source
  (a cheap but effective faithfulness check for figure-heavy SFCR answers);
- sentences without any citation are reported.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field

from sfcr_extract.kb.build import format_value
from sfcr_extract.kb.facts import LABELS, METRICS
from sfcr_extract.kb.index import HybridIndex, normalize
from sfcr_extract.rag.llm import ExtractiveProvider, LLMProvider, ManualProvider, PendingAnswer

SYSTEM_PROMPT = """Tu es un analyste expert de la réglementation Solvabilité II et des rapports SFCR \
(Rapport sur la Solvabilité et la Situation Financière) des assureurs.

Règles :
- Réponds en français, uniquement à partir des SOURCES fournies. N'utilise aucune connaissance extérieure.
- Chaque phrase qui contient une information factuelle se termine par sa ou ses citations, au format [S1] ou [S1][S3].
- Recopie les chiffres exactement comme dans la source, avec leur unité (M€, k€, %), et précise l'exercice.
- Si les sources ne permettent pas de répondre, dis-le clairement et n'invente rien.
- Sois concis : quelques phrases, ou une liste courte si la question compare plusieurs assureurs."""


@dataclass
class Source:
    sid: str  # "S1"
    kind: str  # "fact" | "chunk"
    doc_id: str
    entity: str
    fiscal_year: int | None
    section: str | None
    page_start: int
    page_end: int
    boxes: list  # [[page, x0, y0, x1, y1], ...]
    text: str
    chunk_id: str | None = None
    score: float | None = None


@dataclass
class Citation:
    sid: str
    valid: bool
    doc_id: str | None = None
    page: int | None = None


@dataclass
class AnswerResult:
    question: str
    answer: str
    provider: str
    sources: list[Source]
    citations: list[Citation]
    checks: dict
    filters: dict
    timings: dict = field(default_factory=dict)
    status: str = "done"  # "done" | "pending"
    request_id: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- query understanding


def _aliases(doc) -> set[str]:
    """Names a question may use for a report: entity, insurer, and the id without its year ("mma vie")."""
    stem = re.sub(r"-\d{4}(-b)?$", "", doc["id"]).replace("-", " ")
    return {normalize(n) for n in (doc["entity"], doc["insurer"], stem) if n}


def detect_filters(conn, question: str) -> dict:
    """Which documents and metrics the question is about, from names/years/keywords it contains."""
    q = normalize(question)
    docs = conn.execute("SELECT id, insurer, entity, fiscal_year FROM documents").fetchall()

    # Named reports. When one name is part of another ("cnp" in "cnp retraite"), keep the longer one.
    hits = {d["id"]: [a for a in _aliases(d) if re.search(rf"\b{re.escape(a)}\b", q)] for d in docs}
    all_hits = [a for found in hits.values() for a in found]
    named = [d for d in docs if any(not any(a != b and a in b for b in all_hits) for a in hits[d["id"]])]
    years = {int(y) for y in re.findall(r"\b(20[12]\d)\b", q)}
    selected = [d for d in (named or docs) if not years or d["fiscal_year"] in years]
    if named and not selected:
        selected = named  # "par rapport à 2022": a comparison year the named report covers itself
    # A year with no named insurer still narrows the corpus; nothing at all -> search everything.
    doc_ids = [d["id"] for d in selected] if (named or years) else None

    # Metrics, dropping one whose every mention sits inside a longer one ("MCR" in "couverture du MCR").
    spans = {m: [x.span() for x in re.finditer(rx, question, re.IGNORECASE)] for m, (rx, _) in METRICS.items()}
    spans = {m: sp for m, sp in spans.items() if sp}

    def inside(span, other_metric):
        return any(s <= span[0] and span[1] <= e and (s, e) != span for s, e in spans[other_metric])

    metrics = [m for m, sp in spans.items() if not all(any(inside(x, o) for o in spans if o != m) for x in sp)]
    if re.search(r"\bsolvabilit|\bratio\b|couverture", q) and not metrics:
        metrics = ["solvency_ratio"]
    return {"doc_ids": doc_ids, "years": sorted(years), "metrics": metrics}


# ---------------------------------------------------------------- retrieval


def retrieve(conn, index: HybridIndex, question: str, k: int = 8) -> tuple[list[Source], dict]:
    filters = detect_filters(conn, question)
    sources: list[Source] = []

    if filters["metrics"]:
        where = "f.is_primary = 1 AND f.metric IN ({})".format(",".join("?" * len(filters["metrics"])))
        params = list(filters["metrics"])
        if filters["doc_ids"]:
            where += " AND f.doc_id IN ({})".format(",".join("?" * len(filters["doc_ids"])))
            params += filters["doc_ids"]
        rows = conn.execute(
            f"SELECT f.*, d.entity, d.fiscal_year, c.section FROM facts f JOIN documents d ON d.id = f.doc_id "
            f"LEFT JOIN chunks c ON c.id = f.chunk_id WHERE {where} ORDER BY d.entity, d.fiscal_year, "
            f"instr(?, f.metric) LIMIT 30",
            [*params, ",".join(filters["metrics"])],  # facts in the order the question asks for them
        ).fetchall()
        for r in rows:
            text = (
                f"{LABELS[r['metric']]} de {r['entity']} (exercice {r['fiscal_year']}) : "
                f"{format_value(r['value'], r['unit'])}. Extrait : « {r['raw']} »"
            )
            sources.append(
                Source(
                    "",
                    "fact",
                    r["doc_id"],
                    r["entity"],
                    r["fiscal_year"],
                    r["section"],
                    r["page"],
                    r["page"],
                    [[r["page"], *json.loads(r["box"])]],
                    text,
                    r["chunk_id"],
                )
            )

    for hit in index.search(question, k=k, doc_ids=filters["doc_ids"]):
        r = conn.execute(
            "SELECT c.*, d.entity, d.fiscal_year FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE c.id = ?",
            (hit.chunk_id,),
        ).fetchone()
        sources.append(
            Source(
                "",
                "chunk",
                r["doc_id"],
                r["entity"],
                r["fiscal_year"],
                r["section"],
                r["page_start"],
                r["page_end"],
                json.loads(r["boxes"]),
                r["text"],
                r["id"],
                round(hit.score, 4),
            )
        )

    for i, s in enumerate(sources, start=1):
        s.sid = f"S{i}"
    return sources, filters


def format_sources(sources: list[Source]) -> str:
    parts = []
    for s in sources:
        pages = f"p.{s.page_start}" if s.page_start == s.page_end else f"p.{s.page_start}-{s.page_end}"
        head = f"[{s.sid}] {s.entity} – SFCR {s.fiscal_year} – {pages}"
        if s.section:
            head += f" – section {s.section}"
        if s.kind == "fact":
            head += " – chiffre clé extrait"
        parts.append(f"{head}\n{s.text}")
    return "\n\n".join(parts)


def build_prompt(question: str, sources: list[Source]) -> str:
    return f"SOURCES\n=======\n\n{format_sources(sources)}\n\nQUESTION\n========\n{question}"


# ---------------------------------------------------------------- verification

# Numbers that are part of the Solvency II rules themselves, not facts from a report.
REGULATORY_CONSTANTS = {"100"}
_NUM_IN_ANSWER = re.compile(r"\d{1,3}(?:[   ]\d{3})+(?:,\d+)?|\d+(?:,\d+)?")


def _digits(s: str) -> str:
    return re.sub(r"[^\d,]", "", s)


def check_answer(answer: str, sources: list[Source]) -> tuple[list[Citation], dict]:
    by_id = {s.sid: s for s in sources}
    cited_ids = list(dict.fromkeys(re.findall(r"\[(S\d+)\]", answer)))
    citations = [
        Citation(
            sid,
            sid in by_id,
            by_id[sid].doc_id if sid in by_id else None,
            by_id[sid].page_start if sid in by_id else None,
        )
        for sid in cited_ids
    ]

    cited_text = " ".join(by_id[c.sid].text for c in citations if c.valid)
    cited_digits = {_digits(m) for m in _NUM_IN_ANSWER.findall(cited_text)}
    # Also accept a ratio given as "254 %" when the source holds "254%" etc.: compare digit strings.
    unsupported = []
    for m in _NUM_IN_ANSWER.findall(re.sub(r"\[S\d+\]", "", answer)):
        d = _digits(m)
        if len(d.replace(",", "")) < 2 or re.fullmatch(r"(19|20)\d\d", d) or d in REGULATORY_CONSTANTS:
            continue  # single digits, years and regulatory thresholds (100 % coverage) are not checked
        if d not in cited_digits:
            unsupported.append(m)

    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", answer) if re.search(r"\d|[A-Za-z]{4}", s)]
    uncited = [s for s in sentences if not re.search(r"\[S\d+\]", s) and re.search(r"\d", s)]

    checks = {
        "n_citations": len(citations),
        "invalid_citations": [c.sid for c in citations if not c.valid],
        "unsupported_numbers": unsupported,
        "uncited_sentences_with_numbers": uncited,
        "grounded": bool(citations) and all(c.valid for c in citations) and not unsupported,
    }
    return citations, checks


# ---------------------------------------------------------------- orchestration


def extractive_answer(sources: list[Source], filters: dict) -> str:
    facts = [s for s in sources if s.kind == "fact"]
    if facts:
        return "\n".join(f"- {s.text.split('. Extrait')[0]} [{s.sid}]" for s in facts)
    chunks = [s for s in sources if s.kind == "chunk"][:3]
    if not chunks:
        return "Les sources disponibles ne permettent pas de répondre."
    return "\n".join(
        f"- {s.entity} {s.fiscal_year}, p.{s.page_start} : {s.text[:300].strip()}… [{s.sid}]" for s in chunks
    )


def ask(conn, index: HybridIndex, question: str, provider: LLMProvider, k: int = 8) -> AnswerResult:
    t0 = time.perf_counter()
    sources, filters = retrieve(conn, index, question, k=k)
    t_retrieve = time.perf_counter() - t0

    prompt = build_prompt(question, sources)
    t0 = time.perf_counter()
    request_id = None
    try:
        if isinstance(provider, ExtractiveProvider):
            answer = extractive_answer(sources, filters)
        else:
            answer = provider.complete(SYSTEM_PROMPT, prompt)
        status = "done"
    except PendingAnswer as p:
        answer, status, request_id = "", "pending", p.request_id
        _save_pending(p.request_id, question, sources, filters)
    t_generate = time.perf_counter() - t0

    citations, checks = check_answer(answer, sources) if status == "done" else ([], {})
    return AnswerResult(
        question,
        answer,
        provider.name,
        sources,
        citations,
        checks,
        filters,
        {"retrieve_s": round(t_retrieve, 3), "generate_s": round(t_generate, 3)},
        status,
        request_id,
    )


def _save_pending(rid: str, question: str, sources: list[Source], filters: dict) -> None:
    from sfcr_extract.rag.llm import QUEUE_DIR

    (QUEUE_DIR / f"{rid}.context.json").write_text(
        json.dumps(
            {"question": question, "filters": filters, "sources": [asdict(s) for s in sources]}, ensure_ascii=False
        )
    )


def resume_pending(rid: str, provider: ManualProvider | None = None) -> AnswerResult | None:
    """Finish a manual-provider request once its answer file exists."""
    from sfcr_extract.rag.llm import QUEUE_DIR

    provider = provider or ManualProvider()
    answer = provider.read_answer(rid)
    ctx = json.loads((QUEUE_DIR / f"{rid}.context.json").read_text())
    sources = [Source(**s) for s in ctx["sources"]]
    if answer is None:
        return AnswerResult(ctx["question"], "", "manual", sources, [], {}, ctx["filters"], {}, "pending", rid)
    citations, checks = check_answer(answer, sources)
    return AnswerResult(ctx["question"], answer, "manual", sources, citations, checks, ctx["filters"], {}, "done", rid)
