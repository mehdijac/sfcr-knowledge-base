"""Command-line entry point.

    sfcr-extract run report.pdf --insurer AXA
    sfcr-extract run-year 2023
    sfcr-extract layout report.pdf --insurer AXA
    sfcr-extract crop-tables --insurer AXA
    sfcr-extract tables --insurer AXA

-v/--output-root go after the subcommand, e.g.:
    sfcr-extract run report.pdf --insurer AXA --output-root /data/out -v
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from sfcr_extract.config import DEFAULT_ASSUREURS_DIR, DEFAULT_OUTPUT_DIR, insurer_output_dir
from sfcr_extract.layout import analyze_pdf_simple
from sfcr_extract.pipeline import run_insurer, run_year
from sfcr_extract.table_crop import crop_tables_for_insurer
from sfcr_extract.table_extract import process_images_batch


def build_parser() -> argparse.ArgumentParser:
    # -v/--output-root live only on the subparsers (not the top-level
    # parser): a parent parser attached to both re-applies its own default
    # after the subcommand runs, silently clobbering a value set before it.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    common.add_argument(
        "--output-root", type=Path, default=DEFAULT_OUTPUT_DIR, help="where per-insurer results are written"
    )

    parser = argparse.ArgumentParser(prog="sfcr-extract")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="full pipeline for one PDF", parents=[common])
    p_run.add_argument("pdf_path", type=Path)
    p_run.add_argument("--insurer", required=True)

    p_run_year = sub.add_parser(
        "run-year", help="full pipeline for every PDF under Assureurs/{year}/", parents=[common]
    )
    p_run_year.add_argument("year")
    p_run_year.add_argument("--assureurs-dir", type=Path, default=DEFAULT_ASSUREURS_DIR)

    p_layout = sub.add_parser("layout", help="stage 1: layout detection + block OCR", parents=[common])
    p_layout.add_argument("pdf_path", type=Path)
    p_layout.add_argument("--insurer", required=True)

    p_crop = sub.add_parser("crop-tables", help="stage 2: crop table regions from page images", parents=[common])
    p_crop.add_argument("--insurer", required=True)

    p_tables = sub.add_parser("tables", help="stage 3: table structure + cell OCR -> xlsx", parents=[common])
    p_tables.add_argument("--insurer", required=True)

    # --- knowledge base + RAG ------------------------------------------------
    p_disc = sub.add_parser("discover", help="scan Assureurs/ and update corpus.yaml", parents=[common])
    p_disc.add_argument("--assureurs-dir", type=Path, default=DEFAULT_ASSUREURS_DIR)

    p_fetch = sub.add_parser("fetch", help="download the public reports in sources.yaml", parents=[common])
    p_fetch.add_argument("--sources", type=Path, default=None)

    p_ing = sub.add_parser("ingest", help="parse + chunk + extract facts + graph + embeddings", parents=[common])
    p_ing.add_argument("--doc", action="append", help="only these document ids (repeatable)")
    p_ing.add_argument("--ocr-engine", default="tesseract", choices=["tesseract", "surya"])
    p_ing.add_argument("--force", action="store_true", help="re-ingest even if unchanged")
    p_ing.add_argument("--no-embed", action="store_true", help="skip embeddings (BM25 only)")

    p_ask = sub.add_parser("ask", help="ask a question over the knowledge base", parents=[common])
    p_ask.add_argument("question")
    p_ask.add_argument("--llm", default=None, help="ollama[:model] | anthropic[:model] | manual | extractive")
    p_ask.add_argument("-k", type=int, default=8, help="passages to retrieve")
    p_ask.add_argument("--wait", type=float, default=0, help="manual provider: seconds to wait for the answer")
    p_ask.add_argument("--json", action="store_true")

    p_res = sub.add_parser("resume", help="finish a pending manual-provider request", parents=[common])
    p_res.add_argument("request_id")
    p_res.add_argument("--json", action="store_true")

    p_eval = sub.add_parser("eval", help="run evaluations (ocr | facts | retrieval | all)", parents=[common])
    p_eval.add_argument("which", choices=["ocr", "facts", "retrieval", "all"])
    p_eval.add_argument("--pages-per-doc", type=int, default=3, help="ocr eval: sampled pages per document")

    p_srv = sub.add_parser("serve", help="run the API server (and the built frontend)", parents=[common])
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    return parser


def _print_answer(result, as_json: bool) -> None:
    import json

    if as_json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return
    if result.status == "pending":
        print(f"En attente de réponse manuelle : data/llm_queue/{result.request_id}.prompt.md")
        print(
            f"Écrire la réponse dans data/llm_queue/{result.request_id}.answer.md puis : "
            f"sfcr-extract resume {result.request_id}"
        )
        return
    print(result.answer, "\n")
    print("Sources citées :")
    by_id = {s.sid: s for s in result.sources}
    for c in result.citations:
        s = by_id.get(c.sid)
        print(f"  [{c.sid}] " + (f"{s.entity} {s.fiscal_year} p.{s.page_start} ({s.kind})" if s else "INVALIDE"))
    print("Vérifications :", {k: v for k, v in result.checks.items() if k != "uncited_sentences_with_numbers"})


def _kb_command(args) -> None:
    from sfcr_extract.kb import store

    conn = store.connect()
    if args.command == "discover":
        from sfcr_extract.kb.corpus import discover

        for d in discover(args.assureurs_dir):
            dup = f"  (doublons : {', '.join(d.duplicates)})" if d.duplicates else ""
            print(f"{d.id:22s} {d.entity:20s} exercice {d.fiscal_year}  {d.path}{dup}")
    elif args.command == "fetch":
        from sfcr_extract.kb.fetch import DEFAULT_SOURCES, fetch

        for name, status in fetch(args.sources or DEFAULT_SOURCES):
            print(f"{name:20s} {status}")
    elif args.command == "ingest":
        from sfcr_extract.kb.build import ingest_document
        from sfcr_extract.kb.corpus import PROJECT_ROOT, discover, load_manifest
        from sfcr_extract.kb.index import embed_missing

        docs = load_manifest() or discover()
        for d in docs:
            if args.doc and d.id not in args.doc:
                continue
            if not (PROJECT_ROOT / d.path).exists():
                # PDFs are not versioned: a fresh clone only has those fetched from sources.yaml.
                print(f"{d.id:22s} ignoré : {d.path} absent (ajoutez le PDF ou lancez `sfcr-extract fetch`)")
                continue
            try:
                ingest_document(conn, d, ocr_engine=args.ocr_engine, force=args.force)
            except Exception:
                logging.getLogger("sfcr_extract").exception("[%s] ingestion failed, continuing", d.id)
        if not args.no_embed:
            print(f"{embed_missing(conn)} passages vectorisés")
    elif args.command in ("ask", "resume"):
        from sfcr_extract.rag.answer import ask, resume_pending

        if args.command == "resume":
            result = resume_pending(args.request_id)
        else:
            from sfcr_extract.kb.index import HybridIndex
            from sfcr_extract.rag.llm import get_provider

            spec = args.llm
            kwargs = {"timeout": args.wait} if (spec or "").startswith("manual") else {}
            result = ask(conn, HybridIndex(conn), args.question, get_provider(spec, **kwargs), k=args.k)
        _print_answer(result, args.json)
    elif args.command == "eval":
        from sfcr_extract.evals import run_evals

        run_evals(conn, args.which, pages_per_doc=args.pages_per_doc)
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("sfcr_extract.api.app:app", host=args.host, port=args.port)


KB_COMMANDS = {"discover", "fetch", "ingest", "ask", "resume", "eval", "serve"}


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    if args.command in KB_COMMANDS:
        _kb_command(args)
    elif args.command == "run":
        run_insurer(args.pdf_path, args.insurer, args.output_root)
    elif args.command == "run-year":
        run_year(args.year, args.assureurs_dir, args.output_root)
    elif args.command == "layout":
        analyze_pdf_simple(args.pdf_path, args.insurer, insurer_output_dir(args.insurer, args.output_root))
    elif args.command == "crop-tables":
        crop_tables_for_insurer(insurer_output_dir(args.insurer, args.output_root))
    elif args.command == "tables":
        out_dir = insurer_output_dir(args.insurer, args.output_root)
        process_images_batch(out_dir / "tables_images", out_dir / "tables_csv")


if __name__ == "__main__":
    main()
