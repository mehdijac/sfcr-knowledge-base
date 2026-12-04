"""Download public SFCR reports listed in sources.yaml, then register them in corpus.yaml.

Files that already exist are skipped. Each download must be a real PDF
(magic bytes) or it is discarded. After downloading, `discover` adds the new
files to the manifest and the entity / insurer / source URL from
sources.yaml are written onto their entries.
"""

from __future__ import annotations

import logging
from pathlib import Path

import httpx
import yaml

from sfcr_extract.kb.corpus import DEFAULT_ASSUREURS_DIR, DEFAULT_MANIFEST, PROJECT_ROOT, discover, save_manifest

logger = logging.getLogger(__name__)

DEFAULT_SOURCES = PROJECT_ROOT / "sources.yaml"
# Some insurer sites refuse clients without a browser-like user agent.
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; sfcr-extract/0.1)"}


def fetch(
    sources_path: Path = DEFAULT_SOURCES,
    assureurs_dir: Path = DEFAULT_ASSUREURS_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> list[tuple[str, str]]:
    """Return (file, status) per source: downloaded, present or an error message."""
    sources = (yaml.safe_load(Path(sources_path).read_text()) or {}).get("reports", [])
    report: list[tuple[str, str]] = []
    with httpx.Client(timeout=120, follow_redirects=True, headers=HEADERS) as client:
        for src in sources:
            dest = Path(assureurs_dir) / str(src["folder"]) / src["file"]
            if dest.exists():
                report.append((src["file"], "present"))
                continue
            try:
                r = client.get(src["url"])
                r.raise_for_status()
            except httpx.HTTPError as e:
                report.append((src["file"], f"error: {e}"))
                continue
            if not r.content.startswith(b"%PDF"):
                report.append((src["file"], f"error: not a PDF ({r.headers.get('content-type')})"))
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.content)
            report.append((src["file"], f"downloaded ({len(r.content) / 1e6:.1f} MB)"))

    docs = discover(assureurs_dir, manifest_path)
    by_path = {str((Path(assureurs_dir) / str(s["folder"]) / s["file"]).relative_to(PROJECT_ROOT)): s for s in sources}
    for d in docs:
        src = by_path.get(d.path)
        if src and d.source_url is None:  # first registration: take the curated names
            d.insurer, d.entity, d.source_url = src["insurer"], src["entity"], src["url"]
    save_manifest(docs, manifest_path)
    return report
