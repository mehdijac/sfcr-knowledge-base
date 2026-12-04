"""Rule-based extraction of the key Solvency II figures, with provenance.

Every SFCR reports the same handful of headline numbers (SCR, MCR, eligible
own funds, coverage ratios). They appear many times in a report (synthesis,
section E, QRT annexes), in prose ("pour atteindre 22 961 millions
d'euros") and in table rows ("Capital de solvabilité requis | 22 961 | ...").
We collect every mention as a candidate, normalise it to euros (or a
fraction for ratios), then elect the value most mentions agree on.

The LLM-based extractor (rag/extract_llm.py) can add facts on top; both
write to the same `facts` table, tagged by `method`.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from sfcr_extract.kb.chunk import Chunk

# metric key -> (label regex, kind). Order matters: more specific labels first;
# a span consumed by one metric is not re-read by the next.
METRICS: dict[str, tuple[str, str]] = {
    "mcr_ratio": (
        (
            r"(taux\s+de\s+couverture\s+du\s+(MCR|minimum\s+de\s+capital)|ratio\s+de\s+couverture\s+du\s+(MCR|minimum)"
            r"|couverture\s+du\s+MCR|ratio\s+MCR|ratio\s+de\s+solvabilit[ée]\s+(li[ée]\s+au\s+)?MCR"
            r"|ratio\s+[ée]l[ée]ments\s+[ée]ligibles\s*/\s*MCR"
            r"|ratio\s+(de\s+)?fonds\s+propres\s+[ée]ligibles\s+sur\s+(le\s+)?(minimum\s+de\s+capital\s+requis|MCR))"
        ),
        "ratio",
    ),
    "solvency_ratio": (
        (
            r"(ratio\s+(de\s+)?solvabilit[ée](\s+(II|2))?(\s+(li[ée]\s+au\s+)?SCR)?|taux\s+de\s+couverture\s+du\s+(SCR|capital\s+de\s+solvabilit[ée])"
            r"|ratio\s+de\s+couverture\s+du\s+(SCR|capital\s+de\s+solvabilit[ée])|couverture\s+du\s+SCR|ratio\s+SCR"
            r"|ratio\s+[ée]l[ée]ments\s+[ée]ligibles\s*/\s*SCR"
            r"|ratio\s+(de\s+)?fonds\s+propres\s+[ée]ligibles\s+sur\s+(le\s+)?(capital\s+de\s+solvabilit[ée]\s+requis|SCR))"
        ),
        "ratio",
    ),
    "eligible_own_funds_scr": (
        r"(fonds\s+propres\s+[ée]ligibles(\s*\(EOF\))?(\s+(pour|à\s+la|servant\s+à)\s+(couvrir|couverture\s+d[ue])\s+(le\s+)?(SCR|capital\s+de\s+solvabilit[ée]))?)",
        "amount",
    ),
    "scr": (r"(capital\s+de\s+solvabilit[ée]\s+requis|\bSCR\b)", "amount"),
    "mcr": (r"(minimum\s+de\s+capital(\s+de\s+solvabilit[ée])?\s+requis|\bMCR\b)", "amount"),
}

# Context that disqualifies a label match: text just before it on the line,
# and text right after it. Targets the failure modes seen on the corpus:
# own funds / ratios mentioning "SCR", SCR sub-modules, MCR floor/cap, etc.
_EXCLUDE_BEFORE = {
    "scr": r"(fonds\s+propres|ratio|taux|couverture|couvrir|exc[ée]dentaire|0,25|0,45|plafond|plancher|minimum\s+de|calcul|option)[^|]{0,25}$",
    "mcr": r"(fonds\s+propres|ratio|taux|couverture|couvrir|plafond|plancher|seuil|calcul)[^|]{0,25}$",
    "eligible_own_funds_scr": r"(total\s+des\s+fonds\s+propres\s+[ée]ligibles\s+pour\s+couvrir\s+le\s+minimum)$",
}
_EXCLUDE_AFTER = {
    "scr": r"^\W{0,3}(de\s+base|des?\s+risques?|du\s+risque|d[eu]\s+(march|souscription|change|contrepartie|concentration|cessation|spread|taux)"
    r"|li[ée]\s+au|catastrophe|unitaire|assurance|soci[ée]t[ée]s|op[ée]rationnel|avant\s+diversification|\s*-\s*\d+\s*-)",
    "mcr": r"^\W{0,3}(lin[ée]aire|-\s*formule|-B4A|\s*non\s+vie|global\s+\|\s*MCR=)",
    "eligible_own_funds_scr": r"^\W{0,3}(à\s+la\s+couverture\s+du\s+MCR|pour\s+(couvrir\s+)?le\s+MCR|MCR|pour\s+couvrir\s+le\s+minimum|à\s+la\s+couverture\s+du\s+minimum|,?\s+apr[èe]s\s+imp[ôo]ts)",
}
# A sentence describing a change ("a augmenté de + 369 M€ pour atteindre 22 961 M€"):
# the value we want is the level reached, not the variation.
_VARIATION = re.compile(r"(augment|diminu|baiss|hausse|recul|progress|vari)\w*\s+de\b", re.IGNORECASE)
_LEVEL = re.compile(r"(atteindre|s.[ée]tablir\s+à|passant\s+de\s+[^,]*?\s+à|à)\s+(?=[-\d])", re.IGNORECASE)


LABELS = {
    "solvency_ratio": "Ratio de solvabilité (couverture du SCR)",
    "mcr_ratio": "Ratio de couverture du MCR",
    "eligible_own_funds_scr": "Fonds propres éligibles",
    "scr": "Capital de solvabilité requis (SCR)",
    "mcr": "Minimum de capital requis (MCR)",
}

_NUMBER = re.compile(
    r"(?<![\w.,])(-?\d{1,3}(?:[    .]\d{3})+(?:,\d+)?(?![\d.])|-?\d+\.\d{1,2}(?![\d.])|-?\d+(?:,\d+)?)(\s*%)?"
)
_SCALES = [
    (re.compile(r"milliards?\s+d.?euros|\bMd\s?€|\bMds?\s?€|\bG€", re.IGNORECASE), 1e9),
    (
        re.compile(
            r"millions?\s+d.?euros|\bM\s?€|\bM\s?EUR|\bMEUR|\bm€|en\s+millions|\bmillions\b",
            re.IGNORECASE,
        ),
        1e6,
    ),
    (
        re.compile(
            r"milliers?\s+d.?euros|\bk\s?€|\bK\s?EUR|\bKEUR|en\s+milliers|\bmilliers\b",
            re.IGNORECASE,
        ),
        1e3,
    ),
]


@dataclass
class FactCandidate:
    metric: str
    value: float  # euros, or fraction for ratios
    unit: str  # "EUR" | "ratio"
    raw: str
    page: int
    box: list[float]
    chunk_index: int
    in_table: bool
    primary: bool = False


def parse_number(token: str) -> float:
    if re.fullmatch(r"-?\d+\.\d{1,2}", token):
        return float(token)  # English decimal point: "35.9" (thousands use 3-digit groups)
    return float(re.sub(r"[    .]", "", token).replace(",", "."))


def _scale_hits(text: str) -> list[tuple[int, float]]:
    return sorted((m.start(), scale) for rx, scale in _SCALES for m in rx.finditer(text))


def detect_scale(after: str, before: str = "", *wider: str) -> float | None:
    """Currency scale of a value: right after it, else the nearest mention above, else wider context."""
    if hits := _scale_hits(after[:60]):
        return hits[0][1]
    if hits := _scale_hits(before):
        return hits[-1][1]
    for text in wider:
        if hits := _scale_hits(text):
            return hits[0][1]
    return None


_NOT_A_VALUE_AFTER = re.compile(
    r"^\s*(janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[uû]t|septembre|octobre|novembre|d[ée]cembre|/\s*\d"
    r"|points?|pts|ppts|p\.p\.|fois|ans?\b|%|\))",
    re.IGNORECASE,
)


def _first_value(after_label: str, kind: str) -> tuple[float, str] | None:
    text = after_label[:160]
    variation = _VARIATION.search(text[:60]) if kind == "amount" else None
    if variation:
        level = _LEVEL.search(text, variation.end())
        if not level:
            return None  # only a change is stated, not the level
        text = text[level.end() :]
    for m in _NUMBER.finditer(text):
        token, pct = m.group(1), bool(m.group(2))
        value = parse_number(token)
        before, after = text[: m.start()], text[m.end() :]
        if re.fullmatch(r"(19|20)\d\d", token):
            continue  # a year, not a value
        if before.rstrip().endswith("(") and after.lstrip().startswith(")") and value < 10:
            continue  # footnote marker "(1)" or formula "(1)/(3)"
        if re.search(r"\b[RC]\s?O?$", before) or before.rstrip().endswith("="):
            continue  # QRT row/column code (R0540, C0010) or formula operand
        if kind == "ratio":
            if re.search(
                r"(au-dessus|en\s+dessous|sup[ée]rieure?|inf[ée]rieure?|plus|moins|minimum|cible|seuil|objectif|entre)\s+(de\s+|à\s+)?$",
                before,
                re.IGNORECASE,
            ):
                continue  # a threshold ("au-dessus de 100 %"), not the reported ratio
            if pct and 10 <= value <= 3000:
                return value / 100, m.group(0)
            if not pct and re.search(r"R06[24]0\W*$", before) and 0.1 <= value <= 30:
                return value, m.group(0)  # S.23.01 row R0620 / R0640: ratio given as a fraction
            continue
        if pct:
            return None  # first number after an amount label is a percentage: not our amount
        if _NOT_A_VALUE_AFTER.match(after):
            continue  # a date ("31 décembre"), a count of points, years...
        if abs(value) >= 1:
            return value, m.group(0)
    return None


_YEAR_CELL = re.compile(r"(?:31[/.\s]*(?:12|d[ée]c\w*)[/.\s]*)?((?:19|20)\d\d)")


def _column_years(header: str) -> list[int | None]:
    """Year of each ' | '-separated cell of a header line ([None, 2022, 2023] for '| 2022 | 2023')."""
    years = []
    for cell in header.split(" | "):
        found = _YEAR_CELL.findall(cell)
        years.append(int(found[-1]) if len(found) == 1 else None)
    return years


def _value_for_year(
    line: str,
    label_end: int,
    lines_above: list[str],
    fiscal_year: int | None,
    kind: str,
):
    """In a table row, pick the cell under the fiscal-year column when a header says which one it is."""
    if not fiscal_year or " | " not in line:
        return None
    cells = line.split(" | ")
    for header in reversed(lines_above[-20:]):
        years = _column_years(header)
        if sum(y is not None for y in years) < 2 or fiscal_year not in years:
            continue
        # Header cells line up with the row's value cells: a header starting with a
        # year has no label cell, so its first cell sits above the row's second cell.
        col = years.index(fiscal_year) + (1 if years[0] is not None else 0)
        if 0 < col < len(cells) and label_end <= len(" | ".join(cells[:col])) + 3:
            return _first_value(" | " + cells[col], kind)
        return None
    return None


def extract_from_chunks(
    chunks: list[Chunk], page_texts: dict[int, str], fiscal_year: int | None = None
) -> list[FactCandidate]:
    cands: list[FactCandidate] = []
    prev_lines: list[str] = []
    prev_page = None
    for ci, chunk in enumerate(chunks):
        # All lines of the chunk with their block: a table header can sit in a previous block.
        chunk_lines = [(block, line) for block in chunk.blocks for line in block.text.splitlines()]
        lines = [line for _, line in chunk_lines]
        # A long table is split over several chunks: its header may be in the previous one.
        carry = prev_lines if chunk.blocks and chunk.blocks[0].page == prev_page else []
        prev_lines, prev_page = (carry + lines)[-30:], (chunk.blocks[-1].page if chunk.blocks else None)
        for li, (block, line) in enumerate(chunk_lines):
            taken: list[tuple[int, int]] = []
            for metric, (label_rx, kind) in METRICS.items():
                for m in re.finditer(label_rx, line, re.IGNORECASE):
                    if any(s <= m.start() < e for s, e in taken):
                        continue  # already consumed by a more specific metric
                    if metric in _EXCLUDE_BEFORE and re.search(
                        _EXCLUDE_BEFORE[metric], line[: m.start()], re.IGNORECASE
                    ):
                        continue
                    if metric in _EXCLUDE_AFTER and re.search(_EXCLUDE_AFTER[metric], line[m.end() :], re.IGNORECASE):
                        continue
                    if re.search(r"\bS\.\d\d\.\d\d", line):
                        continue  # QRT template title, not a value line
                    after = line[m.end() :]
                    nxt = chunk_lines[li + 1] if li + 1 < len(chunk_lines) else None
                    # A ratio sentence wrapped onto the next line. Ratios only: their value must
                    # carry a % in a plausible range, so a stray number further on is not taken.
                    if (
                        kind == "ratio"
                        and nxt
                        and nxt[0] is block
                        and " | " not in line + nxt[1]
                        and not after.rstrip().endswith((".", ":"))
                    ):
                        after += " " + nxt[1]
                    found = _value_for_year(line, m.end(), carry + lines[:li], fiscal_year, kind) or _first_value(
                        after, kind
                    )
                    if not found:
                        continue
                    value, _ = found
                    unit = "ratio" if kind == "ratio" else "EUR"
                    if unit == "EUR":
                        context_before = "\n".join(lines[max(0, li - 15) : li])
                        scale = detect_scale(
                            line[m.end() :],
                            context_before,
                            chunk.text,
                            page_texts.get(block.page, ""),
                        )
                        if scale is None:
                            continue
                        value *= scale
                    taken.append((m.start(), m.end()))
                    cands.append(
                        FactCandidate(
                            metric,
                            value,
                            unit,
                            line.strip()[:300],
                            block.page,
                            [round(v, 1) for v in block.bbox],
                            ci,
                            " | " in line,
                        )
                    )
    _elect_primary(cands)
    return cands


def _elect_primary(cands: list[FactCandidate]) -> None:
    """Mark, per metric, the candidate whose value most mentions agree on (ties: table rows, then earliest)."""
    by_metric: dict[str, list[FactCandidate]] = defaultdict(list)
    for c in cands:
        by_metric[c.metric].append(c)
    for group in by_metric.values():
        votes: dict[float, list[FactCandidate]] = defaultdict(list)
        for c in group:
            key = round(c.value, 4) if c.unit == "ratio" else round(c.value / 1e6, 0)
            votes[key].append(c)
        best = max(
            votes.values(),
            key=lambda cs: (
                len(cs),
                sum(c.in_table for c in cs),
                -min(c.page for c in cs),
            ),
        )
        min(best, key=lambda c: (not c.in_table, c.page)).primary = True
