"""Unit tests for the pure parts of the pipeline: no PDF, no GPU, no LLM needed."""

from sfcr_extract.kb.chunk import chunk_pages, match_heading
from sfcr_extract.kb.facts import detect_scale, extract_from_chunks, parse_number
from sfcr_extract.kb.parse import Block, PageResult, lines_to_blocks, text_layer_is_usable
from sfcr_extract.ocr_arbiter import OcrCandidate, pick_best
from sfcr_extract.rag.answer import Source, check_answer

# ---------------------------------------------------------------- headings


def test_heading_formats():
    assert match_heading("E.2 Capital de solvabilité requis et minimum de capital requis")[0] == "E.2"
    assert match_heading("A.1 | Activités") == ("A.1", "Activités")
    assert match_heading("C.1.1 | Risque de prime")[0] == "C.1"
    assert match_heading("A.ACTIVITÉS ET RÉSULTATS")[0] == "A"
    assert match_heading("E. GESTION DU CAPITAL")[0] == "E"
    assert match_heading("2 | ACTIVITE ET RESULTATS")[0] == "A"  # numbered chapters (CAMCA)


def test_heading_rejects_toc_and_prose():
    assert match_heading("C.3 Risque de crédit ..................................... 41") is None
    assert match_heading("E.1 Fonds propres | 88") is None
    assert match_heading("A la suite des évolutions réglementaires") is None  # main heading without keyword
    assert match_heading("B.2 exigences en minuscule") is None


# ---------------------------------------------------------------- parsing


def test_lines_to_blocks_rebuilds_table_rows():
    words = [
        (50, 100, 120, 110, "Ratio"),
        (123, 100, 200, 110, "Solvabilité"),
        (300, 100, 330, 110, "254%"),
        (400, 100, 430, 110, "242%"),
        (50, 112, 120, 122, "Total"),
        (123, 112, 160, 122, "actifs"),
        (300, 112, 340, 122, "94"),
        (343, 112, 370, 122, "236"),
    ]
    blocks = lines_to_blocks(words, page_no=1)
    assert len(blocks) == 1 and blocks[0].kind == "table"
    assert blocks[0].text.splitlines() == ["Ratio Solvabilité | 254% | 242%", "Total actifs | 94 236"]


def test_text_layer_usability():
    assert not text_layer_is_usable("")
    assert not text_layer_is_usable("�� ��� ���� " * 30)
    assert text_layer_is_usable("Le capital de solvabilité requis est calculé selon la formule standard " * 3)


# ---------------------------------------------------------------- facts


def _page(text: str, page: int = 1) -> PageResult:
    return PageResult(page, 595, 842, "native", 0.0, [Block(page, (0, 0, 100, 100), text)])


def test_number_and_scale():
    assert parse_number("22 961") == 22961
    assert parse_number("1 234,5") == 1234.5
    assert detect_scale("22 961 millions d'euros") == 1e6
    assert detect_scale("", "(En milliers d'euros)\nfoo") == 1e3


def test_extract_and_elect_facts():
    text = (
        "(En millions d’euros, sauf pourcentages)\n"
        "Capital de solvabilité requis (SCR) | 22 961 | N/A | 22 592\n"
        "Ratio Solvabilité II | 254% | N/A | 242%\n"
        "Le SCR atteint 22 961 millions d'euros en 2022.\n"
    )
    pages = [_page(text)]
    facts = extract_from_chunks(chunk_pages(pages), {1: text})
    primary = {f.metric: f for f in facts if f.primary}
    assert primary["scr"].value == 22961e6
    assert primary["solvency_ratio"].value == 2.54
    assert primary["scr"].in_table


# ---------------------------------------------------------------- answer checks


def _src(sid: str, text: str) -> Source:
    return Source(sid, "chunk", "axa-2022", "AXA SA", 2022, "E.2", 10, 10, [[10, 0, 0, 1, 1]], text)


def test_check_answer_grounded():
    sources = [_src("S1", "Ratio Solvabilité II | 254% | 242%")]
    _, checks = check_answer("Le ratio de solvabilité d'AXA SA est de 254 % en 2022 [S1].", sources)
    assert checks["grounded"] and not checks["unsupported_numbers"]


def test_check_answer_flags_invented_number_and_bad_citation():
    sources = [_src("S1", "Ratio Solvabilité II | 254%")]
    _citations, checks = check_answer("Le ratio est de 261 % [S1][S9].", sources)
    assert checks["unsupported_numbers"] == ["261"]
    assert checks["invalid_citations"] == ["S9"]
    assert not checks["grounded"]


# ---------------------------------------------------------------- legacy OCR arbiter


def test_pick_best_skips_degenerate():
    garbage = "Section" + "." * 80 + "12"
    best = pick_best([OcrCandidate(garbage, "surya"), OcrCandidate("Section 12", "tesseract")])
    assert best.engine == "tesseract"


# ---------------------------------------------------------------- formatting / fidelity


def test_format_value_is_exact_and_french():
    from sfcr_extract.kb.build import format_value

    assert format_value(2_799_444_000, "EUR") == "2 799,4 M€"
    assert format_value(1.505, "ratio") == "150,5 %"


def test_reconstruction_fidelity_detects_missing_words():
    from sfcr_extract.kb.parse import reconstruction_fidelity

    blocks = [Block(1, (0, 0, 1, 1), "Allianz Vie est une société anonyme")]
    assert reconstruction_fidelity(blocks, "Allianz Vie est une société anonyme") == 1.0
    assert reconstruction_fidelity(blocks[:0], "Allianz Vie est une société anonyme") == 0.0


def test_numbers_english_decimal_and_thin_space():
    from sfcr_extract.kb.facts import _NUMBER

    assert parse_number(_NUMBER.search("35.9 Md€").group(1)) == 35.9
    assert parse_number(_NUMBER.search("31.12.2023").group(1)) == 31  # a date, not 31.12
    assert parse_number(_NUMBER.search("est de 1 111 %").group(1)) == 1111


def test_ratio_sentence_wrapped_over_two_lines():
    text = (
        "En 2023, le ratio de couverture du capital de solvabilité requis par les fonds propres éligibles de MMA\n"
        "VIE Assurances Mutuelles se porte à 471% contre 472% à la clôture de l'exercice précédent."
    )
    pages = [PageResult(1, 600, 800, "native", 0.0, [Block(1, (0, 0, 500, 40), text)])]
    facts = extract_from_chunks(chunk_pages(pages), {1: text})
    assert [(f.metric, f.value) for f in facts] == [("solvency_ratio", 4.71)]
