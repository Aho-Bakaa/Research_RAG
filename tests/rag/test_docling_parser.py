"""test_docling_parser.py — Unit test for Docling neural parser and quality gate integration."""
from pathlib import Path
from bl_pipeline.rag.parsers.docling_parser import DoclingParser


def test_docling_parser_initialization():
    parser = DoclingParser()
    assert parser is not None
    assert parser.quality_gate is not None


def test_docling_parser_fallback_on_real_pdf():
    parser = DoclingParser()
    pdf_candidates = list(Path("data").glob("**/*.pdf"))
    if not pdf_candidates:
        return

    test_pdf = pdf_candidates[0]
    elements, audit_report = parser.parse_pdf(test_pdf, paper_id="test_paper")

    assert len(elements) > 0
    assert "quality_pass_rate_pct" in audit_report
    assert audit_report["quality_pass_rate_pct"] >= 0.0
    assert any(e.element_type in ("paragraph", "heading", "equation", "table") for e in elements)
