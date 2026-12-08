"""test_scientific_document_router.py — Verification of the 6-stage ScientificDocumentRouter.

Validates:
1. Stage 0 Triage: Continuous feature scoring (DIGITAL vs HYBRID vs SCANNED).
2. Stage 1 Neural Layout + Stage 2 Specialist Routing:
   - Roman numeral heading 'II. Transition Model Formulation' correctly extracted as HEADING (H1).
   - Eq. (1) formula body cleanly isolated without introductory prose and carries non-empty ConfidenceVector.
   - Running headers/footers suppressed with provenance (suppressed=True).
   - Complex scientific table (Comte-Bellot p.10) parsed into CanonicalTable with cell-level math/types.
3. Stage 3 & 4 Reconciliation & Certification:
   - Elements carry ConfidenceVector.
   - Quality gate audit succeeds with high pass rate.
"""
from __future__ import annotations

import os
from pathlib import Path
import fitz
import pytest

from bl_pipeline.rag.parsers.router import ScientificDocumentRouter
from bl_pipeline.rag.schema import (
    ConfidenceVector,
    DocumentElement,
    ElementType,
    PageMode,
)


def extract_slice(src_pdf: Path, from_page_0idx: int, to_page_0idx: int, out_pdf: Path) -> Path:
    src = fitz.open(src_pdf)
    dst = fitz.open()
    dst.insert_pdf(src, from_page=from_page_0idx, to_page=to_page_0idx)
    dst.save(str(out_pdf))
    dst.close()
    src.close()
    return out_pdf


@pytest.fixture(scope="module")
def base_data_dir() -> Path:
    return Path("data/primary_rag_v2_nemotron_8b")


@pytest.fixture(scope="module")
def router() -> ScientificDocumentRouter:
    return ScientificDocumentRouter(enable_tableformer_fast=True)


def test_stage_0_triage(base_data_dir: Path, router: ScientificDocumentRouter):
    """Verify DocumentTriageEngine computes continuous scores and modes."""
    langtry_pdf = base_data_dir / "langtry_menter_2009.pdf"
    assert langtry_pdf.exists()

    triage_results = router.triage_engine.triage_document(langtry_pdf)
    assert len(triage_results) > 0
    p1 = triage_results[0]
    assert p1.page_mode in (PageMode.DIGITAL, PageMode.HYBRID)
    assert p1.text_density > 0.0
    assert p1.confidence > 0.70


def test_stage_1_and_2_langtry_headings_and_math(base_data_dir: Path, router: ScientificDocumentRouter, tmp_path: Path):
    """Verify Langtry-Menter pp. 3-4 extracts Roman Numeral heading and Eq. (1)."""
    langtry_pdf = base_data_dir / "langtry_menter_2009.pdf"
    assert langtry_pdf.exists()

    slice_path = tmp_path / "langtry_slice.pdf"
    extract_slice(langtry_pdf, from_page_0idx=2, to_page_0idx=3, out_pdf=slice_path)

    elements, audit = router.parse_pdf(slice_path, paper_id="langtry_test")
    assert len(elements) > 0

    # 1. Heading check: Roman numeral 'II. Transition Model Formulation'
    headings = [e for e in elements if e.element_type == ElementType.HEADING.value]
    target_heading = [h for h in headings if "transition model formulation" in h.text.lower()]
    assert len(target_heading) >= 1, f"Heading 'II. Transition Model Formulation' not found in headings: {[h.text for h in headings]}"
    h_el = target_heading[0]
    assert h_el.heading_level >= 1
    assert h_el.confidence.detection_confidence >= 0.90

    # 2. Equation check: Eq. (1) isolated without introductory narrative prose
    equations = [e for e in elements if e.element_type == ElementType.EQUATION.value]
    assert len(equations) >= 1, "Expected at least 1 equation extracted"
    
    # Check that equation does NOT contain narrative sentences like 'The transport equation for'
    for eq in equations:
        assert "transport equation for" not in eq.text.lower(), f"Equation contaminated with narrative text: {eq.text}"
        assert eq.confidence.overall_confidence >= 0.75

    # 3. Suppressed Header / Footer check
    suppressed = [e for e in elements if e.suppressed]
    assert len(suppressed) >= 1, "Expected running headers/footers to be flagged as suppressed"
    for s in suppressed:
        assert s.suppression_reason in ("PAGE_HEADER", "PAGE_FOOTER")

    # 4. Quality gate audit check
    assert audit["quality_pass_rate_pct"] >= 70.0


def test_stage_2_comte_bellot_table_dissection(base_data_dir: Path, router: ScientificDocumentRouter, tmp_path: Path):
    """Verify Comte-Bellot 1966 Page 10 extracts table into CanonicalTable."""
    cb_pdf = base_data_dir / "comte_bellot_corrsin_1966.pdf"
    assert cb_pdf.exists()

    slice_path = tmp_path / "cb_slice.pdf"
    # Page 10 (0-indexed 9)
    extract_slice(cb_pdf, from_page_0idx=9, to_page_0idx=9, out_pdf=slice_path)

    elements, audit = router.parse_pdf(slice_path, paper_id="cb_test")
    tables = [e for e in elements if e.element_type == ElementType.TABLE.value]

    assert len(tables) >= 1, "Expected at least 1 table extracted on Comte-Bellot p. 10"
    tbl = tables[0]
    assert tbl.canonical_table is not None
    ct = tbl.canonical_table
    assert ct.num_rows >= 5, f"Expected table rows >= 5, got {ct.num_rows}"
    assert ct.num_cols >= 5, f"Expected table cols >= 5, got {ct.num_cols}"

    # Verify markdown representation can be generated
    md = ct.to_markdown()
    assert "|" in md
    assert ct.to_natural_language_summary() != ""
