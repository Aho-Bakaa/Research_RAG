"""benchmark_parsing_implementations.py — Empirical benchmark of current parsing implementations.

Evaluates PyMuPDF LayoutAwareParser vs. DoclingParser across difficult scientific test cases:
1. Case 1: Multi-column AIAA with Roman Numeral Headings & Dense Math (langtry_menter_2009.pdf, pp. 3-4)
2. Case 2: Grid Turbulence with Complex Experimental Table & Exponent Decay (comte_bellot_corrsin_1966.pdf, pp. 3-4)
3. Case 3: Transition Correlation & Greek Variables (abu_ghannam_shaw_1980.pdf, pp. 2-3)

Measures:
- Extraction latency per page
- Element count and classification distribution (Headings, Paragraphs, Equations, Tables)
- Heading detection accuracy (e.g. Roman numeral 'II.', multi-line titles)
- Equation fidelity (assembled formula text, Greek letters, partial derivatives)
- Table structural integrity (Markdown rows, column alignment)
- Quality Gate scores (LaTeXSyntaxGate, TableStructureGate, TextFidelityGate, GeometricCoverageGate)
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import fitz

from bl_pipeline.rag.parsers.docling_parser import DoclingParser, HAS_DOCLING
from bl_pipeline.rag.parsers.layout_parser import LayoutAwareParser
from bl_pipeline.rag.parsers.quality_gates import ParsingQualityGatePipeline
from bl_pipeline.rag.schema import DocumentElement, ElementType


def extract_page_slice(source_pdf: Path, from_page_0idx: int, to_page_0idx: int, out_pdf: Path) -> Path:
    """Extract a specific page slice from a PDF to a temporary file."""
    src = fitz.open(source_pdf)
    dst = fitz.open()
    dst.insert_pdf(src, from_page=from_page_0idx, to_page=to_page_0idx)
    dst.save(str(out_pdf))
    dst.close()
    src.close()
    return out_pdf


def run_benchmark_case(
    case_name: str,
    pdf_path: Path,
    from_page: int,
    to_page: int,
    target_checks: dict[str, Any],
) -> dict[str, Any]:
    """Execute parsing comparison on a difficult scientific paper slice."""
    print(f"\n{'='*80}", flush=True)
    print(f"RUNNING BENCHMARK: {case_name}", flush=True)
    print(f"Source PDF: {pdf_path.name} (Pages {from_page + 1} to {to_page + 1})", flush=True)
    print(f"{'='*80}", flush=True)

    slice_path = Path(f"tests_scratch_{pdf_path.stem}_p{from_page+1}_p{to_page+1}.pdf")
    extract_page_slice(pdf_path, from_page, to_page, slice_path)
    page_count = to_page - from_page + 1

    quality_gates = ParsingQualityGatePipeline()

    # -------------------------------------------------------------
    # 1. Evaluate PyMuPDF LayoutAwareParser
    # -------------------------------------------------------------
    print(f"\n[1/2] Evaluating PyMuPDF LayoutAwareParser...", flush=True)
    pymupdf_parser = LayoutAwareParser()
    t0 = time.time()
    try:
        pymupdf_elements = pymupdf_parser.parse_pdf(slice_path, paper_id=pdf_path.stem)
        pymupdf_time = time.time() - t0
        pymupdf_audit = quality_gates.audit_elements(pymupdf_elements)
        pymupdf_ok = True
    except Exception as e:
        pymupdf_elements = []
        pymupdf_time = time.time() - t0
        pymupdf_audit = {"error": str(e)}
        pymupdf_ok = False

    # -------------------------------------------------------------
    # 2. Evaluate Docling Neural Parser (do_ocr=False for digital text)
    # -------------------------------------------------------------
    print(f"\n[2/2] Evaluating Docling Neural Parser (Digital Mode)...", flush=True)
    docling_elements: list[DocumentElement] = []
    docling_time = 0.0
    docling_audit: dict[str, Any] = {}
    docling_ok = False

    if HAS_DOCLING:
        try:
            # We test with digital extraction (do_ocr=False) to test neural layout + digital text
            docling_parser = DoclingParser(enable_tableformer_accurate=True, enable_ocr=False)
            t0 = time.time()
            docling_elements, docling_audit = docling_parser.parse_pdf(slice_path, paper_id=pdf_path.stem)
            docling_time = time.time() - t0
            docling_ok = True
        except Exception as e:
            docling_time = time.time() - t0
            docling_audit = {"error": str(e)}
    else:
        docling_audit = {"error": "Docling not installed"}

    # -------------------------------------------------------------
    # Analysis & Comparison
    # -------------------------------------------------------------
    pym_counts = Counter(e.element_type for e in pymupdf_elements)
    doc_counts = Counter(e.element_type for e in docling_elements)

    print(f"\n--- Performance & Element Distribution ---", flush=True)
    print(f"PyMuPDF Time: {pymupdf_time:.2f}s ({pymupdf_time/page_count:.2f}s/page)", flush=True)
    print(f"PyMuPDF Elements: {len(pymupdf_elements)} -> {dict(pym_counts)}", flush=True)
    print(f"PyMuPDF Quality Pass Rate: {pymupdf_audit.get('quality_pass_rate_pct', 0.0)}%", flush=True)

    print(f"\nDocling Time: {docling_time:.2f}s ({docling_time/page_count:.2f}s/page)", flush=True)
    print(f"Docling Elements: {len(docling_elements)} -> {dict(doc_counts)}", flush=True)
    print(f"Docling Quality Pass Rate: {docling_audit.get('quality_pass_rate_pct', 0.0)}%", flush=True)

    # Inspect Specific Target Checks
    inspection_results: dict[str, Any] = {}

    # Check headings
    heading_target = target_checks.get("heading_substring")
    if heading_target:
        pym_found_heading = [e for e in pymupdf_elements if e.element_type == "heading" and heading_target.lower() in e.text.lower()]
        pym_found_as_text = [e for e in pymupdf_elements if heading_target.lower() in e.text.lower()]
        doc_found_heading = [e for e in docling_elements if e.element_type == "heading" and heading_target.lower() in e.text.lower()]
        doc_found_as_text = [e for e in docling_elements if heading_target.lower() in e.text.lower()]

        inspection_results["heading"] = {
            "target": heading_target,
            "pymupdf_detected_as_heading": bool(pym_found_heading),
            "pymupdf_type": pym_found_as_text[0].element_type if pym_found_as_text else "not_found",
            "pymupdf_text": pym_found_as_text[0].text[:80] if pym_found_as_text else "",
            "docling_detected_as_heading": bool(doc_found_heading),
            "docling_type": doc_found_as_text[0].element_type if doc_found_as_text else "not_found",
            "docling_text": doc_found_as_text[0].text[:80] if doc_found_as_text else "",
        }
        print(f"\n[Heading Check: '{heading_target}']", flush=True)
        print(f"  PyMuPDF: detected_as_heading={bool(pym_found_heading)} (type='{inspection_results['heading']['pymupdf_type']}') -> '{inspection_results['heading']['pymupdf_text']}'", flush=True)
        print(f"  Docling: detected_as_heading={bool(doc_found_heading)} (type='{inspection_results['heading']['docling_type']}') -> '{inspection_results['heading']['docling_text']}'", flush=True)

    # Check equation
    eq_target = target_checks.get("equation_tag")
    if eq_target:
        pym_eqs = [e for e in pymupdf_elements if e.element_type == "equation" and (eq_target in e.text or eq_target in (e.equation_ref or ""))]
        doc_eqs = [e for e in docling_elements if e.element_type == "equation" and (eq_target in e.text or eq_target in (e.equation_ref or ""))]

        inspection_results["equation"] = {
            "target": eq_target,
            "pymupdf_found": len(pym_eqs),
            "pymupdf_sample": pym_eqs[0].text if pym_eqs else "NOT_FOUND",
            "docling_found": len(doc_eqs),
            "docling_sample": doc_eqs[0].text if doc_eqs else "NOT_FOUND",
        }
        print(f"\n[Equation Check: '{eq_target}']", flush=True)
        print(f"  PyMuPDF ({len(pym_eqs)} found): {repr(inspection_results['equation']['pymupdf_sample'][:120])}", flush=True)
        print(f"  Docling ({len(doc_eqs)} found): {repr(inspection_results['equation']['docling_sample'][:120])}", flush=True)

    # Check table
    table_target = target_checks.get("table_indicator")
    if table_target:
        pym_tabs = [e for e in pymupdf_elements if e.element_type == "table"]
        doc_tabs = [e for e in docling_elements if e.element_type == "table"]

        inspection_results["table"] = {
            "target": table_target,
            "pymupdf_tables_count": len(pym_tabs),
            "pymupdf_sample": pym_tabs[0].text[:150] if pym_tabs else "NONE",
            "docling_tables_count": len(doc_tabs),
            "docling_sample": doc_tabs[0].text[:150] if doc_tabs else "NONE",
        }
        print(f"\n[Table Check: '{table_target}']", flush=True)
        print(f"  PyMuPDF tables: {len(pym_tabs)} found -> sample: {repr(inspection_results['table']['pymupdf_sample'][:80])}", flush=True)
        print(f"  Docling tables: {len(doc_tabs)} found -> sample: {repr(inspection_results['table']['docling_sample'][:80])}", flush=True)

    # Clean up temporary slice
    if slice_path.exists():
        try:
            slice_path.unlink()
        except Exception:
            pass

    return {
        "case_name": case_name,
        "page_count": page_count,
        "pymupdf": {
            "time_sec": pymupdf_time,
            "elements_count": len(pymupdf_elements),
            "counts_by_type": dict(pym_counts),
            "pass_rate_pct": pymupdf_audit.get("quality_pass_rate_pct", 0.0),
            "flagged_issues": pymupdf_audit.get("flagged_issues_count", 0),
        },
        "docling": {
            "time_sec": docling_time,
            "elements_count": len(docling_elements),
            "counts_by_type": dict(doc_counts),
            "pass_rate_pct": docling_audit.get("quality_pass_rate_pct", 0.0),
            "flagged_issues": docling_audit.get("flagged_issues_count", 0),
        },
        "inspection": inspection_results,
    }


def main():
    base_dir = Path("data/primary_rag_v2_nemotron_8b")
    results = []

    # Case 1: Multi-column AIAA with Roman Numeral Headings & Math
    # langtry_menter_2009.pdf: pages 3 and 4 (0-idx 2 and 3)
    c1 = run_benchmark_case(
        case_name="Case 1: Langtry-Menter (AIAA 2-Column Math & Roman Headings)",
        pdf_path=base_dir / "langtry_menter_2009.pdf",
        from_page=2,
        to_page=3,
        target_checks={
            "heading_substring": "Transition Model Formulation",
            "equation_tag": "(1)",
            "table_indicator": "Table",
        },
    )
    results.append(c1)

    # Case 2: Grid Turbulence with Complex Experimental Table
    # comte_bellot_corrsin_1966.pdf: pages 3 and 4 (0-idx 2 and 3)
    c2 = run_benchmark_case(
        case_name="Case 2: Comte-Bellot & Corrsin (1966 JFM Grid Table & Decay)",
        pdf_path=base_dir / "comte_bellot_corrsin_1966.pdf",
        from_page=2,
        to_page=3,
        target_checks={
            "heading_substring": "Experimental",
            "equation_tag": "M =",
            "table_indicator": "Mesh",
        },
    )
    results.append(c2)

    # Case 3: Empirical Transition Model & Greek Formulas
    # abu_ghannam_shaw_1980.pdf: pages 2 and 3 (0-idx 1 and 2)
    c3 = run_benchmark_case(
        case_name="Case 3: Abu-Ghannam & Shaw (1980 Empirical Polynomials & Greek)",
        pdf_path=base_dir / "abu_ghannam_shaw_1980.pdf",
        from_page=1,
        to_page=2,
        target_checks={
            "heading_substring": "Prediction",
            "equation_tag": "163",
            "table_indicator": "Table",
        },
    )
    results.append(c3)

    out_file = Path("runs/parsing_benchmark_results.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*80}", flush=True)
    print(f"BENCHMARK COMPLETED ACROSS ALL 3 TEST CASES", flush=True)
    print(f"Saved full results to {out_file}", flush=True)
    print(f"{'='*80}", flush=True)


if __name__ == "__main__":
    main()
