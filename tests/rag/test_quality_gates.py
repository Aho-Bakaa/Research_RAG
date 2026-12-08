"""test_quality_gates.py — Unit tests for the 4-stage scientific parsing quality gates."""
import pytest
from bl_pipeline.rag.schema import DocumentElement, ElementType
from bl_pipeline.rag.parsers.quality_gates import (
    LaTeXSyntaxGate,
    TableStructureGate,
    TextFidelityGate,
    GeometricCoverageGate,
    ParsingQualityGatePipeline,
)


def test_latex_syntax_gate_valid():
    gate = LaTeXSyntaxGate()
    valid_formula = r"\frac{\partial (\rho \gamma)}{\partial t} + \frac{\partial (\rho U_j \gamma)}{\partial x_j} = P_\gamma - E_\gamma"
    res = gate.evaluate(valid_formula)
    assert res.passed is True
    assert res.score == 1.0
    assert len(res.issues) == 0


def test_latex_syntax_gate_invalid_delimiters():
    gate = LaTeXSyntaxGate()
    broken_formula = r"\frac{\partial (\rho \gamma}{\partial t} + P_\gamma"  # missing closing parenthesis
    res = gate.evaluate(broken_formula)
    assert res.passed is False
    assert any("Mismatched brackets" in issue for issue in res.issues)
    assert res.remediation_action == "crop_reparse_math"


def test_latex_syntax_gate_trailing_operator():
    gate = LaTeXSyntaxGate()
    trailing_formula = r"Re_{\theta t} = 163 + "  # ends in trailing +
    res = gate.evaluate(trailing_formula)
    assert res.passed is False
    assert any("incomplete binary/relational operator" in issue for issue in res.issues)


def test_table_structure_gate_valid():
    gate = TableStructureGate()
    valid_table = """
| Parameter | Value | Unit | Description |
|-----------|-------|------|-------------|
| Tu        | 3.0   | %    | Turbulence intensity |
| Re_theta  | 400.0 | -    | Momentum thickness Reynolds |
"""
    res = gate.evaluate(valid_table)
    assert res.passed is True
    assert res.score == 1.0


def test_table_structure_gate_flattened_and_empty():
    gate = TableStructureGate()
    broken_table = "Single line string that is not a table"
    res = gate.evaluate(broken_table)
    assert res.passed is False
    assert res.remediation_action == "tableformer_accurate"


def test_text_fidelity_gate_control_chars():
    gate = TextFidelityGate()
    dirty_text = "Boundary layer flow\x00\x01with non-printable\x1f codes"
    res = gate.evaluate(dirty_text)
    assert res.passed is False
    assert any("control characters" in issue for issue in res.issues)
    assert res.remediation_action == "normalize_scientific"


def test_geometric_coverage_gate_gap():
    gate = GeometricCoverageGate()
    el1 = DocumentElement(
        element_type=ElementType.PARAGRAPH.value,
        text="First paragraph text",
        page=1,
        bbox=[72.0, 100.0, 500.0, 150.0],
    )
    # Gap of 100pt between y=150 and y=250
    el2 = DocumentElement(
        element_type=ElementType.PARAGRAPH.value,
        text="Second paragraph text after an unparsed equation",
        page=1,
        bbox=[72.0, 250.0, 500.0, 300.0],
    )
    gaps = gate.evaluate_page_elements([el1, el2], gap_threshold_pt=60.0)
    assert len(gaps) == 1
    assert gaps[0].passed is False
    assert gaps[0].remediation_action == "unparsed_band_scan"
    assert gaps[0].metadata["gap_size_pt"] == 100.0


def test_parsing_quality_gate_pipeline_audit():
    pipeline = ParsingQualityGatePipeline()
    elements = [
        DocumentElement(
            element_type=ElementType.HEADING.value,
            text="3. Transition Formulation",
            page=1,
            bbox=[72.0, 50.0, 500.0, 70.0],
        ),
        DocumentElement(
            element_type=ElementType.PARAGRAPH.value,
            text="The transport equation for intermittency is defined as follows:",
            page=1,
            bbox=[72.0, 75.0, 500.0, 95.0],
        ),
        DocumentElement(
            element_type=ElementType.EQUATION.value,
            text=r"\frac{\partial \gamma}{\partial t} = P_\gamma - E_\gamma",
            page=1,
            bbox=[72.0, 100.0, 500.0, 130.0],
        ),
    ]
    report = pipeline.audit_elements(elements)
    assert report["total_elements_audited"] == 3
    assert report["quality_pass_rate_pct"] == 100.0
    assert report["flagged_issues_count"] == 0
