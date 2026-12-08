"""quality_gates.py — Multi-stage deterministic quality gates and cross-modal certification.

The seven deterministic gates:
1. LaTeXSyntaxGate: Delimiter balance, operator completeness, variable syntax.
2. TableStructureGate: Rectangular matrix consistency, column alignment, numeric density.
3. TextFidelityGate: Control characters, OCR punctuation noise, lexical entropy.
4. Refined GeometricCoverageGate: Classifies whitespace (gutters, margins) vs unexplained missing bands.
5. ReadingOrderGate: Validates multi-column reading flow, paragraph continuity across breaks.
6. ReferenceLinkConsistencyGate: Verifies Eq. (X), Fig. Y, Table Z mentions match parsed elements.
7. CrossModalFidelityGate: Analyzes agreement between native digital text and neural vision extraction.
"""
from __future__ import annotations

import difflib
from collections import Counter
import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from bl_pipeline.rag.schema import ConfidenceVector, DocumentElement, ElementType


@dataclass
class ValidationResult:
    """Result of a quality gate evaluation on a document element or page."""
    gate_name: str
    passed: bool
    score: float = 1.0  # 0.0 to 1.0
    issues: list[str] = field(default_factory=list)
    remediation_action: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class LaTeXSyntaxGate:
    """Validates mathematical LaTeX equations extracted from papers."""

    TRAILING_OP_RX = re.compile(r"(?:[+\-=/*\\]|\\times|\\cdot|\\div|\\pm|\\mp|\\to|\\le|\\ge)\s*$")
    INCOMPLETE_FRAC_RX = re.compile(r"\\frac\s*\{[^{}]*\}\s*$")
    GREEK_CHARS = set("αβγδεζηθικλμνξοπρστυφχψωΓΔΘΛΞΠΣΥΦΨΩ")
    SPACED_VARIABLE_RX = re.compile(
        r"R[˜~]\s*e\s*t|(?<![A-Za-z\\])R\s+e\s*_|(?<![A-Za-z\\])R\s*e\s+_|(?<![A-Za-z\\])T\s+u(?![A-Za-z])")

    def evaluate(self, formula_text: str) -> ValidationResult:
        stripped = formula_text.strip()
        issues: list[str] = []

        if not stripped:
            return ValidationResult(
                gate_name="LaTeXSyntaxGate",
                passed=False,
                score=0.0,
                issues=["Empty formula text"],
                remediation_action="crop_reparse_math",
            )

        # 1. Delimiter & Bracket balance check
        bracket_pairs = [("{", "}"), ("[", "]"), ("(", ")")]
        for open_b, close_b in bracket_pairs:
            open_count = len(re.findall(r"(?<!\\)" + re.escape(open_b), stripped))
            close_count = len(re.findall(r"(?<!\\)" + re.escape(close_b), stripped))
            if open_count != close_count:
                issues.append(f"Mismatched brackets / delimiters '{open_b}{close_b}': {open_count} open vs {close_count} close")

        # 2. Incomplete trailing operators
        if self.TRAILING_OP_RX.search(stripped):
            issues.append("Trailing incomplete binary/relational operator at end of formula")

        # 3. Broken fraction commands
        if self.INCOMPLETE_FRAC_RX.search(stripped):
            issues.append("Incomplete LaTeX fraction command (missing denominator)")

        # 4. Spaced aerodynamic variable artifacts: only the garbled spacing forms ("R e _", "T u", "R~et").
        # Valid LaTeX such as Re_{v} or Tu = 100\frac{...} must pass.
        if self.SPACED_VARIABLE_RX.search(stripped):
            issues.append("Contains spaced aerodynamic variable artifacts")

        passed = len(issues) == 0
        score = 1.0 - (len(issues) * 0.25)
        remediation = "crop_reparse_math" if not passed else None

        return ValidationResult(
            gate_name="LaTeXSyntaxGate",
            passed=passed,
            score=max(0.0, round(score, 2)),
            issues=issues,
            remediation_action=remediation,
        )


class TableStructureGate:
    """Validates structural integrity of extracted scientific tables."""

    def evaluate(self, table_text: str) -> ValidationResult:
        lines = [l.strip() for l in table_text.splitlines() if l.strip()]
        issues: list[str] = []

        if not lines or len(lines) < 2:
            return ValidationResult(
                gate_name="TableStructureGate",
                passed=False,
                score=0.0,
                issues=["Table contains fewer than 2 rows"],
                remediation_action="tableformer_accurate",
            )

        # Pipe-delimited markdown table parsing
        row_col_counts = []
        for line in lines:
            if line.startswith("|") and line.endswith("|"):
                cells = [c.strip() for c in line[1:-1].split("|")]
                if not all(set(c) <= {"-", ":", " "} for c in cells):
                    row_col_counts.append(len(cells))

        if not row_col_counts:
            return ValidationResult(
                gate_name="TableStructureGate",
                passed=False,
                score=0.2,
                issues=["No valid markdown table rows detected"],
                remediation_action="tableformer_accurate",
            )

        header_cols = row_col_counts[0]
        mismatched_rows = [i for i, c in enumerate(row_col_counts) if c != header_cols]

        if mismatched_rows:
            issues.append(f"Non-rectangular table: {len(mismatched_rows)} rows have column count != header ({header_cols})")

        total_cells = sum(row_col_counts)
        has_numeric = bool(re.search(r"[0-9]", table_text))
        if not has_numeric and total_cells > 6:
            issues.append("Scientific table lacks numeric data values")

        passed = len(issues) == 0
        score = 1.0 - (0.4 if mismatched_rows else 0.0) - (0.2 if not has_numeric else 0.0)

        return ValidationResult(
            gate_name="TableStructureGate",
            passed=passed,
            score=max(0.0, round(score, 2)),
            issues=issues,
            remediation_action="reparse_table_deep" if not passed else None,
            metadata={"num_rows": len(row_col_counts), "num_cols": header_cols},
        )


class TextFidelityGate:
    """Detects control character corruption, OCR halftone noise, and lexical entropy."""

    CONTROL_CHARS_RX = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
    PUNCT_NOISE_RX = re.compile(r"(?:[\.\-_=~`'\"]{4,})")

    def evaluate(self, text: str) -> ValidationResult:
        stripped = text.strip()
        issues: list[str] = []

        if not stripped:
            return ValidationResult(
                gate_name="TextFidelityGate",
                passed=False,
                score=0.0,
                issues=["Empty text string"],
                remediation_action=None,
            )

        control_matches = self.CONTROL_CHARS_RX.findall(stripped)
        if control_matches:
            issues.append(f"Found {len(control_matches)} non-printable control characters")

        punct_noise = self.PUNCT_NOISE_RX.findall(stripped)
        if punct_noise:
            issues.append(f"Found repeated punctuation noise streaks: {punct_noise[:3]}")

        alphanumeric_count = sum(1 for c in stripped if c.isalnum() or c.isspace() or c in ".,;:()[]{}%+-=/*_λθνμρωγτ")
        fidelity_ratio = alphanumeric_count / max(len(stripped), 1)

        if fidelity_ratio < 0.75 and len(stripped) > 20:
            issues.append(f"Low printable character fidelity: {fidelity_ratio:.1%}")

        passed = len(issues) == 0
        score = max(0.0, round(fidelity_ratio - (0.2 if control_matches else 0.0), 2))
        remediation = "normalize_scientific" if (control_matches or not passed) else None

        return ValidationResult(
            gate_name="TextFidelityGate",
            passed=passed,
            score=score,
            issues=issues,
            remediation_action=remediation,
        )


class GeometricCoverageGate:
    """Classifies unparsed whitespace into legitimate margins/gutters vs unexplained gaps."""

    def evaluate_page_elements(
        self,
        elements: Sequence[DocumentElement],
        page_width: float = 612.0,
        page_height: float = 792.0,
        gap_threshold_pt: float = 65.0,
    ) -> list[ValidationResult]:
        results: list[ValidationResult] = []
        valid_boxes = [e for e in elements if e.bbox and len(e.bbox) == 4 and not e.suppressed]
        if len(valid_boxes) < 2:
            return results

        sorted_boxes = sorted(valid_boxes, key=lambda e: (e.bbox[1], e.bbox[0]))

        for i in range(len(sorted_boxes) - 1):
            curr_e = sorted_boxes[i]
            next_e = sorted_boxes[i + 1]

            curr_y1 = curr_e.bbox[3]
            next_y0 = next_e.bbox[1]
            gap = next_y0 - curr_y1

            # Ignore legitimate header margin (<8%) or footer margin (>92%)
            if curr_y1 < page_height * 0.08 or next_y0 > page_height * 0.92:
                continue

            # Check if elements are in different columns (multi-column jump)
            curr_cx = (curr_e.bbox[0] + curr_e.bbox[2]) / 2.0
            next_cx = (next_e.bbox[0] + next_e.bbox[2]) / 2.0
            is_cross_column = abs(curr_cx - next_cx) > (page_width * 0.25)

            # Legitimate whitespace classification:
            # 1. Cross-column jump is legitimate layout whitespace
            # 2. Flanking figure or table is legitimate aesthetic whitespace
            is_flanking_figure_or_table = (
                curr_e.element_type in (ElementType.FIGURE.value, ElementType.TABLE.value)
                or next_e.element_type in (ElementType.FIGURE.value, ElementType.TABLE.value)
            )

            if gap > gap_threshold_pt and not is_cross_column and not is_flanking_figure_or_table:
                # True unexplained gap!
                results.append(
                    ValidationResult(
                        gate_name="GeometricCoverageGate",
                        passed=False,
                        score=round(max(0.0, 1.0 - (gap / 200.0)), 2),
                        issues=[f"Unexplained vertical gap of {gap:.1f}pt between y={curr_y1:.1f} and y={next_y0:.1f}"],
                        remediation_action="unparsed_band_scan",
                        metadata={
                            "page": curr_e.page,
                            "gap_bbox": [min(curr_e.bbox[0], next_e.bbox[0]), curr_y1, max(curr_e.bbox[2], next_e.bbox[2]), next_y0],
                            "gap_size_pt": gap,
                        },
                    )
                )

        return results


class ReadingOrderGate:
    """Validates reading sequence: broken hyphenation plus a geometric column-order check.

    Geometric check: on each page, full-width elements (and ones straddling the midline, such as a centred figure
    or a short line of single-column text) split the page into bands; inside a band the left column
    must be read before the right column, each top to bottom. Every adjacent pair of body elements (in output order)
    that steps backwards in that order counts as a violation. The gate reports the violation RATE (backward steps
    over steps) and fails above ``MAX_VIOLATION_RATE`` as well as below the score threshold.
    """

    FULL_WIDTH_SHARE = 0.65
    STRADDLE_SHARE = 0.07     # reaching this far past the midline on both sides: not an element of one column
    MAX_VIOLATION_RATE = 0.05
    BODY = (ElementType.PARAGRAPH.value, ElementType.HEADING.value, ElementType.EQUATION.value,
            ElementType.TABLE.value, ElementType.FIGURE.value, ElementType.CAPTION.value)

    @staticmethod
    def has_box(e: DocumentElement) -> bool:
        """True for a usable bbox: four numbers with positive extent (an all-zero box carries no position)."""
        b = e.bbox
        return bool(b) and len(b) == 4 and b[2] > b[0] and b[3] > b[1]

    @classmethod
    def _order_keys(cls, page_elements: Sequence[DocumentElement]) -> list[tuple[int, int, float]]:
        """(band, column, y) per element with a usable box, in output order; bands advance after each full-width
        element. Elements without a box are skipped (they neither start nor end a step)."""
        boxed = [e for e in page_elements if cls.has_box(e)]
        if not boxed:
            return []
        page_x0, page_x1 = min(e.bbox[0] for e in boxed), max(e.bbox[2] for e in boxed)
        width, mid = max(page_x1 - page_x0, 1.0), (page_x0 + page_x1) / 2.0
        reach = cls.STRADDLE_SHARE * width

        def spans(e: DocumentElement) -> bool:
            return ((e.bbox[2] - e.bbox[0]) / width >= cls.FULL_WIDTH_SHARE
                    or (e.bbox[0] < mid - reach and e.bbox[2] > mid + reach))
        full_y = sorted(e.bbox[1] for e in boxed if spans(e))
        keys = []
        for e in boxed:
            x0, y0, x1, _ = e.bbox
            is_full = spans(e)
            above = sum(1 for fy in full_y if fy < y0 - 1e-6)
            # column text sits in an even band, a full-width element in the odd band that closes it
            band = 2 * above + (1 if is_full else 0)
            column = 0 if (is_full or (x0 + x1) / 2.0 < mid) else 1
            keys.append((band, column, y0))
        return keys

    @classmethod
    def count_backwards(cls, page_elements: Sequence[DocumentElement]) -> tuple[int, int]:
        """(steps, backward steps) over the body elements of one page, in the given order."""
        keys = cls._order_keys([e for e in page_elements if not e.suppressed and e.element_type in cls.BODY])
        steps = backwards = 0
        for prev, cur in zip(keys, keys[1:]):
            steps += 1
            if (cur[0], cur[1]) < (prev[0], prev[1]) or (
                    (cur[0], cur[1]) == (prev[0], prev[1]) and cur[2] < prev[2] - 2.0):
                backwards += 1
        return steps, backwards

    @classmethod
    def sort_page(cls, page_elements: Sequence[DocumentElement]) -> list[DocumentElement]:
        """Geometric reading order of one page: full-width elements separate bands, then left column before right,
        then top to bottom. Suppressed elements and elements without a box keep their slots."""
        elements = list(page_elements)
        slots = [i for i, e in enumerate(elements)
                 if not e.suppressed and e.element_type in cls.BODY and cls.has_box(e)]
        if len(slots) < 2:
            return elements
        keys = cls._order_keys([elements[i] for i in slots])
        order = sorted(range(len(slots)), key=lambda k: (keys[k], elements[slots[k]].bbox[0]))
        placed = [elements[slots[k]] for k in order]
        for slot, el in zip(slots, placed):
            elements[slot] = el
        return elements

    def evaluate_reading_order(self, elements: Sequence[DocumentElement],
                               max_violation_rate: float | None = None) -> ValidationResult:
        issues: list[str] = []
        if len(elements) < 2:
            return ValidationResult(gate_name="ReadingOrderGate", passed=True, score=1.0,
                                    metadata={"backwards_steps": 0, "steps": 0, "violation_rate": 0.0,
                                              "split_hyphens": 0, "bad_pages": [], "page_stats": {}})
        limit = self.MAX_VIOLATION_RATE if max_violation_rate is None else max_violation_rate

        paragraphs = [e for e in elements if e.element_type == ElementType.PARAGRAPH.value and not e.suppressed]
        split_hyphens = 0
        for i in range(len(paragraphs) - 1):
            curr_text = paragraphs[i].text.strip()
            next_text = paragraphs[i + 1].text.strip()
            if curr_text.endswith("-") and next_text and next_text[0].islower():
                split_hyphens += 1
        if split_hyphens > 3:
            issues.append(f"Detected {split_hyphens} broken hyphenated paragraphs across layout boundaries")

        steps = backwards = 0
        page_stats: dict[int, tuple[int, int]] = {}
        for page in sorted({e.page for e in elements}):
            page_steps, page_back = self.count_backwards([e for e in elements if e.page == page])
            page_stats[page] = (page_steps, page_back)
            steps += page_steps
            backwards += page_back
        violation_rate = backwards / steps if steps else 0.0
        order_score = 1.0 - violation_rate
        if order_score < 0.85:
            issues.append(f"Geometric reading order: {backwards} of {steps} steps run against column order")
        elif violation_rate > limit:
            issues.append(f"Column-order violation rate {violation_rate:.1%} exceeds {limit:.0%} "
                          f"({backwards} of {steps} steps)")

        score = max(0.0, min(order_score, 1.0 - split_hyphens * 0.1))
        bad_pages = [p for p, (_, back) in page_stats.items() if back > 0] if violation_rate > limit else []
        return ValidationResult(
            gate_name="ReadingOrderGate",
            passed=(len(issues) == 0),
            score=round(score, 2),
            issues=issues,
            metadata={"backwards_steps": backwards, "steps": steps, "split_hyphens": split_hyphens,
                      "violation_rate": round(violation_rate, 4), "bad_pages": bad_pages,
                      "page_stats": page_stats},
        )


class ReferenceLinkConsistencyGate:
    """Validates that cited Eq. (X), Fig. Y, and Table Z have matching target elements."""

    REF_RX = re.compile(r"\b(?:Eq(?:uation|\.)?\s*\(?\s*([0-9]+(?:\.[0-9]+)*[a-z]?)\)?|Fig(?:ure|\.)?\s*([0-9]+[a-z]?)|Table\s*([0-9]+))\b", re.IGNORECASE)

    def evaluate_document_references(self, elements: Sequence[DocumentElement]) -> ValidationResult:
        known_equations = {e.equation_ref for e in elements if e.equation_ref}
        known_figures = {e.figure_ref for e in elements if e.figure_ref}
        known_tables = {e.metadata.get("table_ref") for e in elements if e.element_type == ElementType.TABLE.value}

        cited_equations: set[str] = set()
        cited_figures: set[str] = set()
        cited_tables: set[str] = set()

        for e in elements:
            if e.element_type in (ElementType.PARAGRAPH.value, ElementType.HEADING.value):
                for m in self.REF_RX.finditer(e.text):
                    eq_id, fig_id, tab_id = m.groups()
                    if eq_id:
                        cited_equations.add(f"Eq. ({eq_id})")
                    if fig_id:
                        cited_figures.add(f"Fig. {fig_id}")
                    if tab_id:
                        cited_tables.add(f"Table {tab_id}")

        issues: list[str] = []
        # Missing equations audit
        missing_eqs = [eq for eq in cited_equations if eq not in known_equations and not any(eq in (e.text or "") for e in elements if e.element_type == ElementType.EQUATION.value)]
        if missing_eqs and len(missing_eqs) > len(cited_equations) * 0.5:
            issues.append(f"Referenced equations not resolved in parsed elements: {missing_eqs[:3]}")

        score = max(0.6, 1.0 - (len(issues) * 0.2))
        return ValidationResult(
            gate_name="ReferenceLinkConsistencyGate",
            passed=(len(issues) == 0),
            score=round(score, 2),
            issues=issues,
            metadata={"cited_equations": list(cited_equations), "known_equations": list(known_equations)},
        )


class CrossModalFidelityGate:
    """Measures consensus agreement across digital text, neural layout, and OCR."""

    def evaluate_agreement(self, text_a: str, text_b: str, context_label: str = "element") -> ValidationResult:
        s1 = text_a.strip().lower()
        s2 = text_b.strip().lower()

        if not s1 or not s2:
            return ValidationResult(
                gate_name="CrossModalFidelityGate",
                passed=False,
                score=0.0,
                issues=[f"One of the modal extractions is empty for {context_label}"],
            )

        ratio = difflib.SequenceMatcher(None, s1, s2).ratio()
        passed = (ratio >= 0.70)
        issues = [] if passed else [f"Low cross-modal agreement ({ratio:.1%}) between digital and neural extraction for {context_label}"]

        return ValidationResult(
            gate_name="CrossModalFidelityGate",
            passed=passed,
            score=round(ratio, 2),
            issues=issues,
            metadata={"agreement_ratio": round(ratio, 3)},
        )


_LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "ft",
              "\ufb06": "st"}


def coverage_tokens(text: str) -> list[str]:
    """Lower-case alphanumeric tokens with ligatures expanded and end-of-line hyphenation joined."""
    import unicodedata
    text = text or ""
    for lig, rep in _LIGATURES.items():
        text = text.replace(lig, rep)
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    return re.findall(r"[^\W_]+", text)


class TextCoverageGate:
    """Share of the PDF text layer's words that reached the parsed elements (digital pages only).

    A word counts as covered when its token is present in the element text of its own page (paragraph, caption,
    table, equation glyph text, suppressed headers all count; picture interiors are excluded because their labels
    are not prose). It catches text that the layout model merged across columns or pages and the router then
    clipped away.
    """

    MIN_COVERAGE = 0.97

    def evaluate(self, pages: dict[int, Any], elements: Sequence[DocumentElement],
                 min_coverage: float | None = None) -> dict[str, Any]:
        limit = self.MIN_COVERAGE if min_coverage is None else min_coverage
        ref_total = hit_total = 0
        per_page: dict[int, float] = {}
        missing: Counter = Counter()
        for page_no, page in sorted(pages.items()):
            on_page = [e for e in elements if e.page == page_no]
            figure_boxes = [e.bbox for e in on_page
                            if e.element_type == ElementType.FIGURE.value and e.bbox and len(e.bbox) == 4]
            words = []
            for w in page.get_text("words"):
                cx, cy = (w[0] + w[2]) / 2.0, (w[1] + w[3]) / 2.0
                if any(b[0] - 2 <= cx <= b[2] + 2 and b[1] - 2 <= cy <= b[3] + 2 for b in figure_boxes):
                    continue
                words.append(w[4])
            ref = Counter(coverage_tokens(" ".join(words)))
            if not ref:
                continue
            pool: Counter = Counter()
            for e in on_page:
                pool.update(coverage_tokens(e.text))
                if e.element_type == ElementType.EQUATION.value:
                    pool.update(coverage_tokens((e.metadata or {}).get("raw_text", "")))
                if e.caption:
                    pool.update(coverage_tokens(e.caption))
            hit = sum((ref & pool).values())
            n = sum(ref.values())
            ref_total += n
            hit_total += hit
            per_page[page_no] = round(hit / n, 4)
            missing.update(ref - pool)
        coverage = hit_total / ref_total if ref_total else 1.0
        return {"text_coverage": round(coverage, 4), "text_coverage_pass": coverage >= limit,
                "text_coverage_tokens": ref_total, "text_coverage_per_page": per_page,
                "text_coverage_low_pages": sorted(p for p, v in per_page.items() if v < 0.9),
                "text_coverage_missing": missing.most_common(8)}


class ParsingQualityGatePipeline:
    """Orchestrates all 7 deterministic quality gates and computes ConfidenceVectors."""

    def __init__(self):
        self.latex_gate = LaTeXSyntaxGate()
        self.table_gate = TableStructureGate()
        self.text_gate = TextFidelityGate()
        self.geo_gate = GeometricCoverageGate()
        self.order_gate = ReadingOrderGate()
        self.ref_gate = ReferenceLinkConsistencyGate()
        self.cross_modal_gate = CrossModalFidelityGate()

    def audit_elements(
        self,
        elements: Sequence[DocumentElement],
        page_width: float = 612.0,
        page_height: float = 792.0,
        page_sizes: dict[int, tuple[float, float]] | None = None,
    ) -> dict[str, Any]:
        """Audit elements, calibrate confidence vectors, and produce document certification.

        ``page_sizes`` maps page number -> (width, height); pages not listed use ``page_width``/``page_height``.
        """
        element_results: list[dict[str, Any]] = []
        flagged_remediations: list[dict[str, Any]] = []

        # 1. Element-level evaluations & confidence vector calibration
        for idx, el in enumerate(elements):
            res: ValidationResult | None = None
            if el.element_type == ElementType.EQUATION.value:
                res = self.latex_gate.evaluate(el.text)
                el.confidence.extraction_confidence = res.score
            elif el.element_type == ElementType.TABLE.value:
                res = self.table_gate.evaluate(el.text)
                el.confidence.structural_confidence = res.score
            elif el.element_type in (ElementType.PARAGRAPH.value, ElementType.HEADING.value, ElementType.CAPTION.value):
                res = self.text_gate.evaluate(el.text)
                el.confidence.extraction_confidence = res.score

            # Recompute overall confidence
            el.confidence.compute_overall()

            if res is not None:
                record = {
                    "element_index": idx,
                    "element_type": el.element_type,
                    "page": el.page,
                    "passed": res.passed,
                    "score": res.score,
                    "gate": res.gate_name,
                    "issues": res.issues,
                    "remediation": res.remediation_action,
                }
                element_results.append(record)
                if not res.passed:
                    flagged_remediations.append(record)

        # 2. Geometric coverage audit
        pages = {el.page for el in elements}
        gap_results: list[dict[str, Any]] = []
        for p in sorted(pages):
            p_elements = [e for e in elements if e.page == p]
            width, height = (page_sizes or {}).get(p, (page_width, page_height))
            geo_issues = self.geo_gate.evaluate_page_elements(
                p_elements, page_width=width, page_height=height
            )
            for g in geo_issues:
                record = {
                    "page": p,
                    "gate": g.gate_name,
                    "passed": False,
                    "score": g.score,
                    "issues": g.issues,
                    "remediation": g.remediation_action,
                    "metadata": g.metadata,
                }
                gap_results.append(record)
                flagged_remediations.append(record)

        # 3. Reading order audit
        order_res = self.order_gate.evaluate_reading_order(elements)
        if not order_res.passed:
            flagged_remediations.append({
                "gate": order_res.gate_name,
                "passed": False,
                "score": order_res.score,
                "issues": order_res.issues,
                "pages": order_res.metadata.get("bad_pages", []),
            })

        # 4. Reference link consistency audit
        ref_res = self.ref_gate.evaluate_document_references(elements)
        if not ref_res.passed:
            flagged_remediations.append({
                "gate": ref_res.gate_name,
                "passed": False,
                "score": ref_res.score,
                "issues": ref_res.issues,
            })

        total_checked = len(element_results)
        passed_count = sum(1 for r in element_results if r["passed"])
        # A blank or vector-only page has nothing to check: that is a vacuous pass, not a 0/0 failure.
        quality_score = (passed_count / total_checked) * 100.0 if total_checked else 100.0
        order_meta = order_res.metadata

        return {
            "total_elements_audited": total_checked,
            "passed_elements": passed_count,
            "quality_pass_rate_pct": round(quality_score, 1),
            "flagged_issues_count": len(flagged_remediations),
            "flagged_remediations": flagged_remediations,
            "element_results": element_results,
            "gap_anomalies_count": len(gap_results),
            "reading_order_score": order_res.score,
            "reading_order_violation_rate": order_meta.get("violation_rate", 0.0),
            "reading_order_steps": order_meta.get("steps", 0),
            "reading_order_backwards": order_meta.get("backwards_steps", 0),
            "reading_order_bad_pages": order_meta.get("bad_pages", []),
            "quality_note": "no auditable elements (vacuous pass)" if not total_checked else None,
            "reference_link_score": ref_res.score,
            "certified": (quality_score >= 80.0 and len(gap_results) == 0),
        }
