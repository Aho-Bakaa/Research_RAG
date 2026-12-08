"""cell_dissector.py — Cell-level semantic classifier and canonical table dissector.

Deconstructs tables into structured 2D canonical representations:
- Classifies each cell: TEXT, NUMERIC, FORMULA, MIXED, or EMPTY
- Detects mathematical variables, Greek symbols, superscripts, and relations
- Wraps cell formulas into clean LaTeX syntax ($ ... $)
- Produces CanonicalTable instances deriving Markdown, HTML, CSV, and summaries
"""
from __future__ import annotations

import re
from typing import Any, Sequence

try:
    import fitz
except ImportError:
    fitz = None  # type: ignore

from bl_pipeline.rag.parsers.scientific_normalizer import normalize_scientific_text
from bl_pipeline.rag.schema import (
    CanonicalTable,
    CanonicalTableCell,
    CellContentType,
)

# Regex for pure numeric data (with optional signs, commas, decimals, units like %, deg)
_NUMERIC_RX = re.compile(r"^[-+]?[0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]+)?\s*(?:%|°|deg|cm|mm|m|s|kg|Pa|kPa|MPa)?$", re.IGNORECASE)

# Regex for equation syntax / relations
_EQUATION_REL_RX = re.compile(r"(?:[=><≈≤≥∝±]|[/×÷·]\s*[a-zA-Z0-9])")

# Mathematical symbols
_MATH_SYMBOLS = set("²³√∫∑∂∝≈≤≥±×÷·λθγνωρτμφψχη")


class CellSemanticClassifier:
    """Classifies table cell contents into semantic types and formats LaTeX math."""

    def classify_cell(self, raw_text: str) -> tuple[CellContentType, str, str | None]:
        """Classify cell text. Returns (content_type, normalized_text, math_latex)."""
        stripped = raw_text.strip()
        if not stripped:
            return CellContentType.EMPTY, "", None

        normalized = normalize_scientific_text(stripped)

        # 1. Pure Numeric Check (a typographic minus U+2212 or en dash before a number is a sign)
        signed = re.sub(r"^[−–]\s?(?=\d)", "-", normalized)
        if _NUMERIC_RX.match(signed):
            return CellContentType.NUMERIC, signed, None

        # 2. Check for Mathematical Symbols & Relations
        has_symbols = any(sym in normalized for sym in _MATH_SYMBOLS) or any(c in normalized for c in "^_")
        has_relation = bool(_EQUATION_REL_RX.search(normalized))
        has_var_index = bool(re.search(r"\b[A-Za-z]+[0-9_]\b|\b[uv][0-9]\b|\bn[12]\b|\bRe_[a-z0-9]+\b", normalized))

        # Check word count
        words = normalized.split()
        word_count = len(words)

        if has_symbols or has_relation or has_var_index:
            # Distinguish pure FORMULA vs MIXED vs TEXT
            # If predominantly words with a single symbol (e.g. "Parameter theta description"), treat as TEXT with inline math
            if word_count > 4 and not has_relation:
                return CellContentType.TEXT, normalized, None

            # Check if MIXED (e.g. "Re_theta = 420" or "M = 2.54 cm" or "u2-decay &")
            has_digits = any(c.isdigit() for c in normalized)
            has_letters = any(c.isalpha() for c in normalized)

            # Format as LaTeX math
            math_latex = f"${normalized}$" if not normalized.startswith("$") else normalized

            if has_digits and has_letters and (word_count > 1 or has_relation):
                return CellContentType.MIXED, normalized, math_latex
            else:
                return CellContentType.FORMULA, normalized, math_latex

        # Default to TEXT
        return CellContentType.TEXT, normalized, None


# Characters that show a text extractor failed to decode a glyph: replacement char, private use, control chars,
# and docling-parse's ".00XX"-style glyph codes.
_UNDECODED_RX = re.compile(r"[�-\x00-\x08\x0b\x0c\x0e-\x1f]|(?<![\d])\.00[0-9A-F]{2}\b")
_ALNUM_RX = re.compile(r"[^\W_]+")


def _undecoded(text: str) -> int:
    return len(_UNDECODED_RX.findall(text or ""))


def prefer_text_layer(cell_text: str, layer_text: str) -> bool:
    """Should a table cell use the PDF text layer read inside its box instead of the layout model's cell text?

    The text layer is what the PDF itself says it prints (its ToUnicode map), so it wins whenever it is clean and
    says the same words: the layout backend may decode a minus sign as U+FFFD or a bullet as the Symbol-font '∞'
    while the letters and digits agree. It also wins when the cell text is undecodable and the layer is clean and
    mostly agrees. It never wins when the layer is itself undecodable (custom-encoded fonts) or says other words
    (the cell box caught a neighbour)."""
    import difflib
    layer, cell = (layer_text or "").strip(), (cell_text or "").strip()
    if not layer or _undecoded(layer):
        return False
    if not cell:
        return True
    a, b = _ALNUM_RX.findall(cell.lower()), _ALNUM_RX.findall(layer.lower())
    similarity = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if (a or b) else 1.0
    if similarity >= 0.9 and layer != cell:
        return True
    return bool(_undecoded(cell)) and similarity >= 0.6


def _to_top_left(bbox: Any, page: Any) -> list[float] | None:
    """Docling bbox to fitz top-left page coordinates (None when it cannot be read)."""
    try:
        l, t, r, b = float(bbox.l), float(bbox.t), float(bbox.r), float(bbox.b)
    except (AttributeError, TypeError, ValueError):
        return None
    if "BOTTOM" in str(getattr(bbox, "coord_origin", "")).upper() and page is not None:
        height = float(page.rect.height)
        t, b = height - t, height - b
    return [min(l, r), min(t, b), max(l, r), max(t, b)]


# Undecoded cells that the text layer repairs completely: a signed number, or a bulleted line of words.
_SIMPLE_REPAIR_RX = re.compile(r"^(?:[-+−–±]?\s?\d[\d.,]*\s?%?|[•●▪]\s.*)$", re.DOTALL)


class TableDissector:
    """Dissects Docling or raw table structures into rich CanonicalTable representations."""

    def __init__(self):
        self.classifier = CellSemanticClassifier()

    @staticmethod
    def _layer_text(words: list[Any], box: list[float], tol: float = 1.0) -> str:
        """Words of the PDF text layer whose centre lies in ``box``, in the layer's own order."""
        inside = [w for w in words
                  if box[0] - tol <= (w[0] + w[2]) / 2 <= box[2] + tol and box[1] - tol <= (w[1] + w[3]) / 2 <= box[3] + tol]
        return " ".join(w[4] for w in inside)

    def dissect_docling_table(
        self,
        table_item: Any,
        page: fitz.Page | None = None,
        caption: str | None = None,
        use_text_layer: bool = True,
    ) -> CanonicalTable:
        """Convert a Docling TableItem into a CanonicalTable with cell-level classifications. With a ``page`` that
        has a text layer (digital, not OCR), each cell's text is cross-checked against the layer inside the cell box
        (see ``prefer_text_layer``)."""
        data = getattr(table_item, "data", None)
        if not data:
            return CanonicalTable(bbox=[0.0, 0.0, 0.0, 0.0], num_rows=0, num_cols=0)

        num_rows = getattr(data, "num_rows", 0)
        num_cols = getattr(data, "num_cols", 0)
        table_cells = getattr(data, "table_cells", [])

        prov = getattr(table_item, "prov", [])
        tbl_bbox = [0.0, 0.0, 0.0, 0.0]
        if prov and hasattr(prov[0], "bbox"):
            b = prov[0].bbox
            tbl_bbox = [float(b.l), float(b.t), float(b.r), float(b.b)]

        canonical_cells: list[CanonicalTableCell] = []
        words: list[Any] = []
        if page is not None and use_text_layer and not getattr(page, "rotation", 0):  # rotated: boxes not aligned
            try:
                words = page.get_text("words")
            except Exception:
                words = []
        self.last_text_layer_cells = 0
        self.last_unrepaired_cells = 0    # undecodable cells the text layer did not simply repair

        for cell in table_cells:
            r_idx = getattr(cell, "start_row_offset_idx", 0)
            c_idx = getattr(cell, "start_col_offset_idx", 0)
            r_span = getattr(cell, "row_span", 1)
            c_span = getattr(cell, "col_span", 1)
            raw_text = getattr(cell, "text", "") or ""
            is_header = bool(getattr(cell, "column_header", False) or getattr(cell, "row_header", False))

            c_bbox = [0.0, 0.0, 0.0, 0.0]
            was_undecoded, repaired = bool(_undecoded(raw_text)), False
            if hasattr(cell, "bbox") and cell.bbox:
                c_bbox = _to_top_left(cell.bbox, page) or c_bbox
                if words and c_bbox[2] > c_bbox[0]:
                    layer = self._layer_text(words, c_bbox)
                    if prefer_text_layer(raw_text, layer):
                        raw_text = layer
                        self.last_text_layer_cells += 1
                        repaired = bool(_SIMPLE_REPAIR_RX.match(layer.strip()))
            if was_undecoded and not repaired:
                # a mangled formula stays suspect even if the layer text is printable, so the table can still be
                # re-read from its image
                self.last_unrepaired_cells += 1

            # Classify Cell Content
            content_type, norm_text, math_latex = self.classifier.classify_cell(raw_text)

            canonical_cells.append(
                CanonicalTableCell(
                    row_idx=r_idx,
                    col_idx=c_idx,
                    row_span=r_span,
                    col_span=c_span,
                    raw_text=raw_text,
                    normalized_text=norm_text,
                    content_type=content_type,
                    math_latex=math_latex,
                    bbox=c_bbox,
                    is_header=is_header,
                )
            )

        return CanonicalTable(
            bbox=tbl_bbox,
            num_rows=num_rows,
            num_cols=num_cols,
            cells=canonical_cells,
            caption=caption,
        )

    def dissect_raw_grid(
        self,
        grid: list[list[str]],
        bbox: list[float] | None = None,
        caption: str | None = None,
    ) -> CanonicalTable:
        """Build CanonicalTable from a 2D string grid (e.g. from PyMuPDF find_tables)."""
        num_rows = len(grid)
        num_cols = max((len(row) for row in grid), default=0)
        canonical_cells: list[CanonicalTableCell] = []

        for r_idx, row in enumerate(grid):
            for c_idx, raw_text in enumerate(row):
                content_type, norm_text, math_latex = self.classifier.classify_cell(raw_text)
                canonical_cells.append(
                    CanonicalTableCell(
                        row_idx=r_idx,
                        col_idx=c_idx,
                        row_span=1,
                        col_span=1,
                        raw_text=raw_text,
                        normalized_text=norm_text,
                        content_type=content_type,
                        math_latex=math_latex,
                        is_header=(r_idx == 0),
                    )
                )

        return CanonicalTable(
            bbox=bbox or [0.0, 0.0, 0.0, 0.0],
            num_rows=num_rows,
            num_cols=num_cols,
            cells=canonical_cells,
            caption=caption,
        )
