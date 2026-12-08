"""triage.py — Stage 0 Document and Page Triage Engine.

Evaluates continuous physical and structural page evidence:
- Character density & digital text layer quality
- Raster image coverage & estimated DPI
- Vector graphics path complexity & spatial clustering
Yields PageTriageResult with continuous confidence scores across DIGITAL, HYBRID, and SCANNED modes.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

try:
    import fitz
except ImportError:
    fitz = None  # type: ignore

from bl_pipeline.rag.schema import PageMode, PageTriageResult


def _union_area(rects: list[tuple[float, float, float, float]]) -> float:
    """Area of the union of axis-aligned rectangles (coordinate compression; the lists are tiny)."""
    rects = [r for r in rects if r[2] > r[0] and r[3] > r[1]]
    if not rects:
        return 0.0
    xs = sorted({v for r in rects for v in (r[0], r[2])})
    total = 0.0
    for x0, x1 in zip(xs, xs[1:]):
        spans = sorted((r[1], r[3]) for r in rects if r[0] <= x0 and r[2] >= x1)
        covered, end = 0.0, None
        for y0, y1 in spans:
            if end is None or y0 > end:
                covered += y1 - y0
                end = y1
            elif y1 > end:
                covered += y1 - end
                end = y1
        total += covered * (x1 - x0)
    return total


class DocumentTriageEngine:
    """Stage 0 Document & Page Triage Engine evaluating multi-modal evidence."""

    def __init__(
        self,
        digital_density_threshold: float = 1.5,
        scanned_density_threshold: float = 0.4,
        high_image_coverage_threshold: float = 0.55,
        min_text_layer_chars: int = 20,
    ):
        self.min_text_layer_chars = min_text_layer_chars
        self.digital_density_threshold = digital_density_threshold
        self.scanned_density_threshold = scanned_density_threshold
        self.high_image_coverage_threshold = high_image_coverage_threshold

    def triage_page(self, page: fitz.Page, page_num: int = 1) -> PageTriageResult:
        """Inspect a single PDF page and compute continuous evidence and classification."""
        rect = page.rect
        page_area = max(rect.width * rect.height, 1.0)
        area_kpt2 = page_area / 1000.0  # normalized per 1,000 pt^2

        # 1. Digital Text Analysis
        text = page.get_text()
        char_count = len(text.strip())
        text_density = round(char_count / max(area_kpt2, 0.1), 2)

        # Text layer quality: printable ratio and non-replacement characters
        if char_count > 0:
            printable_count = sum(1 for c in text if c.isprintable() and ord(c) >= 32 and ord(c) != 0xFFFD)
            printable_ratio = printable_count / char_count
            unique_chars = len(set(text))
            # Entropy approximation
            char_entropy = math.log2(max(unique_chars, 2)) / 8.0  # ~0.0 to 1.0
            text_layer_quality = round(min(1.0, printable_ratio * 0.7 + min(1.0, char_entropy) * 0.3), 3)
        else:
            text_layer_quality = 0.0

        # 2. Raster Image Coverage & Resolution
        image_infos = page.get_image_info()
        image_boxes: list[tuple[float, float, float, float]] = []
        max_dpi = 72.0

        for img in image_infos:
            b = img.get("bbox", [0.0, 0.0, 0.0, 0.0])
            clipped = (max(b[0], rect.x0), max(b[1], rect.y0), min(b[2], rect.x1), min(b[3], rect.y1))
            image_boxes.append(clipped)
            w_pt = max(b[2] - b[0], 1.0)

            # Estimate DPI if pixel width available
            px_w = img.get("width", 0)
            if px_w > 0:
                dpi = (px_w / w_pt) * 72.0
                if dpi > max_dpi:
                    max_dpi = dpi

        image_coverage = round(min(1.0, _union_area(image_boxes) / page_area), 3)
        raster_resolution_dpi = round(max_dpi, 1)

        # Where does the text sit? A searchable scan has its (OCR) words ON the page raster; a born-digital page
        # with a figure image has its words beside the image. Only the first needs OCR.
        words = page.get_text("words") if image_boxes else []
        over_image = 0
        for w in words:
            cx, cy = (w[0] + w[2]) / 2.0, (w[1] + w[3]) / 2.0
            if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in image_boxes):
                over_image += 1
        words_over_image = over_image / len(words) if words else 0.0

        # 3. Vector Graphics Complexity
        drawings = page.get_drawings()
        vector_count = len(drawings)
        vector_density = round(vector_count / max(area_kpt2, 0.1), 2)

        # Classify vector drawings: font/border outlines vs. complex plots
        rect_like = sum(1 for d in drawings if len(d.get("items", [])) <= 4)
        curve_like = sum(1 for d in drawings if len(d.get("items", [])) > 4)
        is_plot_likely = (curve_like > 15) and (vector_density > 2.0)

        # 4. Continuous Classifier & Confidence Calculation
        # Digital score: high text density + high text quality - image coverage
        digital_score = (
            min(1.0, text_density / self.digital_density_threshold) * 0.50
            + text_layer_quality * 0.35
            + (1.0 - image_coverage) * 0.15
        )

        # Scanned score: low text density + high image coverage
        scanned_score = (
            max(0.0, 1.0 - text_density / max(self.scanned_density_threshold, 0.1)) * 0.50
            + image_coverage * 0.50
        )

        has_text_layer = char_count >= self.min_text_layer_chars
        raster_text = len(words) >= 5 and words_over_image >= 0.5 and image_coverage >= 0.30
        garbage_text = has_text_layer and text_layer_quality < 0.5 and image_coverage >= 0.30

        if not has_text_layer and image_coverage >= 0.30:
            page_mode = PageMode.SCANNED
            confidence = round(min(0.99, max(0.65, scanned_score)), 3)
        elif raster_text or garbage_text:
            # words printed on the raster (searchable scan) or an unusable text layer: OCR is needed
            if text_density >= self.scanned_density_threshold:
                page_mode = PageMode.HYBRID
                confidence = round(min(0.98, max(0.70, (digital_score + image_coverage) / 2.0)), 3)
            else:
                page_mode = PageMode.SCANNED
                confidence = round(min(0.99, max(0.65, scanned_score)), 3)
        elif text_density >= self.digital_density_threshold and image_coverage < self.high_image_coverage_threshold:
            page_mode = PageMode.DIGITAL
            confidence = round(min(0.99, max(0.65, digital_score)), 3)
        elif text_density >= self.scanned_density_threshold and image_coverage >= self.high_image_coverage_threshold:
            # a normal text layer beside a large figure image: born-digital page, no OCR
            page_mode = PageMode.DIGITAL
            confidence = round(min(0.95, max(0.65, digital_score)), 3)
        elif image_coverage >= 0.30:
            # sparse page (caption + figure): the little text there is real and not on the raster
            page_mode = PageMode.DIGITAL
            confidence = round(min(0.90, max(0.60, digital_score)), 3)
        else:
            # Edge case: sparse vector page or title cover
            page_mode = PageMode.DIGITAL
            confidence = 0.60

        return PageTriageResult(
            page_num=page_num,
            page_mode=page_mode,
            confidence=confidence,
            text_density=text_density,
            image_coverage=image_coverage,
            vector_density=vector_density,
            text_layer_quality=text_layer_quality,
            raster_resolution_dpi=raster_resolution_dpi,
            metadata={
                "char_count": char_count,
                "images_count": len(image_infos),
                "vector_drawings_count": vector_count,
                "vector_curve_paths": curve_like,
                "vector_rect_paths": rect_like,
                "words_over_image_share": round(words_over_image, 3),
                "is_vector_plot_likely": is_plot_likely,
                "digital_evidence_score": round(digital_score, 3),
                "scanned_evidence_score": round(scanned_score, 3),
            },
        )

    def triage_document(self, pdf_path: str | Path) -> list[PageTriageResult]:
        """Triage all pages in a document and compute overall document-level profile."""
        if fitz is None:
            raise ImportError("PyMuPDF is required for PDF parsing/rendering; install pymupdf")
        doc = fitz.open(pdf_path)
        try:
            results = []
            for i, page in enumerate(doc):
                results.append(self.triage_page(page, page_num=i + 1))
            return results
        finally:
            doc.close()
