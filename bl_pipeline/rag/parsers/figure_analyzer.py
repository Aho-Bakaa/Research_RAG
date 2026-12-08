"""figure_analyzer.py — Scientific figure classifier, plot analyzer, and VLM dispatcher (backend in vision.py).

Classifies scientific figures (PLOT, SCHEMATIC, FLOWCHART, PHOTOGRAPH, DIAGRAM, etc.),
associates spatially adjacent captions, extracts approximate trends for plots (x-axis, y-axis, units),
and provides a pluggable VisionBackend interface.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from bl_pipeline.rag.parsers.vision import VisionBackend
from bl_pipeline.rag.schema import CanonicalFigure, FigureType, PlotMetadata

# Caption keywords indicating plot vs schematic vs photo
_PLOT_RX = re.compile(
    r"\b(?:vs\.?|versus|profiles?|distributions?|variations?|dependence|effect of|decay of|curves?|measured|"
    r"calculated|computed|predicted|function of|comparison|compared|contours?|histograms?|spectr(?:um|a)|"
    r"evolution|history|coefficient|correlation|results?|plots?|graphs?)\b",
    re.IGNORECASE,
)
# "model" is deliberately absent: in modelling papers it names the turbulence model of a plotted result.
_SCHEMATIC_RX = re.compile(
    r"\b(?:schematic|setup|set-up|layout|apparatus|test section|geometry|grid(?!-)|mesh|wind tunnel|diagram|sketch|"
    r"configuration|domain)\b",
    re.IGNORECASE,
)
_FLOWCHART_RX = re.compile(
    r"\b(?:flowchart|workflow|algorithm|decision tree|process flow|block diagram)\b",
    re.IGNORECASE,
)
_PHOTO_RX = re.compile(
    r"\b(?:photograph|visualization|schlieren|shadowgraph|smoke|oil flow|particle image|piv)\b",
    re.IGNORECASE,
)

# Figure identifier: "Fig. 3", "Figure 3a", "FIG. 3:", "Fig 3 |", appendix/supplement "Figure A.1", "Fig. S2"
FIG_NUMBER = r"(?:[A-Z]\.?\s?)?[0-9]+[a-z]?"
_FIG_REF_RX = re.compile(r"^Fig(?:ure|s)?\.?\s*(" + FIG_NUMBER + r")(?:[:.|\s–—-]+(.*)|$)",
                         re.IGNORECASE | re.DOTALL)

# What a vision description says the image is. Used to correct the caption-based type once the image was seen.
_DESC_PLOT_RX = re.compile(r"\b(?:plot|graph|chart|histogram|axis|axes|curves?|contour|scatter|isolines?|colou?r ?map"
                           r"|colou?r bar|spectr(?:um|a)|profiles?)\b", re.IGNORECASE)
_DESC_FLOW_RX = re.compile(r"\b(?:flowchart|flow chart|block diagram|workflow|pipeline|architecture)\b", re.IGNORECASE)
_DESC_SCHEMATIC_RX = re.compile(r"\b(?:schematic|sketch|apparatus|set-?up|test section|geometry|mesh|grid|"
                                r"illustration|drawing|network|graph of nodes|nodes)\b", re.IGNORECASE)
_DESC_NETWORK_RX = re.compile(r"\b(?:directed graph|undirected graph|nodes?|vertices|edges connecting|tree diagram|"
                              r"network diagram)\b", re.IGNORECASE)
_DESC_PHOTO_RX = re.compile(r"\b(?:photograph|photo|image of|visuali[sz]ation|schlieren|shadowgraph|smoke)\b",
                            re.IGNORECASE)
_DESC_KIND_RX = re.compile(r"^\W*(?:this|the)\s+(?:figure|image)\s+(?:is|shows|displays|presents|contains|depicts)"
                           r"\s+(?:an?\s+)?([\w\s,-]{0,60}?)(?:\s+(?:of|showing|that|which|with|displaying)\b|[.,;])",
                           re.IGNORECASE)


class FigureAnalyzer:
    """Analyzes scientific figures, classifies figure types, and extracts plot metadata."""

    def __init__(self, vision_backend: VisionBackend | None = None):
        self.vision_backend = vision_backend or VisionBackend()

    def parse_caption_reference(self, caption_text: str) -> tuple[str | None, str]:
        """Separate figure reference (e.g. 'Fig. 1') from the description."""
        stripped = (caption_text or "").strip()
        m = _FIG_REF_RX.match(stripped)
        if m:
            number = re.sub(r"\s+", "", m.group(1))
            return f"Fig. {number}", (m.group(2) or "").strip()
        return None, stripped

    def classify_figure_type(self, caption_text: str, is_vector_likely: bool = False) -> FigureType:
        """Figure type from the caption's words. The most specific evidence wins: a caption that names a flowchart,
        a photograph or a schematic is that, even if it also says "distribution" or "measured"; plot words come next.
        ``is_vector_likely`` is a PAGE-level hint (vector drawings somewhere on the page), so it only breaks a tie when
        the caption says nothing; it never overrides the caption."""
        text = (caption_text or "").lower()
        if not text.strip():
            return FigureType.PLOT if is_vector_likely else FigureType.OTHER
        if _FLOWCHART_RX.search(text):
            return FigureType.FLOWCHART
        if _PHOTO_RX.search(text):
            return FigureType.PHOTOGRAPH
        plot = bool(_PLOT_RX.search(text))
        schematic = bool(_SCHEMATIC_RX.search(text))
        if plot and not schematic:
            return FigureType.PLOT
        if schematic and not plot:
            return FigureType.SCHEMATIC
        if plot and schematic:   # e.g. "velocity profiles measured in the test section": data plotted, so a plot
            return FigureType.PLOT
        return FigureType.PLOT if is_vector_likely else FigureType.DIAGRAM

    @staticmethod
    def type_from_description(description: str | None) -> FigureType | None:
        """Figure type stated by a vision description of the image (None when it does not say). The description
        has seen the pixels, so the router prefers it to the caption-based guess."""
        text = (description or "").strip()
        if not text:
            return None
        head = _DESC_KIND_RX.match(text)
        rules = ((_DESC_FLOW_RX, FigureType.FLOWCHART), (_DESC_NETWORK_RX, FigureType.DIAGRAM),
                 (_DESC_PHOTO_RX, FigureType.PHOTOGRAPH), (_DESC_PLOT_RX, FigureType.PLOT),
                 (_DESC_SCHEMATIC_RX, FigureType.SCHEMATIC))
        # the opening "This figure is a <kind>" is the most direct statement; otherwise the first sentence
        for scope in ([head.group(1)] if head else []) + [re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0][:300]]:
            for rx, kind in rules:
                if rx.search(scope):
                    return kind
        return None

    def extract_plot_metadata_from_caption(self, caption_text: str) -> PlotMetadata:
        """Axes and units the caption states ("Cf vs Re_x", "(m/s)"). Trends are NOT guessed from caption words:
        "we increase the number of runs" says nothing about the curves, so ``approximate_trends`` stays empty and
        only a vision description of the image may describe trends."""
        meta = PlotMetadata()
        text = caption_text.strip()

        # Check for 'Y vs X' pattern
        vs_match = re.search(r"([A-Za-z0-9_\-\s]+)\s+(?:vs\.?|versus)\s+([A-Za-z0-9_\-\s\(\)]+)", text, re.IGNORECASE)
        if vs_match:
            meta.y_axis = vs_match.group(1).strip()
            meta.x_axis = vs_match.group(2).strip()

        # Check for units in parentheses (e.g. [cm], (m/s), (deg))
        units_match = re.findall(r"[\(\[]([a-zA-Z0-9_\-/\s%°]+)[\)\]]", text)
        if units_match:
            meta.units = ", ".join(units_match)

        meta.approximate_trends = []
        return meta

    def add_vision_description(self, figure: CanonicalFigure, image_crop_path: str | Path | None,
                               caption_text: str = "") -> bool:
        """Ask the vision backend about a crop and store the (control-character-free) answer on ``figure``.
        Returns True when a description was stored. Safe to call later than ``analyze_figure`` so a caller can
        spend a vision budget by priority."""
        if not image_crop_path or not self.vision_backend or not self.vision_backend.enabled:
            return False
        description = self.vision_backend.describe_figure(image_crop_path, caption_text)
        if description:
            figure.vlm_description = description
        return bool(description)

    def analyze_figure(
        self,
        bbox: list[float],
        caption_text: str = "",
        image_crop_path: str | None = None,
        is_vector_likely: bool = False,
    ) -> CanonicalFigure:
        """Build CanonicalFigure with typed classification and approximate plot metadata."""
        fig_ref, clean_caption = self.parse_caption_reference(caption_text)
        fig_type = self.classify_figure_type(caption_text, is_vector_likely=is_vector_likely)

        plot_meta = None
        if fig_type == FigureType.PLOT:
            plot_meta = self.extract_plot_metadata_from_caption(caption_text)

        # Optional VLM description of the cropped image (Branch D)
        vlm_desc = None
        if image_crop_path and self.vision_backend and self.vision_backend.enabled:
            vlm_desc = self.vision_backend.describe_figure(image_crop_path, caption_text)

        return CanonicalFigure(
            figure_type=fig_type,
            bbox=bbox,
            caption=caption_text if caption_text else None,
            image_crop_path=image_crop_path,
            plot_metadata=plot_meta,
            vlm_description=vlm_desc,
        )
