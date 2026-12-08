"""router.py — Query routing for multi-track scientific retrieval.

Classifies a query into the tracks it most likely needs ('text', 'table', 'figure', 'equation'), notes explicit
references (Eq. 3, Fig. 2, section 4) and turns that into per-chunk score multipliers (``chunk_boost``) that the
engine applies to fused scores when ``RAGConfig.query_routing`` is on. Rules are domain-neutral; a domain pack
may add terms through ``QueryRouter(extra_equation_terms=...)``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class QueryRoute:
    """Routing decision for an incoming query."""
    primary_tracks: list[str] = field(default_factory=lambda: ["text", "equation"])
    is_structural_or_citation: bool = False
    section_scoped: str | None = None
    target_equation_ref: str | None = None
    target_figure_ref: str | None = None
    target_table_ref: str | None = None
    # Neutral by default: a plain question must not push tables or figures down, only an explicit cue boosts.
    track_weights: dict[str, float] = field(default_factory=lambda: {
        "text": 1.0,
        "equation": 1.0,
        "table": 1.0,
        "figure": 1.0,
    })


# Fast heuristic pattern matching. Words such as "values", "distribution" or "correlation" are deliberately absent:
# they occur in ordinary questions; a domain pack can add equation terms.
_FIGURE_KEYWORDS = re.compile(r"\b(?:plot(?:s|ted)?|figures?|figs?\.|curves?|graph|contours?)", re.I)
_TABLE_KEYWORDS = re.compile(r"\b(?:tables?|tabular|tabulated|constants|list of values)\b", re.I)
_EQUATION_KEYWORDS = re.compile(r"\b(?:equations?|formulae?|power law|exponent|decay law|expression for)\b", re.I)
_CITATION_KEYWORDS = re.compile(r"\b(who cites|citing|references|cited by|bibliography|prior work of|papers referencing)\b", re.I)
# A reference label: 3, 3.6, 4a, or an appendix label such as A.1 / B2.
_LABEL = r"((?:[A-Z]\.?)?[0-9]+(?:\.[0-9]+)*[a-z]?)"
_SECTION_KEYWORDS = re.compile(r"(?:\bsec(?:tions?\b|t?\.)|\u00a7)\s*([0-9]+(?:\.[0-9]+)*)", re.I)
_SPECIFIC_EQ_RX = re.compile(r"\b(?:eqs?\.|eqns?\.?|eq\b|equations?\b|formula\b)\s*\(?\s*" + _LABEL + r"(?![A-Za-z0-9])", re.I)
_SPECIFIC_FIG_RX = re.compile(r"\b(?:figs?\.|figs?\b|figures?\b)\s*\(?\s*" + _LABEL + r"(?![A-Za-z0-9])", re.I)
_SPECIFIC_TAB_RX = re.compile(r"\b(?:tables?\b|tab\.)\s*\(?\s*((?:[A-Z]\.?)?[0-9]+(?:\.[0-9]+)*[a-z]?|[IVX]+)(?![A-Za-z0-9])", re.I)
_REF_NUMBER_RX = re.compile(r"((?:\b[A-Z]\.?)?[0-9]+(?:\.[0-9]+)*[a-z]?|\b[IVX]+\b)(?![A-Za-z0-9])", re.I)


class QueryRouter:
    """Lightweight rule-based and intent-driven query router."""

    def __init__(self, extra_equation_terms: Sequence[str] = ()):
        terms = [re.escape(t) for t in extra_equation_terms if t]
        self._extra_eq = re.compile(r"(" + "|".join(terms) + r")", re.I) if terms else None

    def route_query(self, query: str) -> QueryRoute:
        q = query.strip()
        route = QueryRoute()
        tracks = set()

        # Check citation / structure queries
        if _CITATION_KEYWORDS.search(q):
            route.is_structural_or_citation = True
            tracks.add("graph")

        # Check section scoping
        sec_m = _SECTION_KEYWORDS.search(q)
        if sec_m:
            route.section_scoped = sec_m.group(1)
            route.is_structural_or_citation = True

        # Check specific equation ref
        eq_m = _SPECIFIC_EQ_RX.search(q)
        if eq_m:
            route.target_equation_ref = eq_m.group(1)
            tracks.add("equation")

        # Check specific figure ref
        fig_m = _SPECIFIC_FIG_RX.search(q)
        if fig_m:
            route.target_figure_ref = fig_m.group(1)
            tracks.add("figure")

        tab_m = _SPECIFIC_TAB_RX.search(q)
        if tab_m:
            route.target_table_ref = tab_m.group(1)
            tracks.add("table")

        # Topic matches
        has_fig = bool(_FIGURE_KEYWORDS.search(q))
        has_tab = bool(_TABLE_KEYWORDS.search(q))
        has_eq = bool(_EQUATION_KEYWORDS.search(q)) or bool(self._extra_eq and self._extra_eq.search(q))

        if has_fig:
            tracks.add("figure")
            route.track_weights["figure"] = 1.2

        if has_tab:
            tracks.add("table")
            route.track_weights["table"] = 1.2

        if has_eq:
            tracks.add("equation")
            route.track_weights["equation"] = 1.2

        # Always include text as fallback baseline
        tracks.add("text")
        if not has_fig and not has_tab and not has_eq:
            tracks.add("equation")

        route.primary_tracks = sorted(list(tracks))
        return route


_TRACK_OF_ELEMENT = {"equation": "equation", "table": "table", "figure": "figure"}


def track_of(element_type: str) -> str:
    """Retrieval track of a chunk: equation, table, figure; everything else is text."""
    return _TRACK_OF_ELEMENT.get(element_type, "text")


def _number(ref: object) -> str | None:
    """The label of a stored reference: 'Eq. (A.1)' -> 'a.1', 'Table II' -> 'ii'."""
    text = re.sub(r"^\s*(?:equation|eqn?|figure|fig|table|tab)\b\.?", "", str(ref or ""), flags=re.I)
    m = _REF_NUMBER_RX.search(text)
    return m.group(1).lower() if m else None


def chunk_boost(route: QueryRoute, chunk: object) -> float:
    """Score multiplier for one chunk under a route: track weight, cited Eq./Fig./Table label, scoped section."""
    meta = getattr(chunk, "metadata", None) or {}
    element_type = getattr(chunk, "element_type", "paragraph")
    ref = meta.get("table_ref") or meta.get("figure_ref")
    # Some sources (QASPER) store tables as figure chunks labelled 'Table N'; the label decides what they are.
    is_table = element_type == "table" or (element_type == "figure" and str(ref or "").lstrip().lower().startswith("tab"))
    track = "table" if is_table else track_of(element_type)
    weight = route.track_weights.get(track, 1.0)
    if route.target_equation_ref and element_type == "equation":
        if _number(meta.get("equation_ref")) == route.target_equation_ref.lower():
            weight *= 2.0
    if route.target_table_ref and is_table:
        if _number(ref) == route.target_table_ref.lower():
            weight *= 2.0
    if route.target_figure_ref and element_type == "figure" and not is_table:
        if _number(meta.get("figure_ref")) == route.target_figure_ref.lower():
            weight *= 2.0
    if route.section_scoped:
        section = str(getattr(chunk, "section_path", "") or "").split(">")[-1].strip()
        if re.match(rf"^\s*{re.escape(route.section_scoped)}(?:[.\s:]|$)", section):
            weight *= 1.5
    return weight
