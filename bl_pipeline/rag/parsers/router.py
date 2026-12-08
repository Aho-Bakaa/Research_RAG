"""router.py — ScientificDocumentRouter: the parsing stage of the RAG architecture.

Stage 0  Triage       per page: DIGITAL / HYBRID (searchable raster) / SCANNED, and whether OCR is needed.
Stage 1  Layout       Docling layout model (DocLayNet detector) finds typed boxes and reading order.
                      Pages that need OCR are converted with full-page OCR; digital pages without it.
Stage 2  Route        one branch per modality:
                        A paragraphs/headings  reflowed text, normalised, cross-checked against the PDF glyph layer
                        B equations            rule-based LaTeX from glyph geometry, neural text, vision transcription
                        C tables               2D grid, per-cell classification, caption pairing, vision fallback
                        D figures              300-dpi-class crop, caption pairing, vision description
                        E algorithms           code / pseudocode blocks
                        F noise                headers and footers kept but suppressed
Stage 3  Reconcile    margin sweep and unclaimed-text recovery so no text is silently dropped; vision jobs run by
                      priority inside the call budget; per-element confidence from measured agreement.
Stage 4  Certify      deterministic quality gates (including text coverage and the column-order violation rate); pages
                      that fail are re-parsed (OCR for digital pages, the embedded text layer for OCR'd hybrid pages)
                      and kept only if better.

``parse_pdf`` returns ``(elements, report)``; ``report['certified']`` says whether the document passed.
A router instance parses one document at a time (its per-parse state is reset by ``parse_pdf``); only the
Docling converter cache is shared and lock-protected.
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import logging
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

try:
    import fitz
except ImportError:  # pragma: no cover
    fitz = None  # type: ignore

from bl_pipeline.rag.parsers import float_captions
from bl_pipeline.rag.parsers.cell_dissector import TableDissector
from bl_pipeline.rag.parsers.figure_analyzer import FigureAnalyzer
from bl_pipeline.rag.parsers.formula_reconciler import FormulaReconciler, glyph_conservation_flags, rebuild_suspicion
from bl_pipeline.rag.parsers.quality_gates import ParsingQualityGatePipeline, ReadingOrderGate, TextCoverageGate
from bl_pipeline.rag.parsers.scientific_normalizer import (normalize_caption, normalize_scientific_text,
                                                           readable_equation_text)
from bl_pipeline.rag.parsers.triage import DocumentTriageEngine
from bl_pipeline.rag.parsers.vision import VisionBackend
from bl_pipeline.rag.schema import (
    ConfidenceVector,
    DocumentElement,
    ElementType,
    FigureType,
    PageMode,
    PageTriageResult,
)

log = logging.getLogger(__name__)

try:
    import docling  # noqa: F401
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption
    HAS_DOCLING = True
except ImportError:  # pragma: no cover
    HAS_DOCLING = False

_CAPTION_START = {'figure': re.compile(r'^\s*fig(?:ure|s)?\.?\s*((?:[A-Z]\.?\s?)?[0-9]+[a-z]?)\b', re.I),
                  'table': re.compile(r'^\s*table\s*((?:[A-Z]\.?\s?)?[0-9]+[a-z]?|[IVX]+)\b', re.I)}
# A whole text block that is a figure/table caption: label, number, then ':' '.' or '|' (so "Table 9 shows" is prose)
_CAPTION_LINE = re.compile(r'^\s*(?:fig(?:ure|s)?\.?|table)\s*(?:[A-Z]\.?\s?)?(?:[0-9]+[a-z]?|[IVX]+)\s*[:.|]\s+\S', re.I)
_GARBLE_CELL = re.compile(r'[\x00-\x08\x0b-\x1f�]|\.\d{4}|[A-Za-z][\$@#\^~\|\\<>][A-Za-z]')
_ALGO_START = re.compile(r'^(?:algorithm\s+\d+|procedure\s+\w+|input\s*:|output\s*:)', re.I)
_PSEUDO = re.compile(r'\b(?:step\s+1\s*:|while\s+.*\bdo\b|for\s+each\s+.*\bdo\b|repeat\s+until\b)', re.I)
_TABLE_PROMPT = ('Transcribe this table from a scientific paper as a GitHub Markdown table. Keep every row and '
                 'column; write symbols as LaTeX inside $...$. Output only the table.')
MAX_CAPTION_DISTANCE_PT = 150.0
_BODY_TYPES = ReadingOrderGate.BODY


@dataclass
class RouterConfig:
    ocr_mode: str = 'auto'            # 'auto' follows triage; 'never' / 'always' override it
    figure_dpi: int = 200
    equation_dpi: int = 250
    images_dir: Path | None = None    # figure/equation/table crops are written here; None disables crops (and vision)
    min_figure_pt: float = 40.0       # smaller pictures are logos/icons: kept, not described
    max_vision_calls: int | None = None   # network calls per parse_pdf; cache hits are free
    vision_equations: bool = True     # transcribe hard or unverifiable equations with the vision backend
    vision_tables: bool = True        # re-read garbled tables from an image
    auto_repair: bool = True          # re-parse failing pages (OCR for digital pages, text layer for OCR'd ones)
    min_pass_rate_pct: float = 90.0
    min_reading_order: float = 0.85
    max_reading_order_violation_rate: float = 0.05   # backward column steps / steps
    min_text_coverage: float = 0.97   # PDF text-layer words that reached the elements (digital pages)
    max_gap_anomaly_share: float = 0.05   # unexplained gaps per 100 elements


def text_agreement(a: str, b: str) -> float:
    """Similarity of two extractions of the same region, ignoring case and whitespace (0..1)."""
    x = re.sub(r'\s+', '', (a or '').lower())[:1500]
    y = re.sub(r'\s+', '', (b or '').lower())[:1500]
    if not x or not y:
        return 0.0
    return round(difflib.SequenceMatcher(None, x, y, autojunk=False).ratio(), 3)


# Words that commonly sit on either side of a real hyphen. A line-end hyphen between two of them is kept
# ("task-" / "specific" -> "task-specific"); any other line-end hyphen is a typesetter's break and is joined.
_COMPOUND_WORDS = frozenset((
    'left right top bottom task state data time wall free high low long short non self cross multi semi well real '
    'full half end one two three mean eddy flow grid mesh order first second third single double fine coarse large '
    'small open closed pre post anti sub co specific based dependent independent scale level layer point mode '
    'averaged induced driven stage body fixed type range shaped sized aware agnostic tuned trained dimensional speed '
    'rate plane fit off on up down out through art way wide coupled resolved varying integrated stream span box pass '
    'step loop less cost tail head tuning training to of by in').split())
_LINE_HYPHEN_RX = re.compile(r'([A-Za-z0-9]+)-[ \t]*\n\s*([^\W_][^\s]*)')


def _keep_hyphen(left: str, right: str) -> bool:
    """True when a hyphen between ``left`` (word before it) and ``right`` (word after it) is a real compound hyphen."""
    left_word = re.search(r'[A-Za-z]+$', left)
    right_word = re.match(r'[A-Za-z]+', right)
    return bool(right[:1].isdigit() or right[:1].isupper()                      # Navier-Stokes, k-2
                or not left_word or not right_word                                # k-epsilon written with a Greek letter
                or len(left_word.group(0)) <= 1 or len(right_word.group(0)) <= 1  # x-axis
                or (left_word.group(0).lower() in _COMPOUND_WORDS and right_word.group(0).lower() in _COMPOUND_WORDS))


def _join_line_hyphen(match: re.Match) -> str:
    left, right = match.group(1), match.group(2)
    return f'{left}-{right}' if _keep_hyphen(left, right) else f'{left}{right}'


_TRAILING_HYPHEN_RX = re.compile(r'([A-Za-z0-9]+)-$')
_LEADING_TOKEN_RX = re.compile(r'^([^\W_][^\s]*)\s*')


def join_split_word(previous: str, following: str) -> tuple[str, str]:
    """A word hyphenated across a column or page break ends one text piece and starts the next. Move the word's
    second half onto the first piece (dropping a typesetter's hyphen, keeping a real one); returns the new pair."""
    ends = _TRAILING_HYPHEN_RX.search(previous.rstrip())
    starts = _LEADING_TOKEN_RX.match(following.lstrip())
    if not ends or not starts:
        return previous, following
    left, token = ends.group(1), starts.group(1)
    joiner = '-' if _keep_hyphen(left, token) else ''
    head = previous.rstrip()
    return head[:len(head) - 1] + joiner + token, following.lstrip()[starts.end():]


def reflow(text: str) -> str:
    """Join hard-wrapped PDF lines: remove end-of-line hyphenation (keeping real compounds such as
    "task-specific") and single newlines."""
    text = _LINE_HYPHEN_RX.sub(_join_line_hyphen, text or '')
    return re.sub(r'\s*\n\s*', ' ', text).strip()


def _page_runs(modes: dict[int, bool]) -> list[tuple[int, int, bool]]:
    """Contiguous page ranges with the same OCR decision, as (first, last, use_ocr)."""
    runs: list[tuple[int, int, bool]] = []
    for page in sorted(modes):
        if runs and runs[-1][1] == page - 1 and runs[-1][2] == modes[page]:
            runs[-1] = (runs[-1][0], page, modes[page])
        else:
            runs.append((page, page, modes[page]))
    return runs


def _top_left_bbox(bbox: Any, page_height: float) -> list[float]:
    """Docling bbox (either origin) to top-left [x0, y0, x1, y1] in the page's VISUAL (rotated) space, clipped to
    the page. Use ``_text_layer_rect`` before asking PyMuPDF for text inside it."""
    origin = str(getattr(bbox, 'coord_origin', '')).upper()
    l, r = float(bbox.l), float(bbox.r)
    t, b = float(bbox.t), float(bbox.b)
    if 'TOPLEFT' in origin:
        y0, y1 = min(t, b), max(t, b)
    else:
        y0, y1 = page_height - max(t, b), page_height - min(t, b)
    return [round(l, 2), round(max(0.0, y0), 2), round(r, 2), round(min(page_height, y1), 2)]


def _text_layer_rect(page: Any, bbox: Any) -> Any:
    """A visual-space box as PyMuPDF text-extraction coordinates (which ignore the page's /Rotate)."""
    rect = fitz.Rect(bbox)
    if getattr(page, 'rotation', 0):
        rect = rect * page.derotation_matrix
        rect.normalize()
    return rect


def _visual_rect(page: Any, rect_like: Any) -> Any:
    """A rectangle in text-extraction coordinates as a visual-space rectangle (inverse of ``_text_layer_rect``)."""
    rect = fitz.Rect(rect_like)
    if getattr(page, 'rotation', 0):
        rect = rect * page.rotation_matrix
        rect.normalize()
    return rect


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _overlap_over_smaller(a: list[float], b: list[float]) -> float:
    """Intersection area over the smaller box's area (1.0 when one box sits inside the other)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return (ix * iy) / smaller if smaller > 0 else 0.0


def _overlap_share(a: list[float], b: list[float]) -> float:
    """Share of box ``a`` that lies inside box ``b``."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return (ix * iy) / area if area > 0 else 0.0


_DEDUP_TYPES = (ElementType.FIGURE.value, ElementType.EQUATION.value, ElementType.TABLE.value)
DUPLICATE_OVERLAP = 0.8


def _is_duplicate_region(element_type: str, page: int, bbox: list[float], elements: list[DocumentElement]) -> bool:
    """The layout model sometimes reports one region twice (picture + sub-picture, formula + its tag): a box that
    lies (>= 80%) inside an earlier box of the same type on the page is a duplicate."""
    if element_type not in _DEDUP_TYPES:
        return False
    return any(o.page == page and o.element_type == element_type and _overlap_over_smaller(o.bbox, bbox) >= DUPLICATE_OVERLAP
               for o in elements[-60:])


def _duplicates_existing(el: DocumentElement, elements: list[DocumentElement]) -> bool:
    return _is_duplicate_region(el.element_type, el.page, el.bbox, elements)


def _h_overlap(a: list[float], b: list[float]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0]))


def _union_box(boxes: list[list[float]]) -> list[float]:
    return [round(min(b[0] for b in boxes), 2), round(min(b[1] for b in boxes), 2),
            round(max(b[2] for b in boxes), 2), round(max(b[3] for b in boxes), 2)]


def _caption_key(text: str) -> str:
    """Comparison key of a caption: normalised, letters and digits only."""
    return re.sub(r'[\W_]+', '', normalize_caption(text).lower())


def _same_caption(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    shorter, longer = sorted((a, b), key=len)
    if len(shorter) >= 20 and shorter in longer:
        return True
    # the same caption read by two extractors: a dropped hyphen, a "10^6" vs "106", a ligature. Every digit must
    # agree, so "Fig. 6 ... CASE 0" never matches "Fig. 7 ... CASE 1".
    return (len(shorter) >= 20 and len(shorter) >= 0.85 * len(longer)
            and re.sub(r'\D', '', a) == re.sub(r'\D', '', b)
            and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.92)


# ---------------------------------------------------------------------------------------------------------------
# Headings: level from numbering, a real section path, and the bullets the layout model mislabels as headings
# ---------------------------------------------------------------------------------------------------------------
_NUM_HEADING = re.compile(r'^\s*(\d{1,2}(?:\.\d{1,2})*)[.)]?\s+\S')
_APPENDIX_NUM_HEADING = re.compile(r'^\s*([A-Z])\.(\d{1,2}(?:\.\d{1,2})*)\s+\S')
_ROMAN_HEADING = re.compile(r'^\s*([IVX]{1,5})\.\s+\S')
_LETTER_HEADING = re.compile(r'^\s*([A-Z])[.)]\s+\S')
_PAREN_HEADING = re.compile(r'^\s*(\d{1,2}|[a-z])\)\s+\S')
_APPENDIX_HEADING = re.compile(r'^\s*appendix\b', re.I)
_TOP_LEVEL_NAMES = re.compile(r'^\s*(?:abstract|introduction|conclusions?|references|bibliography|acknowledg\w+|'
                              r'nomenclature|notation|appendix\w*|summary|background|related work|discussion)\b', re.I)
_KEY_VALUE_LINE = re.compile(r'^[^:]{1,40}:\s*[-+]?\d[\d.,;\s/%x\-+eE]*[A-Za-z%]{0,4}\s*$')
_BULLET_START = re.compile(r'^\s*[•·▪◦‣\-*–—]\s+\S')


def looks_like_non_heading(text: str) -> bool:
    """True for text the layout model called a heading but that is a bullet, a "Batch size: 16, 32" setting line
    or a long sentence."""
    t = (text or '').strip()
    if not t:
        return True
    if _BULLET_START.match(t) or _KEY_VALUE_LINE.match(t):
        return True
    words = t.split()
    if len(words) > 25 or len(t) > 220:
        return True
    return len(words) > 12 and t[-1] in '.;,'


def heading_style(text: str) -> tuple[str, int | None]:
    """(style, level) read from a heading's numbering: 'num' (2.2.1 -> 3), 'roman' (II. -> 1), 'appendix_num'
    (A.1 -> 2), 'letter' (A. -> depends on the stack), 'paren' (1) -> depends), 'appendix', or 'plain'."""
    m = _APPENDIX_NUM_HEADING.match(text)
    if m:
        return 'appendix_num', 1 + len(m.group(2).split('.'))
    m = _NUM_HEADING.match(text)
    if m:
        return 'num', len(m.group(1).split('.'))
    if _ROMAN_HEADING.match(text):
        return 'roman', 1
    if _LETTER_HEADING.match(text):
        return 'letter', None
    if _PAREN_HEADING.match(text):
        return 'paren', None
    if _APPENDIX_HEADING.match(text):
        return 'appendix', 1
    return 'plain', None


def resolve_heading_level(text: str, stack: list[dict[str, Any]], docling_level: int | None,
                          font_size: float | None) -> tuple[int, str]:
    """Heading level and style. Numbering decides when present; otherwise Docling's level when informative (> 1),
    a known top-level name, and finally the font size against the open headings."""
    style, level = heading_style(text)
    if level is not None:
        return level, style
    if style == 'letter':
        roman_open = any(e['style'] == 'roman' for e in stack)
        sibling = stack[-1] if stack and stack[-1]['style'] == 'letter' else None
        if sibling:
            return sibling['level'], style
        return (stack[-1]['level'] + 1 if roman_open and stack else 1), style
    if style == 'paren':
        return (stack[-1]['level'] + 1 if stack else 1), style
    if docling_level is not None and docling_level > 1:
        return int(docling_level), style
    if _TOP_LEVEL_NAMES.match(text):
        return 1, style
    if font_size:
        open_sizes = [e for e in stack if e.get('size')]
        # headings printed smaller than this one cannot be its ancestors
        ancestors = [e for e in open_sizes if e['size'] >= font_size - 0.5]
        if not ancestors:
            return 1, style
        nearest = ancestors[-1]
        if abs(nearest['size'] - font_size) <= 0.5:
            return nearest['level'], style
        return nearest['level'] + 1, style
    return (stack[-1]['level'] if stack else 1), style


# Equation numbers: (7), (3.6), (A.1), (A1), (2a). Brackets only count when trailing inside the box.
_TAG_BODY = r'(?:[0-9]{1,3}(?:\.[0-9]{1,3})*|[A-Z]\.?[0-9]{1,3}(?:\.[0-9]{1,3})*)[a-z]?'
_TAG_PAREN_RX = re.compile(r'^\(\s*(' + _TAG_BODY + r')\s*\)$')
_TAG_TRAILING_RX = re.compile(r'(?:^|\s)\(\s*(' + _TAG_BODY + r')\s*\)\s*$')
_TAG_BRACKET_RX = re.compile(r'^\[\s*([0-9]{1,3})\s*\]$')
_PAGE_NUMBER_RX = re.compile(r'^\W*(?:page\s*)?(?:\d{1,4}|[ivxlc]{1,6})(?:\s*(?:of|/)\s*\d{1,4})?\W*$', re.I)
_LIGATURE_FOLD = str.maketrans({'ﬀ': 'ff', 'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬃ': 'ffi', 'ﬄ': 'ffl'})


def _markdown_grid(markdown: str) -> list[list[str]]:
    """Rows of a pipe table (separator rows dropped). Empty when the text is not a pipe table."""
    grid = []
    for line in (markdown or '').splitlines():
        line = line.strip()
        if not line.startswith('|'):
            continue
        cells = [c.strip() for c in line.strip('|').split('|')]
        if all(re.fullmatch(r':?-{2,}:?', c) for c in cells if c):
            continue
        grid.append(cells)
    return grid


def _band_key(text: str) -> str:
    text = re.sub(r'\s+', ' ', text.translate(_LIGATURE_FOLD).lower()).strip()
    return re.sub(r'\d+', '#', text)


@dataclass
class _VisionJob:
    """One deferred vision call: ``call`` asks the backend, ``apply`` patches the element with the answer."""
    priority: int        # 0 equations needing vision, 1 garbled tables, 2 figures
    rank: float          # order inside a priority (document order, or -garble share for tables)
    call: Callable[[], str | None]
    apply: Callable[[str | None], None]


@dataclass
class _PageContext:
    page: Any
    page_no: int
    height: float
    triage: PageTriageResult | None
    use_ocr: bool
    captions: dict[str, list[tuple[list[float], str]]] = field(default_factory=lambda: {'figure': [], 'table': []})
    consumed_captions: set[str] = field(default_factory=set)   # captions a figure/table holds
    plan: dict[tuple, list[tuple[list[float], str]]] = field(default_factory=dict)  # float box -> [(box, caption)]
    caption_boxes: list[tuple[list[float], str]] = field(default_factory=list)  # text-layer captions a float holds
    dropped_boxes: list[list[float]] = field(default_factory=list)  # boxes of elements dropped as duplicates
    two_column: bool | None = None


def _label_kind(label: str) -> str:
    if ('header' in label and 'section' not in label and 'title' not in label) or 'footer' in label:
        return 'noise'
    if 'section_header' in label or 'title' in label or label == 'heading':
        return 'heading'
    if 'formula' in label or 'equation' in label:
        return 'equation'
    if 'table' in label:
        return 'table'
    if 'picture' in label or 'figure' in label or 'chart' in label:
        return 'figure'
    if 'caption' in label:
        return 'caption'
    return 'text'


_KIND_TYPE = {'equation': ElementType.EQUATION.value, 'table': ElementType.TABLE.value,
              'figure': ElementType.FIGURE.value}
_MULTI_BOX_KINDS = ('heading', 'caption', 'text')


class ScientificDocumentRouter:
    """Master orchestrator: triage → layout → modality branches → reconcile → certify."""

    def __init__(self, vision_backend: VisionBackend | None = None, enable_tableformer_fast: bool = True,
                 config: RouterConfig | None = None):
        self.config = config or RouterConfig()
        self.vision = vision_backend or VisionBackend()
        self.triage_engine = DocumentTriageEngine()
        self.formula_reconciler = FormulaReconciler()
        self.table_dissector = TableDissector()
        self.figure_analyzer = FigureAnalyzer(vision_backend=self.vision)
        self.quality_gate = ParsingQualityGatePipeline()
        self.coverage_gate = TextCoverageGate()
        self._fast_tables = enable_tableformer_fast
        self._converters: dict[bool, Any] = {}
        self._converter_lock = threading.Lock()
        self._vision_base_calls = self.vision.calls
        self._reset_parse_state()

    def _reset_parse_state(self) -> None:
        self._jobs: list[_VisionJob] = []
        self._page_states: dict[int, dict[str, Any]] = {}
        self._resorted_pages: list[int] = []
        self._crop_errors: list[str] = []
        self._image_tag = ''
        self._band_repeats: set[str] = set()
        self._band_doc: Any = None
        self._vision_base_hits = self.vision.cache_hits
        self._vision_base_errors = len(self.vision.errors)

    @property
    def vision_calls(self) -> int:
        """Network vision calls since the last ``parse_pdf`` started (cache hits are not counted)."""
        return self.vision.calls - self._vision_base_calls

    @vision_calls.setter
    def vision_calls(self, value: int) -> None:
        self._vision_base_calls = self.vision.calls - int(value)

    # ------------------------------------------------------------------ Stage 1 plumbing
    def _converter(self, ocr: bool) -> Any:
        if not HAS_DOCLING:
            return None
        with self._converter_lock:
            if ocr not in self._converters:
                opts = PdfPipelineOptions()
                opts.do_ocr = ocr
                if ocr:
                    try:
                        opts.ocr_options.force_full_page_ocr = True
                    except Exception:  # pragma: no cover - option renamed in newer Docling
                        pass
                opts.do_table_structure = True
                opts.generate_page_images = False
                if self._fast_tables:
                    try:
                        opts.table_structure_options.mode = TableFormerMode.FAST
                    except Exception:  # pragma: no cover
                        pass
                self._converters[ocr] = DocumentConverter(
                    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
            return self._converters[ocr]

    def needs_ocr(self, triage: PageTriageResult) -> bool:
        if self.config.ocr_mode == 'always':
            return True
        if self.config.ocr_mode == 'never':
            return False
        return triage.page_mode in (PageMode.SCANNED, PageMode.HYBRID)

    def _vision_available(self) -> bool:
        """Crops can be sent to a vision backend (the call budget is enforced by the backend, cache hits are free)."""
        return self.vision.enabled and self.config.images_dir is not None

    def _crop(self, page: Any, bbox: list[float], dpi: int, name: str, pad: float = 3.0) -> Path | None:
        """Render a visual-space box to a PNG. A render error returns None (one bad crop must not kill the paper)."""
        if self.config.images_dir is None or fitz is None:
            return None
        try:
            rect = fitz.Rect(bbox)
            rect = fitz.Rect(max(0, rect.x0 - pad), max(0, rect.y0 - pad),
                             min(page.rect.width, rect.x1 + pad), min(page.rect.height, rect.y1 + pad))
            if rect.is_empty or rect.width < 4 or rect.height < 4:
                return None
            out = Path(self.config.images_dir)
            out.mkdir(parents=True, exist_ok=True)
            path = out / f'{name}{self._image_tag}.png'
            page.get_pixmap(clip=rect, dpi=dpi, alpha=False).save(str(path))
            return path
        except Exception as exc:
            self._crop_errors.append(f'{name}:{type(exc).__name__}')
            log.warning('crop %s failed: %s', name, exc)
            return None

    # ------------------------------------------------------------------ public API
    def parse_pdf(self, pdf_path: str | Path, paper_id: str | None = None) -> tuple[list[DocumentElement], dict[str, Any]]:
        if fitz is None:
            raise ImportError('PyMuPDF is required for PDF parsing/rendering; install pymupdf')
        pdf_path = Path(pdf_path)
        paper_id = paper_id or pdf_path.stem
        self._reset_parse_state()
        self._vision_base_calls = self.vision.calls
        self.vision.begin_budget(self.config.max_vision_calls)
        triage = {r.page_num: r for r in self.triage_engine.triage_document(pdf_path)}
        decisions = {p: self.needs_ocr(t) for p, t in triage.items()}
        doc = fitz.open(pdf_path)
        try:
            if HAS_DOCLING:
                elements = self._parse_runs(doc, pdf_path, paper_id, triage, _page_runs(decisions))
                self._run_vision_jobs()
            else:
                log.warning('Docling not available; using the PyMuPDF layout parser')
                from bl_pipeline.rag.parsers.layout_parser import LayoutAwareParser
                elements = LayoutAwareParser().parse_pdf(pdf_path, paper_id=paper_id)
            report = self._certify(elements, doc, decisions)
            report['repairs'] = []
            if not report['certified'] and self.config.auto_repair and HAS_DOCLING:
                elements, report = self._repair(doc, pdf_path, paper_id, triage, decisions, elements, report)
            report['page_modes'] = {p: t.page_mode.value for p, t in triage.items()}
            report['ocr_pages'] = sorted(p for p, v in decisions.items() if v)
            report['resorted_pages'] = sorted(set(self._resorted_pages))
            report['vision_calls'] = self.vision_calls
            report['vision_cache_hits'] = self.vision.cache_hits - self._vision_base_hits
            report['vision_errors'] = (list(self.vision.init_errors)
                                       + list(self.vision.errors[self._vision_base_errors:]))[-5:]
            report['crop_errors'] = list(self._crop_errors[-5:])
            report['paper_id'] = paper_id
            return elements, report
        finally:
            self.vision.begin_budget(None)
            doc.close()

    # ------------------------------------------------------------------ Stage 1-3
    def _fresh_state(self) -> dict[str, Any]:
        return {'section': 'Root', 'level': 0, 'fig_k': 0, 'stack': []}

    def _parse_runs(self, doc: Any, pdf_path: Path, paper_id: str, triage: dict[int, PageTriageResult],
                    runs: list[tuple[int, int, bool]], state: dict[str, Any] | None = None) -> list[DocumentElement]:
        elements: list[DocumentElement] = []
        state = state if state is not None else self._fresh_state()
        if self._band_doc is not doc:                      # running heads / footers repeat across pages
            self._band_repeats, self._band_doc = self._compute_band_repeats(doc), doc
        for first, last, use_ocr in runs:
            result = self._converter(use_ocr).convert(pdf_path, page_range=(first, last))
            docling_doc = result.document
            pages: dict[int, _PageContext] = {}
            for p in range(first, last + 1):
                page = doc[p - 1]
                pages[p] = _PageContext(page, p, page.rect.height, triage.get(p), use_ocr)
            self._collect_captions(docling_doc, pages)
            self._plan_floats(docling_doc, pages)
            run_start = len(elements)
            last_of_item: dict[int, DocumentElement] = {}
            for item, level in docling_doc.iterate_items():
                label = str(getattr(item, 'label', '')).lower()
                kind = _label_kind(label)
                for ctx, bbox, boxes, neural, continuation in self._item_clusters(item, kind, pages, first):
                    if ctx.page_no not in self._page_states:
                        self._page_states[ctx.page_no] = copy.deepcopy(state)
                    element_type = _KIND_TYPE.get(kind)
                    if element_type and _is_duplicate_region(element_type, ctx.page_no, bbox, elements):
                        ctx.dropped_boxes.append(bbox)      # before any crop or vision call, and no fig_k bump
                        continue
                    for el in self._route_item(item, level, docling_doc, ctx, bbox, paper_id, state, len(elements),
                                               boxes=boxes, neural=neural, continuation=continuation, kind=kind):
                        if _duplicates_existing(el, elements):
                            ctx.dropped_boxes.append(el.bbox)
                            continue
                        self._tag_section(el, paper_id, state)
                        if len(boxes) > 1:
                            el.metadata['prov_boxes'] = boxes
                        if continuation:
                            el.metadata['continuation'] = True
                            earlier = last_of_item.get(id(item))
                            if earlier is not None and earlier.element_type == el.element_type == 'paragraph':
                                earlier.text, el.text = join_split_word(earlier.text, el.text)
                                if not el.text.strip():
                                    continue
                        last_of_item[id(item)] = el
                        el.reading_order = len(elements)
                        elements.append(el)
            self._drop_orphan_captions(elements, pages, run_start)
            if not use_ocr:
                self._recover_uncaptured_figures(elements, pages, paper_id, run_start, state)
                self._recover_text_tables(elements, pages, run_start)
            if use_ocr:
                self._resort_ocr_pages(elements, pages)
            self._margin_sweep(doc, elements, pages, paper_id, first, last)
            if not use_ocr:
                self._recover_unclaimed(doc, elements, pages, paper_id)
            self._place_floats(elements, pages)
        elements.sort(key=lambda e: e.page)               # stable: keeps reading order inside each page
        for k, el in enumerate(elements):
            el.reading_order = k
        return elements

    def _item_clusters(self, item: Any, kind: str, pages: dict[int, _PageContext], first: int
                       ) -> list[tuple[_PageContext, list[float], list[list[float]], str | None, bool]]:
        """Split an item's provenance into (page, union box, boxes, neural text, is_continuation) groups.

        The layout model merges text across columns and pages into one item with several provenance boxes. Boxes on
        the same page that share a column are one group (union box); boxes in another column or on another page
        are separate groups, so each part is clipped to its own box and nothing is dropped. Non-text kinds use only
        their first box."""
        prov = getattr(item, 'prov', None) or []
        full_text = (getattr(item, 'text', '') or '').strip()
        if not prov:
            ctx = pages.get(first)
            return [(ctx, [0.0] * 4, [[0.0] * 4], full_text or None, False)] if ctx else []
        groups: list[dict[str, Any]] = []
        for pv in prov:
            ctx = pages.get(getattr(pv, 'page_no', None))
            if ctx is None or not hasattr(pv, 'bbox'):
                continue
            box = _top_left_bbox(pv.bbox, ctx.height)
            span = getattr(pv, 'charspan', None)
            target = None
            if kind in _MULTI_BOX_KINDS:
                for g in groups:
                    if g['ctx'] is ctx and _h_overlap(g['union'], box) >= 0.5 * min(
                            g['union'][2] - g['union'][0], box[2] - box[0]):
                        target = g
                        break
            if target is None:
                groups.append({'ctx': ctx, 'boxes': [box], 'union': box, 'spans': [span]})
            else:
                target['boxes'].append(box)
                target['spans'].append(span)
                target['union'] = _union_box(target['boxes'])
            if kind not in _MULTI_BOX_KINDS:
                break
        out = []
        for index, g in enumerate(groups):
            neural = full_text or None
            if len(groups) > 1:
                spans = g['spans']
                if all(isinstance(s, (tuple, list)) and len(s) == 2 and 0 <= s[0] < s[1] <= len(full_text) for s in spans):
                    neural = ' '.join(full_text[s[0]:s[1]].strip() for s in spans).strip() or None
                else:
                    neural = None
            out.append((g['ctx'], g['union'], g['boxes'], neural, index > 0))
        return out

    def _tag_section(self, el: DocumentElement, paper_id: str, state: dict[str, Any]) -> None:
        """Section linkage on every element: a stable id for its section and for the parent section."""
        stack = state.get('stack') or []
        path = state['section']

        def sid(text: str) -> str:
            return hashlib.sha1(f'{paper_id}|{text}'.encode('utf-8')).hexdigest()[:12]
        el.metadata.setdefault('section_id', sid(path))
        if len(stack) > 1:
            el.metadata.setdefault('parent_section_path', ' > '.join(e['text'] for e in stack[:-1]))
            el.metadata.setdefault('parent_section_id', sid(' > '.join(e['text'] for e in stack[:-1])))

    def _collect_captions(self, docling_doc: Any, pages: dict[int, _PageContext]) -> None:
        for item, _ in docling_doc.iterate_items():
            label = str(getattr(item, 'label', '')).lower()
            prov = getattr(item, 'prov', None) or []
            if not prov or prov[0].page_no not in pages:
                continue
            ctx = pages[prov[0].page_no]
            if 'caption' not in label:
                continue
            text = (getattr(item, 'text', '') or '').strip()
            box = _top_left_bbox(prov[0].bbox, ctx.height)
            if not ctx.use_ocr:    # same glyph-layer cross-check as figure/table captions (word gaps)
                layer = reflow(ctx.page.get_text('text', clip=_text_layer_rect(ctx.page, box)).strip())
                if layer and _same_caption(_caption_key(layer), _caption_key(text)):
                    text = layer
            text = normalize_caption(text)       # also restores OCR'd small-caps labels ("F'iGuRE 3")
            for kind, rx in _CAPTION_START.items():
                if rx.match(text):
                    ctx.captions[kind].append((box, text))

    @staticmethod
    def _float_key(kind: str, bbox: list[float]) -> tuple:
        return (kind, *(round(v, 1) for v in bbox))

    @staticmethod
    def _layer_blocks(page: Any) -> list[tuple[list[float], str]]:
        """Text blocks of the PDF text layer as (visual box, reflowed text); scans often carry one too."""
        out = []
        try:
            for block in page.get_text('blocks'):
                if len(block) > 6 and block[6] != 0:
                    continue
                if block[4].strip():
                    out.append((list(_visual_rect(page, block[:4])), reflow(block[4].strip())))
        except Exception:
            pass
        return out

    def _plan_floats(self, docling_doc: Any, pages: dict[int, _PageContext]) -> None:
        """Decide every figure's and table's caption before any element is built: all floats and all captions of a
        page are matched together (see ``float_captions``). A figure box nested in another is skipped, and a box that
        swallowed a second figure with its caption is cut in two."""
        floats: dict[tuple[int, str], list[tuple[list[float], Any]]] = {}
        for item, _ in docling_doc.iterate_items():
            kind = _label_kind(str(getattr(item, 'label', '')).lower())
            prov = getattr(item, 'prov', None) or []
            if kind in ('figure', 'table') and prov and prov[0].page_no in pages and hasattr(prov[0], 'bbox'):
                ctx = pages[prov[0].page_no]
                floats.setdefault((ctx.page_no, kind), []).append((_top_left_bbox(prov[0].bbox, ctx.height), item))
        for (page_no, kind), entries in floats.items():
            ctx = pages[page_no]
            nested = float_captions.nested_boxes([box for box, _ in entries]) if kind == 'figure' else set()
            kept = [entry for i, entry in enumerate(entries) if i not in nested]
            for i in nested:
                ctx.plan[self._float_key(kind, entries[i][0])] = []
            blocks = self._layer_blocks(ctx.page)
            captions = float_captions.page_captions(blocks, ctx.captions[kind], kind)
            matches = float_captions.assign([box for box, _ in kept], captions, kind, blocks)
            taken = {captions[j].number for j, _ in matches.values()}
            for index, (box, item) in enumerate(kept):
                fitted = box
                if index in matches:
                    chosen, fitted = captions[matches[index][0]], matches[index][1]
                    caption = chosen.text
                    if chosen.from_layer:
                        ctx.caption_boxes.append((chosen.box, caption))
                        ctx.dropped_boxes.append(chosen.box)     # the float holds these words: do not recover them
                else:                                            # unnumbered captions: only the model's link
                    caption = normalize_caption(self._held_caption(item, docling_doc, ctx))
                    number = float_captions.caption_number(caption, kind, strict=False)
                    if number in taken or _caption_key(caption) in ctx.consumed_captions:
                        caption = ''
                parts = (self._split_at_foreign_captions(ctx, fitted, caption, taken) if kind == 'figure'
                         else [(fitted, caption)])
                ctx.plan[self._float_key(kind, box)] = parts
                for _, part_caption in parts:
                    if part_caption:
                        ctx.consumed_captions.add(_caption_key(part_caption))

    def _drop_orphan_captions(self, elements: list[DocumentElement], pages: dict[int, _PageContext], start: int) -> None:
        """Caption elements whose text a figure or table already holds are duplicates: drop them (their boxes stay
        claimed so the recovery step does not re-emit the words)."""
        keep: list[DocumentElement] = []
        for el in elements[start:]:
            key = el.metadata.pop('_caption_key', None) if el.element_type == ElementType.CAPTION.value else None
            ctx = pages.get(el.page)
            if ctx is not None:
                if key is not None and any(_same_caption(key, h) for h in ctx.consumed_captions):
                    ctx.dropped_boxes.append(el.bbox)
                    continue
                if el.element_type in (ElementType.CAPTION.value, ElementType.PARAGRAPH.value):
                    words = _caption_key(el.text)
                    if words and any(_overlap_share(el.bbox, box) >= 0.8 and words in _caption_key(caption)
                                     for box, caption in ctx.caption_boxes):
                        ctx.dropped_boxes.append(el.bbox)
                        continue
            keep.append(el)
        elements[start:] = keep

    FIGURE_SEARCH_PT = 450.0   # how far above an orphan figure caption its drawing may start

    @staticmethod
    def _graphics_rects(page: Any) -> list[list[float]]:
        """Boxes of vector drawings and placed images on a page (top-left coordinates, unrotated pages only)."""
        rects = []
        try:
            for drawing in page.get_drawings():
                r = drawing.get('rect')
                if r is not None and (r.width > 0.5 or r.height > 0.5):
                    rects.append([r.x0, r.y0, r.x1, r.y1])
        except Exception:
            pass
        try:
            for info in page.get_image_info():
                rects.append(list(info['bbox']))
        except Exception:
            pass
        return rects

    def _recover_uncaptured_figures(self, elements: list[DocumentElement], pages: dict[int, _PageContext],
                                    paper_id: str, start: int, state: dict[str, Any]) -> None:
        """A figure caption with no figure: the layout model missed a vector-drawn figure (it sees no picture, only
        a caption). On digital pages the drawings and images directly above the caption are clustered into the
        figure's box, and a figure element (crop, type, vision description) replaces the caption element. Nothing is
        recovered when the cluster is small or would cover body text (the caption then stays a caption)."""
        index = start
        while index < len(elements):
            el = elements[index]
            ctx = pages.get(el.page)
            ref = el.metadata.get('figure_ref') if el.element_type == ElementType.CAPTION.value else None
            if not ref or ctx is None or ctx.use_ocr or getattr(ctx.page, 'rotation', 0):
                index += 1
                continue
            on_page = [o for o in elements if o.page == el.page and o is not el]
            box = self._figure_box_above(ctx, el.bbox, on_page)
            if box is not None and any(o.element_type == ElementType.FIGURE.value
                                       and (o.figure_ref == ref or _overlap_share(box, o.bbox) >= 0.5)
                                       for o in on_page):
                box = None
            if box is None:
                index += 1
                continue
            common = dict(paper_id=paper_id, page=el.page, bbox=box, section_path=el.section_path,
                          heading_level=el.heading_level)
            figure = self._figure_element(ctx, box, el.text, common, ctx.triage.confidence if ctx.triage else 0.9,
                                          paper_id, state)
            figure.metadata.update({k: v for k, v in el.metadata.items() if k.startswith(('section', 'parent_'))})
            figure.metadata['recovered_from_caption'] = True
            ctx.consumed_captions.add(_caption_key(el.text))
            elements[index] = figure
            index += 1

    def _figure_box_above(self, ctx: _PageContext, caption: list[float],
                          others: list[DocumentElement]) -> list[float] | None:
        width = ctx.page.rect.width
        lo, hi = caption[0] - 20, caption[2] + 20                    # the caption's column, with a margin
        candidates = [r for r in self._graphics_rects(ctx.page)
                      if r[3] <= caption[1] + 2 and r[1] >= caption[1] - self.FIGURE_SEARCH_PT
                      and min(r[2], hi) - max(r[0], lo) >= 0
                      and not ((r[3] - r[1]) < 2 and (r[2] - r[0]) > 0.8 * width)]   # page-wide rules
        if not candidates:
            return None
        # grow a cluster upwards from the drawing closest to the caption
        candidates.sort(key=lambda r: -r[3])
        box = list(candidates[0])
        if caption[1] - box[3] > 40:
            return None
        grown = True
        while grown:
            grown = False
            for r in candidates:
                near = r[1] <= box[3] + 25 and r[3] >= box[1] - 25 and r[0] <= box[2] + 25 and r[2] >= box[0] - 25
                if near and not (box[0] <= r[0] and box[1] <= r[1] and r[2] <= box[2] and r[3] <= box[3]):
                    box = [min(box[0], r[0]), min(box[1], r[1]), max(box[2], r[2]), max(box[3], r[3])]
                    grown = True
        if min(box[2] - box[0], box[3] - box[1]) < self.config.min_figure_pt:
            return None
        for other in others:     # never swallow body text or another float (short text may be a plot label)
            is_body = other.element_type == 'paragraph' and len(other.text) >= 150
            if is_body or other.element_type in ('heading', 'table', 'figure', 'equation'):
                cx, cy = (other.bbox[0] + other.bbox[2]) / 2, (other.bbox[1] + other.bbox[3]) / 2
                if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
                    return None
        return box

    def _recover_text_tables(self, elements: list[DocumentElement], pages: dict[int, _PageContext],
                             start: int) -> None:
        """A table caption with no table: listings of examples or prompts framed by rules are not grids to the layout
        model, so their text ends up as loose paragraphs. The framed text becomes one table element under that
        caption, and the loose elements it covers are dropped."""
        index = start
        while index < len(elements):
            el = elements[index]
            ctx = pages.get(el.page)
            ref = el.metadata.get('table_ref') if el.element_type == ElementType.CAPTION.value else None
            if not ref or ctx is None or ctx.use_ocr or getattr(ctx.page, 'rotation', 0):
                index += 1
                continue
            rules = [r for r in self._graphics_rects(ctx.page)
                     if r[3] - r[1] <= 1.5 and r[2] - r[0] >= 0.3 * ctx.page.rect.width]
            stop = min([o.bbox[1] for o in elements if o.page == el.page and o is not el and o.bbox[1] > el.bbox[3]
                        and (o.element_type in ('figure', 'table')
                             or o.element_type == 'caption' and ('table_ref' in o.metadata
                                                                 or 'figure_ref' in o.metadata))],
                       default=ctx.page.rect.height)
            region = float_captions.ruled_region(el.bbox, rules, stop)
            if region is None:
                index += 1
                continue
            lines = [normalize_scientific_text(line).strip()
                     for line in ctx.page.get_text('text', clip=fitz.Rect(region)).splitlines()]
            lines = [line for line in lines if line]
            if not lines:
                index += 1
                continue

            def covered(other: DocumentElement) -> bool:
                cx, cy = (other.bbox[0] + other.bbox[2]) / 2, (other.bbox[1] + other.bbox[3]) / 2
                return (other.page == el.page and other is not el and not other.suppressed
                        and other.element_type not in ('figure', 'table')
                        and region[0] - 2 <= cx <= region[2] + 2 and region[1] - 2 <= cy <= region[3] + 2)

            table = DocumentElement(
                element_type=ElementType.TABLE.value, text='\n'.join([el.text] + lines), caption=el.text,
                paper_id=el.paper_id, page=el.page, bbox=region, section_path=el.section_path,
                heading_level=el.heading_level,
                metadata={**{k: v for k, v in el.metadata.items() if k.startswith(('section', 'parent_'))},
                          'table_ref': ref, 'text_table': True, 'recovered_from_caption': True,
                          'num_rows': len(lines), 'num_cols': 1},
                confidence=ConfidenceVector(detection_confidence=0.8, extraction_confidence=0.95,
                                            structural_confidence=0.7))
            elements[index] = table
            ctx.consumed_captions.add(_caption_key(el.text))
            ctx.dropped_boxes.append(el.bbox)
            elements[start:] = [o for o in elements[start:] if o is table or not covered(o)]
            index = next(i for i in range(start, len(elements)) if elements[i] is table) + 1

    def _place_floats(self, elements: list[DocumentElement], pages: dict[int, _PageContext]) -> None:
        """Typesetters often write a page's figures and tables after its text, and the layout model keeps that order.
        A float listed after text printed below it (same column) is moved up to just before that text."""
        floats = (ElementType.FIGURE.value, ElementType.TABLE.value)
        for page_no in pages:
            movers = sorted((e for e in elements if e.page == page_no and not e.suppressed and e.element_type in floats),
                            key=lambda e: (e.bbox[1], e.bbox[0]))
            for mover in movers:
                position = next(i for i, e in enumerate(elements) if e is mover)
                for i in range(position):
                    other = elements[i]
                    if (other.page == page_no and not other.suppressed and other.element_type in _BODY_TYPES
                            and other.element_type not in floats and other.bbox[1] >= mover.bbox[3] - 3
                            and _h_overlap(other.bbox, mover.bbox)
                            > 0.3 * min(other.bbox[2] - other.bbox[0], mover.bbox[2] - mover.bbox[0])):
                        elements.insert(i, elements.pop(position))
                        self._adopt_section(mover, elements, i)
                        break

    # ------------------------------------------------------------------ routing
    def _route_item(self, item: Any, level: int, docling_doc: Any, ctx: _PageContext, bbox: list[float],
                    paper_id: str, state: dict[str, Any], n_before: int, boxes: list[list[float]] | None = None,
                    neural: str | None = None, continuation: bool = False, kind: str | None = None
                    ) -> list[DocumentElement]:
        label = str(getattr(item, 'label', '')).lower()
        kind = kind or _label_kind(label)
        boxes = boxes or [bbox]
        common = dict(paper_id=paper_id, page=ctx.page_no, bbox=bbox, section_path=state['section'],
                      heading_level=state['level'])
        page_conf = ctx.triage.confidence if ctx.triage else 0.9

        # F: noise
        if kind == 'noise':
            noise_kind = ElementType.PAGE_HEADER if 'header' in label else ElementType.PAGE_FOOTER
            text = reflow(ctx.page.get_text('text', clip=_text_layer_rect(ctx.page, bbox)))
            return [DocumentElement(element_type=noise_kind.value, text=text, suppressed=True,
                                    suppression_reason=noise_kind.value.upper(), heading_level=0,
                                    **{k: v for k, v in common.items() if k != 'heading_level'},
                                    confidence=ConfidenceVector(detection_confidence=page_conf))]

        # A: headings
        if kind == 'heading':
            text, agree = self._text(item, ctx, boxes, neural=neural)
            if not text:
                return []
            if not looks_like_non_heading(text) or 'title' in label:
                font_size = self._font_size(ctx.page, boxes)
                heading_level = self._enter_heading(state, text, label, item, font_size)
                common.update(section_path=state['section'], heading_level=heading_level)
                return [DocumentElement(element_type=ElementType.HEADING.value, text=text, **common,
                                        confidence=self._conf(page_conf, agree, 1.0))]
            return [DocumentElement(element_type=ElementType.PARAGRAPH.value, text=text, **common,
                                    metadata={'demoted_heading': True},
                                    confidence=self._conf(page_conf, agree, 0.9))]

        # B: equations
        if kind == 'equation':
            return self._equation(item, ctx, bbox, common, page_conf)

        # C: tables
        if kind == 'table':
            return self._table(item, docling_doc, ctx, bbox, common, page_conf)

        # D: figures
        if kind == 'figure':
            return self._figure(item, docling_doc, ctx, bbox, common, page_conf, paper_id, state)

        # captions are consumed by their figure/table; orphan ones are kept as caption elements unless a
        # figure/table turns out to hold the same text (decided once the page is complete)
        if kind == 'caption':
            text, agree = self._text(item, ctx, boxes, neural=neural)
            text = normalize_caption(text)
            if not text:
                return []
            return [self._caption_element(text, common, self._conf(page_conf, agree, 0.9))]

        # E: code / algorithms / pseudocode, else A: prose
        text, agree = self._text(item, ctx, boxes, keep_lines='code' in label, neural=neural)
        if not text:
            return []
        if 'code' in label or _ALGO_START.search(text) or _PSEUDO.search(text):
            etype = (ElementType.ALGORITHM if _ALGO_START.search(text) or 'algorithm' in text.lower()[:40]
                     else ElementType.PSEUDOCODE if (_PSEUDO.search(text) or 'code' not in label) else ElementType.CODE)
            return [DocumentElement(element_type=etype.value, text=text, **common,
                                    confidence=self._conf(page_conf, agree, 0.95))]
        if _CAPTION_LINE.match(text) and len(text) <= 600:
            # "Table 10: Example of ..." printed as plain text above a boxed text table: a caption, so the
            # "Table 10" references resolve and the orphan/duplicate logic sees it
            element = self._caption_element(text, common, self._conf(page_conf, agree, 0.9))
            element.metadata['retyped_from'] = 'paragraph'
            return [element]
        if 'footnote' in label:
            return [DocumentElement(element_type=ElementType.FOOTNOTE.value, text=text, **common,
                                    confidence=self._conf(page_conf, agree, 0.9))]
        return [DocumentElement(element_type=ElementType.PARAGRAPH.value, text=text, **common,
                                confidence=self._conf(page_conf, agree, 1.0))]

    @staticmethod
    def _caption_element(text: str, common: dict[str, Any], confidence: ConfidenceVector) -> DocumentElement:
        text = normalize_caption(text)
        meta: dict[str, Any] = {'_caption_key': _caption_key(text)}
        for kind, rx in _CAPTION_START.items():
            match = rx.match(text)
            if match:
                number = re.sub(r'\s+', '', match.group(1))
                meta[f'{kind}_ref'] = f'Fig. {number}' if kind == 'figure' else f'Table {number}'
        return DocumentElement(element_type=ElementType.CAPTION.value, text=text, **common, metadata=meta,
                               confidence=confidence)

    # ------------------------------------------------------------------ headings and section path
    @staticmethod
    def _font_size(page: Any, boxes: list[list[float]]) -> float | None:
        """Largest font size printed inside the boxes (None when the text layer has no spans there)."""
        try:
            sizes = []
            for box in boxes:
                for block in page.get_text('dict', clip=_text_layer_rect(page, box)).get('blocks', []):
                    for line in block.get('lines', []):
                        for span in line.get('spans', []):
                            if span.get('text', '').strip():
                                sizes.append(float(span.get('size', 0.0)))
            return round(max(sizes), 1) if sizes else None
        except Exception:
            return None

    def _enter_heading(self, state: dict[str, Any], text: str, label: str, item: Any, font_size: float | None) -> int:
        """Register a heading: compute its level, update the open-heading stack and ``state['section']`` (a path such
        as '2 Model > 2.2 k-kL-ω model')."""
        stack: list[dict[str, Any]] = state['stack']
        if 'title' in label:                     # the document title opens the front matter, it is not a parent
            state['stack'] = []
            state['section'], state['level'] = text, 1
            return 1
        docling_level = getattr(item, 'level', None)
        docling_level = docling_level if isinstance(docling_level, int) else None
        level, style = resolve_heading_level(text, stack, docling_level, font_size)
        while stack and stack[-1]['level'] >= level:
            stack.pop()
        stack.append({'level': level, 'text': text, 'style': style, 'size': font_size})
        state['section'] = ' > '.join(e['text'] for e in stack)
        state['level'] = level
        return level

    @staticmethod
    def _conf(detection: float, agreement: float | None, structural: float) -> ConfidenceVector:
        return ConfidenceVector(detection_confidence=round(min(0.99, detection), 3),
                                extraction_confidence=round(agreement if agreement is not None else 0.95, 3),
                                structural_confidence=structural,
                                cross_modal_agreement=round(agreement if agreement is not None else 1.0, 3))

    def _text(self, item: Any, ctx: _PageContext, boxes: list[list[float]], keep_lines: bool = False,
              neural: str | None = None) -> tuple[str, float | None]:
        """Branch A text: layout-model text (clean line joins) cross-checked against the PDF glyph layer.

        The glyph layer is read inside EACH provenance box of the item and joined, so text the layout model merged
        across columns or pages is not clipped to the first box."""
        neural = (neural or '').strip()
        parts = [ctx.page.get_text('text', clip=_text_layer_rect(ctx.page, b)).strip() for b in boxes]
        native = '\n'.join(p for p in parts if p).strip()
        agree = text_agreement(native, neural) if neural and native else None
        # Raster pages (OCR'd run): `neural` is fresh OCR and beats the embedded layer, which is the fallback.
        # Digital pages: the PDF's own glyph layer, reflowed, is the primary text, because the layout model
        # drops word gaps in small-caps/kerned headings ("TransitionModel"); `neural` is the cross-check and
        # the fallback when the clip is empty.
        if ctx.use_ocr:
            text = neural or reflow(native)
        else:
            text = reflow(native) or neural
        if keep_lines:
            text = (neural or native) if ctx.use_ocr else (native or neural)
        return normalize_scientific_text(text), agree

    def _held_caption(self, item: Any, docling_doc: Any, ctx: _PageContext) -> str:
        """Caption a figure/table item holds. The layout backend's caption text can lose word gaps ("Predicted
        andmeasured"); on a digital page the caption is re-read from the glyph layer inside the caption's own boxes
        (the same cross-check paragraphs get) and used when it says the same letters."""
        try:
            text = (item.caption_text(docling_doc) or '').strip()
        except Exception:
            return ''
        if not text or ctx.use_ocr:
            return text
        boxes = []
        for ref in getattr(item, 'captions', None) or []:
            try:
                caption_item = ref.resolve(docling_doc)
            except Exception:
                continue
            for p in getattr(caption_item, 'prov', None) or []:
                if getattr(p, 'page_no', None) == ctx.page_no and hasattr(p, 'bbox'):
                    boxes.append(_top_left_bbox(p.bbox, ctx.height))
        if not boxes:
            return text
        layer = reflow('\n'.join(ctx.page.get_text('text', clip=_text_layer_rect(ctx.page, b)).strip() for b in boxes))
        if layer and _same_caption(_caption_key(layer), _caption_key(text)):
            return layer
        return text

    # ------------------------------------------------------------------ B: equations
    _TAG_RX = re.compile(r'^[\(\[]\s*([0-9]+(?:\.[0-9]+)*[a-z]?)\s*[\)\]]$')

    @staticmethod
    def looks_like_prose(latex: str) -> bool:
        """True when a 'reconstructed' equation is mostly running text (the layout box bled into a paragraph)."""
        stripped = re.sub(r'\\[A-Za-z]+', ' ', latex or '')
        stripped = re.sub(r'[_^]\{[^{}]*\}', ' ', stripped)
        return len(re.findall(r'[A-Za-z]{6,}', stripped)) >= 3

    @staticmethod
    def _visual_words(page: Any) -> list[tuple[float, float, float, float, str, int, int]]:
        """PyMuPDF words as (x0, y0, x1, y1, text, block, line) in the page's visual space."""
        out = []
        for w in page.get_text('words'):
            if getattr(page, 'rotation', 0):
                r = _visual_rect(page, w[:4])
                out.append((r.x0, r.y0, r.x1, r.y1, w[4], w[5], w[6]))
            else:
                out.append((w[0], w[1], w[2], w[3], w[4], w[5], w[6]))
        return out

    @staticmethod
    def _is_two_column(ctx: _PageContext, words: list[tuple]) -> bool:
        """A text gutter at mid-page: almost no word crosses the centre line."""
        if ctx.two_column is None:
            mid = ctx.page.rect.width / 2.0
            crossing = sum(1 for w in words if w[0] < mid - 4 and w[2] > mid + 4)
            ctx.two_column = bool(words) and crossing <= max(3, 0.03 * len(words))
        return ctx.two_column

    def _equation_tags(self, ctx: _PageContext, bbox: list[float]) -> list[str]:
        """Equation numbers belonging to a formula box, in reading order: a trailing '(n)' inside the box (the layout
        model often includes the tag, and the rule-based text strips it) and a '(n)' to the right of the box on the
        same baseline, within the same text column ('(7)', '(3.6)', '(A.1)')."""
        page = ctx.page
        words = self._visual_words(page)
        width = page.rect.width
        centre = (bbox[1] + bbox[3]) / 2.0
        tags: list[str] = []

        # 1. inside the box: the last token(s) of a text line, flush with the box's right edge
        inside = [w for w in words if bbox[0] - 1 <= (w[0] + w[2]) / 2 <= bbox[2] + 1 and bbox[1] - 1 <= (w[1] + w[3]) / 2 <= bbox[3] + 1]
        lines: dict[tuple[int, int], list[tuple]] = {}
        for w in inside:
            lines.setdefault((w[5], w[6]), []).append(w)
        for line in sorted(lines.values(), key=lambda ws: min(w[1] for w in ws)):
            line.sort(key=lambda w: w[0])
            joined = ' '.join(w[4] for w in line)
            m = _TAG_TRAILING_RX.search(joined)
            if m and line[-1][2] >= bbox[2] - 10 and line[-1][0] > (bbox[0] + bbox[2]) / 2 - 1:
                tags.append(m.group(1))
                continue
            last = line[-1]
            if _TAG_BRACKET_RX.match(last[4]) and last[2] >= bbox[2] - 10 and (
                    len(line) == 1 or last[0] - line[-2][2] >= 12):
                tags.append(_TAG_BRACKET_RX.match(last[4]).group(1))

        # 2. to the right of the box: bounded by the column, on the formula's baseline
        if not tags:
            mid = width / 2.0
            if self._is_two_column(ctx, words):
                spans_columns = bbox[0] < mid - 0.05 * width and bbox[2] > mid + 0.05 * width
                if spans_columns:
                    upper = min(width, bbox[2] + 0.15 * width)
                elif (bbox[0] + bbox[2]) / 2 < mid:
                    upper = mid + 2.0
                else:
                    upper = min(width, bbox[2] + 0.15 * width + 0.05 * width)
            else:
                upper = min(width, bbox[2] + 0.35 * width)
            right = sorted((w for w in words if w[0] >= bbox[2] - 2 and w[0] <= upper
                            and w[1] - 2 <= centre <= w[3] + 2), key=lambda w: w[0])
            while right and re.fullmatch(r'[,.;:]+', right[0][4]):
                right.pop(0)
            joined = ' '.join(w[4] for w in right)
            m = _TAG_PAREN_RX.match(joined)
            if m:
                tags.append(m.group(1))
        return tags

    def _equation_tag(self, ctx_or_page: Any, bbox: list[float]) -> str | None:
        """The single equation number of a formula box, or None (no tag, or several: a merged box)."""
        ctx = ctx_or_page if isinstance(ctx_or_page, _PageContext) else _PageContext(
            ctx_or_page, 0, ctx_or_page.rect.height, None, False)
        distinct = list(dict.fromkeys(self._equation_tags(ctx, bbox)))
        return distinct[0] if len(distinct) == 1 else None

    @staticmethod
    def _box_ink(ctx: _PageContext, box: list[float]) -> tuple[list[tuple[str, str, float]], int]:
        """What is printed inside a box: (character, font, size) per glyph, and the number of horizontal rules."""
        page = ctx.page
        rect = _text_layer_rect(page, box)
        glyphs: list[tuple[str, str, float]] = []
        for block in page.get_text('rawdict', clip=rect)['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    glyphs.extend((ch['c'], span['font'], float(span['size'])) for ch in span['chars'])
        rules = 0
        for drawing in page.get_drawings():
            r = drawing['rect']
            if (r.height <= 1.5 and r.width >= 2.0 and r.x0 >= rect.x0 - 1 and r.x1 <= rect.x1 + 1
                    and rect.y0 <= r.y0 and r.y1 <= rect.y1):
                rules += 1
        return glyphs, rules

    def _equation(self, item: Any, ctx: _PageContext, bbox: list[float], common: dict[str, Any],
                  page_conf: float) -> list[DocumentElement]:
        """Branch B. The layout model's own box is used (not a widened column band), so stacked equations stay
        separate and no neighbouring prose is pulled in. Candidates: rule-based LaTeX from glyph fonts, the layout
        model's text, and an optional vision transcription (queued as a prioritised job); the reconciler picks and
        scores them. A rule-based rebuild is trusted only when it passes the plausibility checks and agrees with the
        layout model's text; otherwise the equation is marked needs_vision."""
        page, page_idx = ctx.page, ctx.page_no - 1
        box = [max(0.0, bbox[0] - 2), max(0.0, bbox[1] - 2), min(page.rect.width, bbox[2] + 2),
               min(page.rect.height, bbox[3] + 2)]
        native_raw = page.get_text('text', clip=_text_layer_rect(page, box)).strip()
        neural = (getattr(item, 'text', '') or '').strip() or None
        tags = list(dict.fromkeys(self._equation_tags(ctx, box)))
        tag = tags[0] if len(tags) == 1 else None
        printed_ref = f'Eq. ({tags[0]})' if tags else None      # a merged box answers to its first number
        meta: dict[str, Any] = {}
        if len(tags) > 1:
            meta['equation_tags'] = tags
        native_text, reliable = native_raw, False
        try:
            from math_reconstruct import classify_equation, reconstruct_simple_equation
            info = classify_equation(page.parent, page_idx, tuple(_text_layer_rect(page, box)))
            meta.update(classification=info['classification'], classification_reasons=info['reasons'])
            if info['classification'] == 'simple' and not ctx.use_ocr:
                rebuilt = (reconstruct_simple_equation(page.parent, page_idx, tuple(_text_layer_rect(page, box))) or '').strip()
                if len(rebuilt) > 1 and not self.looks_like_prose(rebuilt):
                    flags = rebuild_suspicion(rebuilt, [neural] if neural else [], native_raw)
                    glyphs, rules = self._box_ink(ctx, box)
                    flags += glyph_conservation_flags(rebuilt, glyphs, rules, tags)
                    if len(tags) > 1 and 'multiple_equation_tags' not in flags:
                        flags.append('multiple_equation_tags')
                    if flags:
                        meta['rebuild_flags'] = flags
                        meta['rejected_reconstruction'] = rebuilt[:200]
                    else:
                        native_text, reliable = rebuilt, True
                        meta['latex_source'] = 'rule_based_reconstructor'
                elif rebuilt:
                    meta['rejected_reconstruction'] = rebuilt[:120]
            elif '@' in native_raw:
                native_text = native_raw.replace('@', '∂')   # CM math italic encodes the partial derivative as '@'
                meta['glyph_repair'] = '@->partial'
        except Exception as exc:  # math_reconstruct is font-table driven; never fail the page
            meta['math_reconstruct_error'] = f'{type(exc).__name__}: {exc}'[:120]
        if not native_text.strip() and not neural:
            return []

        def reconcile(vlm_text: str | None) -> tuple[Any, dict[str, Any]]:
            rec = self.formula_reconciler.reconcile(native_text=native_text, neural_text=neural, vlm_text=vlm_text,
                                                    detection_confidence=page_conf, native_reliable=reliable)
            chose_vision = rec.best_source == 'vlm_fallback'
            updates: dict[str, Any] = {'is_certified': rec.is_certified, 'reconciliation_notes': rec.reconciliation_notes,
                                       'needs_vision': (not reliable and not chose_vision), 'raw_text': native_raw}
            if vlm_text:
                updates['vision_latex'] = vlm_text
            if chose_vision:
                updates['latex_source'] = 'vision'
            return rec, updates

        rec, updates = reconcile(None)
        meta.update(updates)
        ref = printed_ref or rec.equation_ref
        text = rec.best_latex
        if meta.get('needs_vision'):
            # untrusted glyph text: index a readable version (no control or private-use glyphs, bracket pieces
            # folded); metadata['raw_text'] keeps the original and a vision answer replaces it later
            text = readable_equation_text(text) or readable_equation_text(neural or '')
        element = DocumentElement(element_type=ElementType.EQUATION.value, text=text, equation_ref=ref,
                                  confidence=rec.confidence, metadata=meta, **{**common, 'bbox': box})
        if not reliable and self.config.vision_equations and self._vision_available() and (box[2] - box[0]) > 8:
            crop = self._crop(page, box, self.config.equation_dpi, f'{common["paper_id"]}_p{ctx.page_no}_eq{int(box[1])}')
            if crop is not None:
                def apply(vlm_text: str | None, element=element, printed_ref=printed_ref) -> None:
                    if not vlm_text:
                        return
                    new_rec, new_updates = reconcile(vlm_text)
                    element.text = (readable_equation_text(new_rec.best_latex) if new_updates.get('needs_vision')
                                    else new_rec.best_latex)
                    element.confidence = new_rec.confidence
                    element.equation_ref = printed_ref or new_rec.equation_ref or element.equation_ref
                    element.metadata.update(new_updates)
                self._jobs.append(_VisionJob(0, len(self._jobs), lambda crop=crop: self.vision.transcribe_equation(crop), apply))
        return [element]

    # ------------------------------------------------------------------ C: tables
    def _table(self, item: Any, docling_doc: Any, ctx: _PageContext, bbox: list[float], common: dict[str, Any],
               page_conf: float) -> list[DocumentElement]:
        planned = ctx.plan.get(self._float_key('table', bbox))
        caption = normalize_caption(planned[0][1] if planned else self._held_caption(item, docling_doc, ctx))
        table = self.table_dissector.dissect_docling_table(item, page=ctx.page, caption=caption or None,
                                                           use_text_layer=not ctx.use_ocr)
        table.bbox = bbox
        layer_cells = getattr(self.table_dissector, 'last_text_layer_cells', 0)
        markdown = table.to_markdown()
        cells = [c.raw_text for c in table.cells if c.raw_text]
        garbled = sum(1 for c in cells if _GARBLE_CELL.search(c))
        garbled = max(garbled, getattr(self.table_dissector, 'last_unrepaired_cells', 0))
        garble_share = garbled / len(cells) if cells else 0.0
        meta: dict[str, Any] = {'num_rows': table.num_rows, 'num_cols': table.num_cols,
                                'summary': table.to_natural_language_summary(), 'garbled_cell_share': round(garble_share, 3)}
        if layer_cells:
            meta['cells_from_text_layer'] = layer_cells
        ref = _CAPTION_START['table'].match(caption)
        if ref:
            meta['table_ref'] = f'Table {ref.group(1)}'
        structural = 0.95 if table.num_rows > 1 else 0.5
        structural *= (1.0 - 0.5 * garble_share)
        element = DocumentElement(element_type=ElementType.TABLE.value, text=markdown, canonical_table=table,
                                  caption=caption or None, metadata=meta, **common,
                                  confidence=ConfidenceVector(detection_confidence=round(min(0.99, page_conf), 3),
                                                              extraction_confidence=round(1.0 - garble_share, 3),
                                                              structural_confidence=round(structural, 3)))
        if garble_share >= 0.2 and self.config.vision_tables and self._vision_available():
            crop = self._crop(ctx.page, bbox, self.config.figure_dpi, f'{common["paper_id"]}_p{ctx.page_no}_tab{int(bbox[1])}')
            if crop is not None:
                def apply(rebuilt: str | None, element=element, caption=caption, bbox=bbox) -> None:
                    if rebuilt and rebuilt.count('|') >= 4:
                        element.text = rebuilt.strip()
                        element.metadata['table_source'] = 'vision'
                        grid = _markdown_grid(rebuilt)
                        if grid:   # keep the structured table in step with the text (chunkers read either)
                            element.canonical_table = self.table_dissector.dissect_raw_grid(grid, bbox, caption or None)
                            element.metadata.update(num_rows=len(grid), num_cols=max(len(r) for r in grid))
                self._jobs.append(_VisionJob(1, -garble_share, lambda crop=crop: self.vision.analyze_crop(crop, _TABLE_PROMPT), apply))
        return [element]

    # ------------------------------------------------------------------ D: figures
    @staticmethod
    def _figure_text(fig_type: str, caption: str, description: str | None) -> str:
        """Indexed text of a figure: its type, caption and (when the image was seen) the vision description. Nothing
        is inferred from caption words alone."""
        parts = [f'[{fig_type}]']
        if caption:
            parts.append(f'Caption: {caption}')
        if description:
            parts.append(f'Description: {description}')
        return '\n'.join(parts)

    def _figure(self, item: Any, docling_doc: Any, ctx: _PageContext, bbox: list[float], common: dict[str, Any],
                page_conf: float, paper_id: str, state: dict[str, Any]) -> list[DocumentElement]:
        parts = ctx.plan.get(self._float_key('figure', bbox))
        if parts is None:                   # a box the page plan did not see
            parts = [(bbox, normalize_caption(self._held_caption(item, docling_doc, ctx)))]
        elements = []
        for part_bbox, part_caption in parts:
            element = self._figure_element(ctx, part_bbox, part_caption, {**common, 'bbox': part_bbox}, page_conf,
                                           paper_id, state)
            if len(parts) > 1:
                element.metadata['split_from_merged_figure'] = True
            elements.append(element)
        return elements

    def _split_at_foreign_captions(self, ctx: _PageContext, bbox: list[float], caption: str,
                                   taken: set[str] | None = None) -> list[tuple[list[float], str]]:
        """A layout box that holds two figures stacked one above the other swallows the upper figure's caption.
        On a digital page, a text-layer block inside the box that starts like a figure caption with ANOTHER number
        marks the cut: the part above it is that figure (captions sit below figures), the caption itself is cut
        out, and the rest belongs to this figure. Returns [(bbox, caption)] in top-to-bottom order; the box is
        returned whole when nothing is found or when a cut would leave a part too small to be a figure (captions
        above figures, or a panel label that only looks like a caption)."""
        whole = [(bbox, caption)]
        if ctx.use_ocr:      # a scan: the model's captions, plus the text layer many scans carry
            blocks = [(*box, text) for box, text in
                      [*getattr(ctx, 'captions', {}).get('figure', []), *self._layer_blocks(ctx.page)]]
        elif getattr(ctx.page, 'rotation', 0):
            return whole
        else:
            blocks = [b[:5] for b in ctx.page.get_text('blocks') if not (len(b) > 6 and b[6] != 0)]
        own = _CAPTION_START['figure'].match(caption or '')
        own_number = re.sub(r'\s+', '', own.group(1)).lower() if own else None
        width = bbox[2] - bbox[0]
        foreign = []
        seen: set[str] = set()                       # one cut per number, even when both sources show it
        for block in blocks:
            text = normalize_caption(block[4])
            match = _CAPTION_START['figure'].match(text)
            number = re.sub(r'\s+', '', match.group(1)).lower() if match else None
            if not match or number == own_number or number in (taken or ()):
                continue
            if not re.match(r'^\s*fig(?:ure|s)?\.?\s*\S+\s*[.:|–—-]?\s+\S', text, re.I) or len(text) < 12:
                continue
            x0, y0, x1, y1 = block[:4]
            centre_inside = bbox[0] <= (x0 + x1) / 2 <= bbox[2] and bbox[1] <= (y0 + y1) / 2 <= bbox[3]
            if centre_inside and (x1 - x0) >= 0.3 * width and number not in seen:
                seen.add(number)
                foreign.append((y0, y1, text))
        if not foreign:
            return whole
        parts, top = [], bbox[1]
        for y0, y1, text in sorted(foreign):
            parts.append(([bbox[0], top, bbox[2], y0 - 1.0], normalize_caption(text)))
            top = y1 + 1.0
        parts.append(([bbox[0], top, bbox[2], bbox[3]], caption))
        if any(min(b[2] - b[0], b[3] - b[1]) < self.config.min_figure_pt for b, _ in parts):
            return whole
        return parts

    def _figure_element(self, ctx: _PageContext, bbox: list[float], caption: str, common: dict[str, Any],
                        page_conf: float, paper_id: str, state: dict[str, Any]) -> DocumentElement:
        width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
        decorative = min(width, height) < self.config.min_figure_pt
        state['fig_k'] += 1
        crop = None if decorative else self._crop(ctx.page, bbox, self.config.figure_dpi,
                                                   f'{paper_id}_p{ctx.page_no}_fig{state["fig_k"]}')
        vector_like = bool(ctx.triage and ctx.triage.metadata.get('is_vector_plot_likely'))
        fig = self.figure_analyzer.analyze_figure(bbox=bbox, caption_text=caption, image_crop_path=None,
                                                  is_vector_likely=vector_like)
        fig.image_crop_path = str(crop) if crop is not None else None
        ref, _ = self.figure_analyzer.parse_caption_reference(caption)
        detected = 0.94 if not decorative else 0.5
        extraction = 0.9 if caption else 0.5
        element = DocumentElement(
            element_type=ElementType.FIGURE.value,
            text=self._figure_text(fig.figure_type.value, caption, None), caption=caption or None,
            figure_ref=ref, canonical_figure=fig, **common,
            metadata={'figure_type': fig.figure_type.value, 'decorative': decorative, 'has_vision_description': False,
                      'image_crop_path': fig.image_crop_path},
            confidence=ConfidenceVector(detection_confidence=round(min(detected, page_conf + 0.05), 3),
                                        extraction_confidence=extraction,
                                        structural_confidence=0.9 if caption else 0.6))
        if crop is not None and self._vision_available():
            def apply(description: str | None, element=element, fig=fig, caption=caption) -> None:
                if not description:
                    return
                fig.vlm_description = description
                seen = self.figure_analyzer.type_from_description(description)
                if seen is not None and seen != fig.figure_type:      # the image beats the caption-word guess
                    element.metadata['caption_figure_type'] = fig.figure_type.value
                    fig.figure_type = seen
                    element.metadata['figure_type'] = seen.value
                    if seen == FigureType.PLOT and fig.plot_metadata is None:
                        fig.plot_metadata = self.figure_analyzer.extract_plot_metadata_from_caption(caption)
                element.text = self._figure_text(fig.figure_type.value, caption, description)
                element.metadata['has_vision_description'] = True
                element.confidence.extraction_confidence = 0.9
            self._jobs.append(_VisionJob(2, len(self._jobs), lambda crop=crop, caption=caption: self.vision.describe_figure(crop, caption), apply))
        return element

    # ------------------------------------------------------------------ vision budget
    FIGURE_BUDGET_SHARE = 0.3   # share of a limited vision budget kept for figures

    @classmethod
    def _order_jobs(cls, jobs: list[_VisionJob], budget: int | None) -> list[_VisionJob]:
        """Priority order (equations, tables, figures), except that under a limited budget a share is reserved for
        figures, so a paper with many hard equations does not leave every figure undescribed. Jobs past the budget
        still run: they are served from the cache when possible and otherwise refused by the backend."""
        ordered = sorted(jobs, key=lambda j: (j.priority, j.rank))
        if budget is None:
            return ordered
        figures = [j for j in ordered if j.priority >= 2]
        others = [j for j in ordered if j.priority < 2]
        reserve = min(len(figures), math.floor(cls.FIGURE_BUDGET_SHARE * budget))
        first = max(0, budget - reserve)
        return others[:first] + figures[:reserve] + others[first:] + figures[reserve:]

    def _run_vision_jobs(self) -> None:
        """Run the queued vision calls by priority (equations that need vision, then garbled tables, then figures),
        inside the per-document network budget; cache hits are free and always served."""
        jobs, self._jobs = self._order_jobs(self._jobs, self.vision.budget_left()), []
        for job in jobs:
            try:
                answer = job.call()
            except Exception as exc:  # the backend never raises, but a custom one might
                self.vision.errors.append(f'job:{type(exc).__name__}')
                continue
            job.apply(answer)

    # ------------------------------------------------------------------ Stage 3 reconcile
    def _compute_band_repeats(self, doc: Any) -> set[str]:
        """Top/bottom-band text that repeats across pages (running heads, journal footers, page numbers)."""
        counts: Counter = Counter()
        for page in doc:
            height = page.rect.height
            seen = set()
            for block in page.get_text('blocks'):
                if len(block) > 6 and block[6] != 0:
                    continue
                text = block[4].strip()
                if not text:
                    continue
                rect = _visual_rect(page, block[:4])
                if rect.y1 <= height * 0.08 or rect.y0 >= height * 0.92:
                    seen.add(_band_key(text))
            counts.update(seen)
        return {k for k, n in counts.items() if n >= 2}

    def _is_band_noise(self, text: str) -> bool:
        return bool(_PAGE_NUMBER_RX.match(text.strip())) or _band_key(text) in self._band_repeats

    @staticmethod
    def _claimed_boxes(elements: list[DocumentElement], page_no: int, extra: list[list[float]]) -> list[Any]:
        claimed = []
        for e in elements:
            if e.page != page_no:
                continue
            for b in (e.metadata.get('prov_boxes') if e.metadata else None) or [e.bbox]:
                if b and len(b) == 4 and b[2] > b[0] and b[3] > b[1]:
                    claimed.append(fitz.Rect(b))
        claimed.extend(fitz.Rect(b) for b in extra if b and len(b) == 4 and b[2] > b[0] and b[3] > b[1])
        return claimed

    @staticmethod
    def _insert_by_geometry(elements: list[DocumentElement], new: DocumentElement) -> int:
        """Place an element in its page's reading order (column band, column, then y); returns its index."""
        on_page = [i for i, e in enumerate(elements) if e.page == new.page]
        if not on_page:
            elements.append(new)
            return len(elements) - 1
        body = [i for i in on_page if not elements[i].suppressed and elements[i].element_type in _BODY_TYPES
                and ReadingOrderGate.has_box(elements[i])]
        if not body or not ReadingOrderGate.has_box(new):
            elements.insert(on_page[-1] + 1, new)
            return on_page[-1] + 1
        keys = ReadingOrderGate._order_keys([elements[i] for i in body] + [new])
        new_key = keys[-1]
        for i, key in zip(body, keys[:-1]):
            if key > new_key:
                elements.insert(i, new)
                return i
        elements.insert(body[-1] + 1, new)
        return body[-1] + 1

    @staticmethod
    def _adopt_section(el: DocumentElement, elements: list[DocumentElement], index: int) -> None:
        """A recovered paragraph joins the section of the nearest preceding body element."""
        for prev in reversed(elements[:index]):
            if not prev.suppressed and prev.section_path:
                el.section_path, el.heading_level = prev.section_path, prev.heading_level
                for key in ('section_id', 'parent_section_id', 'parent_section_path'):
                    if key in prev.metadata:
                        el.metadata[key] = prev.metadata[key]
                return

    def _make_recovered(self, paper_id: str, page_no: int, bbox: list[float], text: str, anchor: DocumentElement | None,
                        suppressed_kind: ElementType | None = None) -> DocumentElement:
        conf = ConfidenceVector(detection_confidence=0.6, extraction_confidence=0.9, structural_confidence=0.5)
        common = dict(paper_id=paper_id, page=page_no, bbox=[round(c, 2) for c in bbox], text=text, confidence=conf)
        if suppressed_kind is not None:
            return DocumentElement(element_type=suppressed_kind.value, section_path='Root', heading_level=0, suppressed=True,
                                   suppression_reason=suppressed_kind.value.upper(), **common)
        return DocumentElement(element_type=ElementType.PARAGRAPH.value,
                               section_path=anchor.section_path if anchor else 'Root',
                               heading_level=anchor.heading_level if anchor else 0,
                               metadata={'recovered_unclaimed': True}, **common)

    def _recover_unclaimed(self, doc: Any, elements: list[DocumentElement], pages: dict[int, _PageContext],
                           paper_id: str) -> None:
        """Text-layer words that no element box claims (text the layout model skipped, or that merged boxes lost)
        become recovered paragraphs, so a digital page's words are never silently dropped. Picture interiors and the
        suppressed header/footer bands count as claimed."""
        for page_no, ctx in pages.items():
            page = ctx.page
            claimed = self._claimed_boxes(elements, page_no, ctx.dropped_boxes)
            groups: dict[int, list[tuple]] = {}
            for w in self._visual_words(page):
                cx, cy = (w[0] + w[2]) / 2.0, (w[1] + w[3]) / 2.0
                if any(c.x0 - 2 <= cx <= c.x1 + 2 and c.y0 - 2 <= cy <= c.y1 + 2 for c in claimed):
                    continue
                if not w[4].strip():
                    continue
                groups.setdefault(w[5], []).append(w)
            for words in groups.values():
                words.sort(key=lambda w: (round(w[1] / 3.0), w[0]))
                lines: list[list[str]] = []
                last_y = None
                for w in words:
                    if last_y is None or abs((w[1] + w[3]) / 2.0 - last_y) > 0.6 * (w[3] - w[1]):
                        lines.append([])
                    lines[-1].append(w[4])
                    last_y = (w[1] + w[3]) / 2.0
                text = normalize_scientific_text(reflow('\n'.join(' '.join(line) for line in lines)))
                if not text:
                    continue
                bbox = [min(w[0] for w in words), min(w[1] for w in words), max(w[2] for w in words), max(w[3] for w in words)]
                width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
                if height > 2.5 * width and len(words) >= 3:     # vertical margin stamp (e.g. an arXiv identifier)
                    new = self._make_recovered(paper_id, page_no, bbox, text, None, ElementType.PAGE_HEADER)
                    new.metadata['margin_stamp'] = True               # suppression_reason stays PAGE_HEADER
                    new.metadata['recovered_unclaimed'] = True
                else:
                    new = self._make_recovered(paper_id, page_no, bbox, text, None)
                index = self._insert_by_geometry(elements, new)
                if not new.suppressed:
                    self._adopt_section(new, elements, index)

    def _resort_ocr_pages(self, elements: list[DocumentElement], pages: dict[int, _PageContext]) -> None:
        """OCR interleaves columns. Where the column-order violation rate of an OCR'd page exceeds the gate's limit,
        re-sort the page geometrically (bands split by full-width elements, left column before right, top to
        bottom) and keep the new order when it has fewer violations."""
        limit = self.config.max_reading_order_violation_rate
        for page_no in pages:
            idx = [i for i, e in enumerate(elements) if e.page == page_no]
            if len(idx) < 2:
                continue
            steps, backwards = ReadingOrderGate.count_backwards([elements[i] for i in idx])
            if not steps or backwards / steps <= limit:
                continue
            resorted = ReadingOrderGate.sort_page([elements[i] for i in idx])
            _, after = ReadingOrderGate.count_backwards(resorted)
            if after < backwards:
                for i, el in zip(idx, resorted):
                    elements[i] = el
                self._resorted_pages.append(page_no)

    def _margin_sweep(self, doc: Any, elements: list[DocumentElement], pages: dict[int, _PageContext], paper_id: str,
                      first: int, last: int) -> None:
        """Top/bottom-band blocks no layout box claimed. Page numbers and text that repeats across pages become
        suppressed header/footer elements; anything else is body text and is kept as a recovered paragraph."""
        for page_no in range(first, last + 1):
            page = doc[page_no - 1]
            height = page.rect.height
            ctx = pages.get(page_no)
            claimed = self._claimed_boxes(elements, page_no, ctx.dropped_boxes if ctx else [])
            for block in page.get_text('blocks'):
                if len(block) > 6 and block[6] != 0:
                    continue
                text = block[4].strip()
                if not text:
                    continue
                rect = _visual_rect(page, block[:4])
                top, bottom = rect.y1 <= height * 0.08, rect.y0 >= height * 0.92
                if not (top or bottom):
                    continue
                if any(rect.intersects(c) for c in claimed):
                    continue
                kind = ElementType.PAGE_HEADER if top else ElementType.PAGE_FOOTER
                bbox = [round(c, 2) for c in rect]
                if self._is_band_noise(text):
                    el = DocumentElement(
                        element_type=kind.value, paper_id=paper_id, page=page_no, section_path='Root', heading_level=0,
                        bbox=bbox, text=reflow(text), suppressed=True, suppression_reason=kind.value.upper(),
                        confidence=ConfidenceVector(detection_confidence=0.9))
                    self._insert_by_geometry(elements, el)
                else:
                    el = self._make_recovered(paper_id, page_no, bbox, normalize_scientific_text(reflow(text)), None)
                    el.metadata['recovered_band'] = kind.value
                    index = self._insert_by_geometry(elements, el)
                    self._adopt_section(el, elements, index)
                claimed.append(fitz.Rect(bbox))

    # ------------------------------------------------------------------ Stage 4 certify
    @staticmethod
    def _page_sizes(doc: Any) -> dict[int, tuple[float, float]]:
        return {i + 1: (doc[i].rect.width, doc[i].rect.height) for i in range(len(doc))}

    def _certify(self, elements: list[DocumentElement], doc: Any,
                 decisions: dict[int, bool] | None = None) -> dict[str, Any]:
        report = self.quality_gate.audit_elements(elements, page_sizes=self._page_sizes(doc))
        live = max(1, sum(1 for e in elements if not e.suppressed))
        gap_share = 100.0 * report['gap_anomalies_count'] / live
        report['gap_anomalies_per_100'] = round(gap_share, 2)
        digital_pages = {p: doc[p - 1] for p in range(1, len(doc) + 1) if not (decisions or {}).get(p)}
        report.update(self.coverage_gate.evaluate(digital_pages, elements, min_coverage=self.config.min_text_coverage))
        c = self.config
        failures = []
        if report['quality_pass_rate_pct'] < c.min_pass_rate_pct:
            failures.append(f'pass_rate {report["quality_pass_rate_pct"]} < {c.min_pass_rate_pct}')
        if report['reading_order_score'] < c.min_reading_order:
            failures.append(f'reading_order {report["reading_order_score"]} < {c.min_reading_order}')
        if report['reading_order_violation_rate'] > c.max_reading_order_violation_rate:
            failures.append(f'reading_order_violation_rate {report["reading_order_violation_rate"]:.3f} > '
                            f'{c.max_reading_order_violation_rate}')
        if not report['text_coverage_pass']:
            failures.append(f'text_coverage {report["text_coverage"]} < {c.min_text_coverage}')
        if gap_share > c.max_gap_anomaly_share * 100:
            failures.append(f'unexplained_gaps {gap_share:.1f}/100 elements')
        report['certified'] = not failures
        report['certification_failures'] = failures
        return report

    def _flagged_pages(self, report: dict[str, Any]) -> set[int]:
        """Pages with element-level failures (bad LaTeX, tables, text, gaps)."""
        return {r['page'] for r in report.get('flagged_remediations', []) if r.get('page')}

    def _repair_state(self, page_no: int) -> dict[str, Any]:
        """Parse state (open headings, figure counter) as it was where ``page_no`` started in the first parse."""
        known = [p for p in self._page_states if p <= page_no]
        return copy.deepcopy(self._page_states[max(known)]) if known else self._fresh_state()

    def _repair(self, doc: Any, pdf_path: Path, paper_id: str, triage: dict[int, PageTriageResult],
                decisions: dict[int, bool], elements: list[DocumentElement],
                report: dict[str, Any]) -> tuple[list[DocumentElement], dict[str, Any]]:
        """Re-parse flagged pages the other way: digital pages with full-page OCR, OCR'd pages (hybrid scans with an
        embedded text layer) from that text layer. A page's new version is kept only if it audits better. Repair
        crops get a suffix, so a rejected repair never overwrites an image the kept parse references."""
        sizes = self._page_sizes(doc)
        order_pages = {p for p in report.get('reading_order_bad_pages', []) if decisions.get(p)}   # OCR'd pages only
        candidates = sorted(p for p in (self._flagged_pages(report) | order_pages) if p in sizes)
        repairs: list[dict[str, Any]] = []
        for page_no in candidates:
            old = [e for e in elements if e.page == page_no]
            if not old:
                continue
            was_ocr = bool(decisions.get(page_no))
            mode = triage.get(page_no).page_mode if triage.get(page_no) else None
            if was_ocr and (mode == PageMode.SCANNED or self.config.ocr_mode == 'always'):
                continue                       # a raster-only page has no text layer; 'always' was asked for
            action = 'text_layer_reparse' if was_ocr else 'ocr_reparse'
            saved_jobs, self._jobs, self._image_tag = self._jobs, [], '_ocr' if not was_ocr else '_txt'
            try:
                new = self._parse_runs(doc, pdf_path, paper_id, triage, [(page_no, page_no, not was_ocr)],
                                       state=self._repair_state(page_no))
            except Exception as exc:  # pragma: no cover - OCR engine failure must not lose the original parse
                repairs.append({'page': page_no, 'action': action, 'accepted': False, 'error': type(exc).__name__})
                self._jobs, self._image_tag = saved_jobs, ''
                continue
            new_jobs, self._jobs, self._image_tag = self._jobs, saved_jobs, ''
            before = self.quality_gate.audit_elements(old, page_sizes=sizes)
            after = self.quality_gate.audit_elements(new, page_sizes=sizes)
            key = lambda a: (a['quality_pass_rate_pct'], -a['flagged_issues_count'], -a['reading_order_backwards'])
            # Audit scores only judge what is there: a re-parse that loses text would look cleaner, and an OCR'd
            # page is not covered by the text-coverage gate. It must keep (nearly) all of the page's words.
            words = lambda els: sum(len((e.text or '').split()) for e in els if not e.suppressed)
            keeps_text = words(new) >= 0.9 * words(old)
            accepted = keeps_text and key(after) > key(before)
            repairs.append({'page': page_no, 'action': action, 'accepted': accepted, 'keeps_text': keeps_text,
                            'pass_rate_before': before['quality_pass_rate_pct'],
                            'pass_rate_after': after['quality_pass_rate_pct'],
                            'order_violations_before': before['reading_order_backwards'],
                            'order_violations_after': after['reading_order_backwards']})
            if accepted:
                elements = [e for e in elements if e.page != page_no] + new
                elements.sort(key=lambda e: (e.page, e.reading_order))
                decisions = {**decisions, page_no: not was_ocr}
                self._jobs = new_jobs
                self._run_vision_jobs()
        for k, el in enumerate(elements):
            el.reading_order = k
        new_report = self._certify(elements, doc, decisions)
        new_report['repairs'] = repairs
        return elements, new_report
