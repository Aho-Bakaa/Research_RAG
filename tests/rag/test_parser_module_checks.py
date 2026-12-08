"""Module-level regression tests from the 20-paper parser audit (figures, tables, glyph text, vision budget).

Each test pins a behaviour of the parser as a module, not of one paper: every case below was found on real papers
and is reproduced here with synthetic inputs so it runs without models or network.
"""
from types import SimpleNamespace as NS

import pytest

fitz = pytest.importorskip('fitz')

from bl_pipeline.rag.parsers import float_captions
from bl_pipeline.rag.parsers.cell_dissector import CellSemanticClassifier, TableDissector, prefer_text_layer
from bl_pipeline.rag.parsers.figure_analyzer import FigureAnalyzer
from bl_pipeline.rag.parsers.float_captions import Caption
from bl_pipeline.rag.parsers.quality_gates import ReadingOrderGate
from bl_pipeline.rag.parsers.router import (RouterConfig, ScientificDocumentRouter, _CAPTION_START, _markdown_grid,
                                            _VisionJob)
from bl_pipeline.rag.parsers.scientific_normalizer import normalize_scientific_text, readable_equation_text
from bl_pipeline.rag.parsers.vision import VisionBackend
from bl_pipeline.rag.schema import CellContentType, DocumentElement, FigureType


# ------------------------------------------------------------------ figures
@pytest.mark.parametrize('caption, vector_page, expected', [
    ('Fig. 1 Mean velocity profiles, algebraic transition model', True, FigureType.PLOT),
    ('Fig. 5 Detail of computational grid near the leading edge', True, FigureType.SCHEMATIC),  # page flag no longer wins
    ('Figure 2: Schematic of the wind tunnel test section', True, FigureType.SCHEMATIC),
    ('Fig. 3 Flowchart of the proposed algorithm', True, FigureType.FLOWCHART),
    ('Fig. 4 Smoke visualization of the boundary layer', False, FigureType.PHOTOGRAPH),
    ('Skin friction coefficient, algebraic model', False, FigureType.PLOT),   # "model" is not a schematic word
    ('Fig. 7 The four cases', False, FigureType.DIAGRAM),
    ('', True, FigureType.PLOT),
    ('', False, FigureType.OTHER),
])
def test_figure_type_from_caption_prefers_specific_words_over_page_flag(caption, vector_page, expected):
    assert FigureAnalyzer.__new__(FigureAnalyzer).classify_figure_type(caption, vector_page) == expected


@pytest.mark.parametrize('description, expected', [
    ('This figure is a color contour plot displaying the turbulent kinetic energy.', FigureType.PLOT),
    ('This figure displays a detail of a computational grid around the leading edge of an airfoil.', FigureType.SCHEMATIC),
    ('This is a directed graph with four nodes connected by arrows.', FigureType.DIAGRAM),
    ('This figure contains four line and scatter plots of Cf against Re_x.', FigureType.PLOT),
    ('This is a flowchart of the training pipeline.', FigureType.FLOWCHART),
    ('', None),
])
def test_figure_type_from_vision_description(description, expected):
    assert FigureAnalyzer.type_from_description(description) == expected


def test_caption_words_never_become_invented_trends():
    caption = 'Fig. 2 Number of feasible solutions vs runs; we increase the number of iterations until a peak'
    meta = FigureAnalyzer.__new__(FigureAnalyzer).extract_plot_metadata_from_caption(caption)
    assert meta.approximate_trends == []
    text = ScientificDocumentRouter._figure_text('PLOT', caption, None)
    assert 'trend' not in text.lower()


@pytest.mark.parametrize('caption, ref', [
    ('Fig. 3 Velocity', 'Fig. 3'), ('FIG. 12: Spectra', 'Fig. 12'), ('Figure 3a. Detail', 'Fig. 3a'),
    ('Figure A.1: Appendix plot', 'Fig. A.1'), ('Fig. S2 Supplementary', 'Fig. S2'), ('Figs. 4 and 5', 'Fig. 4'),
    ('Figure 10', 'Fig. 10'), ('Figurative language', None),
])
def test_figure_reference_parsing(caption, ref):
    assert FigureAnalyzer.__new__(FigureAnalyzer).parse_caption_reference(caption)[0] == ref


def test_caption_start_patterns_cover_appendix_numbers():
    assert _CAPTION_START['figure'].match('Figure A.1: x').group(1) == 'A.1'
    assert _CAPTION_START['table'].match('Table B2 Inlet conditions').group(1) == 'B2'
    assert _CAPTION_START['table'].match('TABLE IV Results').group(1) == 'IV'
    assert _CAPTION_START['figure'].match('Figurative') is None


def test_vision_budget_reserves_a_share_for_figures():
    noop = lambda *a: None
    jobs = [_VisionJob(0, i, noop, noop) for i in range(20)] + [_VisionJob(2, 100 + i, noop, noop) for i in range(5)]
    ordered = ScientificDocumentRouter._order_jobs(jobs, budget=10)
    first_ten = ordered[:10]
    assert sum(j.priority == 2 for j in first_ten) == 3           # floor(0.3 * 10) figures inside the budget
    assert [j.priority for j in first_ten[:7]] == [0] * 7          # equations still go first
    assert len(ordered) == len(jobs)
    assert ScientificDocumentRouter._order_jobs(jobs, None) == sorted(jobs, key=lambda j: (j.priority, j.rank))
    only_figs = [_VisionJob(2, i, noop, noop) for i in range(3)]
    assert ScientificDocumentRouter._order_jobs(only_figs, 10) == only_figs


def _two_figure_page():
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    page.draw_rect(fitz.Rect(100, 60, 500, 300), color=(0, 0, 0))                 # upper figure
    page.insert_textbox(fitz.Rect(60, 310, 540, 340), 'Figure 10. Occurrences against collision matrix size.',
                        fontsize=10)
    page.draw_rect(fitz.Rect(100, 360, 500, 640), color=(0, 0, 0))                # lower figure
    page.insert_textbox(fitz.Rect(60, 660, 540, 690), 'Figure 11. Matrix size against the number of vehicles.',
                        fontsize=10)
    return doc, page


def test_figure_box_swallowing_another_figure_is_split_at_its_caption():
    doc, page = _two_figure_page()
    router = ScientificDocumentRouter.__new__(ScientificDocumentRouter)
    router.config = NS(min_figure_pt=40)
    ctx = NS(page=page, use_ocr=False)
    parts = router._split_at_foreign_captions(ctx, [90, 50, 510, 645], 'Figure 11. Matrix size against the number')
    assert len(parts) == 2
    (upper, upper_caption), (lower, lower_caption) = parts
    assert upper_caption.startswith('Figure 10') and lower_caption.startswith('Figure 11')
    assert upper[3] <= 312 and lower[1] >= 320 and lower[3] == 645
    # its own caption inside the box, OCR pages and small leftovers never split
    assert len(router._split_at_foreign_captions(ctx, [90, 50, 510, 700], 'Figure 11. Matrix')) == 2
    blank = fitz.open().new_page(width=600, height=800)                          # a scan with no text at all
    assert len(router._split_at_foreign_captions(NS(page=blank, use_ocr=True, captions={'figure': []}), [90, 50, 510, 645], 'Figure 11.')) == 1
    # a scan with a text layer but no caption box from the model, and one with both: one cut either way
    assert len(router._split_at_foreign_captions(NS(page=page, use_ocr=True, captions={'figure': []}), [90, 50, 510, 645], 'Figure 11.')) == 2
    ocr_ctx = NS(page=page, use_ocr=True, captions={'figure': [([60, 310, 540, 330], 'Figure 10. Occurrences against size.')]})
    assert len(router._split_at_foreign_captions(ocr_ctx, [90, 50, 510, 645], 'Figure 11.')) == 2
    assert len(router._split_at_foreign_captions(ctx, [90, 290, 510, 645], 'Figure 11.')) == 1   # 20 pt above: a label
    assert len(router._split_at_foreign_captions(ctx, [90, 360, 510, 645], 'Figure 11.')) == 1


def test_same_caption_tolerates_extractor_differences_but_not_other_numbers():
    from bl_pipeline.rag.parsers.router import _caption_key, _same_caption
    glued = _caption_key('Fig. 4 Predicted andmeasured profile-drag coefficients of the PSU 94097 airfoil, Re 1.0 x 106.')
    clean = _caption_key('Fig. 4 Predicted and measured profile-drag coefficients of the PSU 94-097 airfoil, Re 1.0 x 10^6.')
    assert _same_caption(glued, clean)
    case0 = _caption_key('Fig. 6 Skin friction coefficient distribution, CASE 0, algebraic transition model')
    case1 = _caption_key('Fig. 7 Skin friction coefficient distribution, CASE 1, algebraic transition model')
    assert not _same_caption(case0, case1)


def test_figure_caption_is_reread_from_the_glyph_layer(tmp_path):
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((60, 420), 'Fig. 4 Predicted and measured profile-drag coefficients of the airfoil.', fontsize=10)
    box = [55, 405, 560, 425]
    bbox = NS(l=box[0], t=box[1], r=box[2], b=box[3], coord_origin='TOPLEFT')
    caption_item = NS(prov=[NS(page_no=1, bbox=bbox)])
    figure_item = NS(captions=[NS(resolve=lambda doc: caption_item)],
                     caption_text=lambda doc: 'Fig. 4 Predicted andmeasured profile-drag coefficients of the airfoil.')
    router = ScientificDocumentRouter.__new__(ScientificDocumentRouter)
    ctx = NS(page=page, page_no=1, height=800, use_ocr=False)
    assert 'and measured' in router._held_caption(figure_item, None, ctx)
    assert 'andmeasured' in router._held_caption(figure_item, None, NS(page=page, page_no=1, height=800, use_ocr=True))


def _plot_page():
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    page.draw_line((320, 300), (560, 300))                      # x axis
    page.draw_line((320, 300), (320, 120))                      # y axis
    page.draw_polyline([(320, 280), (400, 200), (480, 150), (560, 140)])
    page.insert_text((340, 330), 'Figure 8: Accuracy against sequence length.', fontsize=9)
    page.insert_textbox(fitz.Rect(40, 100, 290, 400), 'Body text of the left column. ' * 20, fontsize=9)
    return doc, page


def test_vector_figure_missed_by_layout_is_recovered_above_its_caption():
    from bl_pipeline.rag.schema import DocumentElement
    doc, page = _plot_page()
    router = ScientificDocumentRouter.__new__(ScientificDocumentRouter)
    router.config = NS(min_figure_pt=40)
    ctx = NS(page=page, use_ocr=False)
    caption_box = [335, 320, 560, 335]
    body = DocumentElement(element_type='paragraph', text='Body text ' * 30, page=1, bbox=[40, 100, 290, 400])
    box = router._figure_box_above(ctx, caption_box, [body])
    assert box is not None and box[1] <= 125 and box[3] <= 322 and box[0] >= 300
    # a caption with only body text above it recovers nothing
    assert router._figure_box_above(ctx, [40, 420, 290, 435], [body]) is None
    # body text inside the drawing area blocks the recovery
    inside = DocumentElement(element_type='paragraph', text='x' * 200, page=1, bbox=[400, 180, 500, 220])
    assert router._figure_box_above(ctx, caption_box, [inside]) is None


def test_prose_block_that_is_a_caption_is_typed_as_caption():
    from bl_pipeline.rag.parsers.router import _CAPTION_LINE
    from bl_pipeline.rag.schema import ConfidenceVector
    assert _CAPTION_LINE.match('Table 10: Example of incorrect chains of thought')
    assert _CAPTION_LINE.match('Figure A.2. Appendix plot of the residuals')
    assert not _CAPTION_LINE.match('Table 9 shows the correct but unnecessary statements')
    assert not _CAPTION_LINE.match('Figures are drawn to scale.')
    el = ScientificDocumentRouter._caption_element('Table 10: Example of incorrect chains', dict(page=3, bbox=[0, 0, 1, 1]),
                                                   ConfidenceVector())
    assert el.element_type == 'caption' and el.metadata['table_ref'] == 'Table 10'


@pytest.mark.parametrize('ocr, clean', [
    ('FiguRE 2. Anisotropy', 'Figure 2. Anisotropy'), ("F'iGuRE 3. Decay", 'Figure 3. Decay'),
    ('TaBLE 1. Energy decay', 'Table 1. Energy decay'), ('FIG . 4 Velocity', 'Fig. 4 Velocity'),
    ('Figurative speech', 'Figurative speech'), ('Tableau of results', 'Tableau of results'),
    ('F1GuRE 6. Example of decay', 'Figure 6. Example of decay'), ('FIG~JRE 6. Example', 'Figure 6. Example'),
])
def test_ocr_small_caps_caption_labels_are_restored(ocr, clean):
    from bl_pipeline.rag.parsers.scientific_normalizer import normalize_caption
    assert normalize_caption(ocr) == clean


def test_grid_generated_turbulence_is_not_a_computational_grid():
    fa = FigureAnalyzer.__new__(FigureAnalyzer)
    assert fa.classify_figure_type('Figure 3. Anisotropy of grid-generated turbulence') != FigureType.SCHEMATIC
    assert fa.classify_figure_type('Fig. 5 Computational grid near the leading edge') == FigureType.SCHEMATIC


# ------------------------------------------------------------------ page-level caption matching (real page layouts)
def _captions(*entries):
    return [Caption(number, f'Figure {number}. x', list(box)) for number, box in entries]


def _numbers(matches, captions):
    return {i: captions[j].number for i, (j, _) in matches.items()}


@pytest.mark.parametrize('boxes, captions, expected', [
    # a scan: the lower box holds its own caption at the bottom and touches the caption of the figure above
    ([[24, 64, 267, 424], [28, 440, 270, 769]], [('19', [30, 430, 272, 449]), ('20', [30, 751, 271, 770])],
     {0: '19', 1: '20'}),
    # side captions inside the figure boxes
    ([[45, 57, 392, 217], [45, 456, 391, 614]], [('1', [46, 58, 136, 113]), ('2', [46, 457, 153, 493])],
     {0: '1', 1: '2'}),
    # captions above their figures: the one between the two boxes belongs to the lower one
    ([[100, 80, 500, 300], [100, 340, 500, 600]], [('1', [100, 60, 500, 75]), ('2', [100, 318, 500, 333])],
     {0: '1', 1: '2'}),
    # one caption under two stacked boxes goes to the box next to it
    ([[100, 80, 500, 200], [100, 210, 500, 330]], [('3', [100, 336, 500, 350])], {1: '3'}),
    # a caption beside its figure
    ([[200, 100, 500, 300]], [('4', [60, 110, 185, 160])], {0: '4'}),
    # a caption in the middle of a box is not that box's caption (the box has to be cut)
    ([[99, 370, 404, 620]], [('7', [195, 470, 310, 480])], {}),
])
def test_floats_and_captions_are_matched_one_to_one(boxes, captions, expected):
    candidates = _captions(*captions)
    assert _numbers(float_captions.assign(boxes, candidates, 'figure'), candidates) == expected


def test_table_captions_prefer_the_side_above_and_are_used_once():
    caption = [Caption('1', 'Table 1. Grid characteristics', [71, 131, 437, 142])]
    assert float_captions.assign([[62, 59, 446, 142]], caption, 'table')[0][0] == 0         # inside the bottom
    two = float_captions.assign([[62, 150, 446, 300], [62, 400, 446, 500]], caption, 'table')
    assert list(two) == [0]


def test_a_legend_below_the_box_does_not_hide_the_caption():
    box, caption = [289, 368, 530, 603], Caption('13', 'Fig. 13. Results', [288, 762, 529, 774])
    legend = [([300, y, 440, y + 12], 'Present results') for y in (617, 645, 673, 701, 729, 745)]
    matches = float_captions.assign([box], [caption], 'figure', legend)
    assert matches[0][0] == 0 and matches[0][1][3] >= 755               # the box now covers the legend
    prose = [([289, 617, 530, 757], 'Body text of the column continues here. ' * 8)]
    assert float_captions.assign([box], [caption], 'figure', prose) == {}


@pytest.mark.parametrize('text, number', [
    ('Figure 8: Accuracy against model scale.', '8'), ('Fig. 19. Distribution', '19'), ('Fig. 3 Rv bound', '3'),
    ('Figure A.2 (a) Residuals', 'a.2'), ('Figure 8 shows that accuracy rises', None),
    ('Figure 3 and Figure 4 compare', None), ('Figure 2, which is discussed later', None),
    ('Model scale (# parameters in billions)', None),
])
def test_only_caption_like_text_blocks_become_candidates(text, number):
    assert float_captions.caption_number(text, 'figure') == number


def test_model_caption_and_text_layer_block_are_one_candidate():
    model = [([60, 310, 540, 330], 'Figure 10. Occurrences against collisionmatrix size.')]
    blocks = [([60, 310, 540, 330], 'Figure 10. Occurrences against collision matrix size.'),
              ([60, 500, 540, 520], 'Figure 11. Matrix size.')]
    found = float_captions.page_captions(blocks, model, 'figure')
    assert [(c.number, c.from_layer) for c in found] == [('10', True), ('11', True)]
    assert found[0].text == model[0][1]                  # the model's reading is kept, the block gives the box
    merged = [([60, 310, 540, 700], 'Figure 10. Occurrences against collision matrix size. ' + 'Body text. ' * 30)]
    assert not float_captions.page_captions(merged, model, 'figure')[0].from_layer   # never claims extra words


def test_panel_box_nested_in_a_figure_is_not_a_second_figure():
    assert float_captions.nested_boxes([[148, 273, 357, 613], [181, 460, 351, 593]]) == {1}
    assert float_captions.nested_boxes([[0, 0, 100, 100], [0, 110, 100, 200]]) == set()
    assert len(float_captions.nested_boxes([[0, 0, 100, 100], [0, 0, 100, 100]])) == 1


def test_ruled_region_under_a_table_caption():
    caption = [108, 427, 491, 437]
    rules = [[108, 445, 516, 445], [108, 520, 516, 520], [108, 719, 516, 719], [114, 586, 299, 586]]
    assert float_captions.ruled_region(caption, rules, 792) == [108, 445, 516, 719]
    assert float_captions.ruled_region(caption, rules, 600) == [108, 445, 516, 520]     # stops at the next caption
    assert float_captions.ruled_region(caption, rules[1:], 792) is None                  # frame starts too far down
    assert float_captions.ruled_region(caption, rules[:1], 792) is None                  # one rule frames nothing


# ------------------------------------------------------------------ whole-page behaviour with a stub layout model
def _stub_item(label, text, box, caption=''):
    bbox = NS(l=box[0], t=box[1], r=box[2], b=box[3], coord_origin='TOPLEFT')
    return NS(label=label, text=text, prov=[NS(page_no=1, bbox=bbox, charspan=None)], level=None,
              caption_text=lambda doc: caption)


def _parse_page(tmp_path, draw, items):
    pdf = tmp_path / 'page.pdf'
    doc = fitz.open()
    draw(doc.new_page(width=600, height=800))
    doc.save(str(pdf))
    doc.close()
    router = ScientificDocumentRouter(config=RouterConfig(auto_repair=False))
    stub = NS(iterate_items=lambda: iter([(i, 0) for i in items]))
    router._converter = lambda ocr: NS(convert=lambda path, page_range=None: NS(document=stub))
    return router._parse_runs(fitz.open(str(pdf)), pdf, 'p', {}, [(1, 1, False)])


def test_model_linking_a_caption_to_the_wrong_figure_is_corrected(tmp_path):
    def draw(page):
        page.draw_rect(fitz.Rect(100, 160, 400, 370))
        page.insert_text((150, 395), 'Figure 8. Velocity profile in the transition region.', fontsize=9)
        page.draw_rect(fitz.Rect(100, 410, 400, 540))
        page.insert_text((150, 560), 'Figure 9. Intermittency distribution along the plate.', fontsize=9)
    items = [_stub_item('picture', '', [100, 160, 400, 370]),
             _stub_item('picture', '', [100, 410, 400, 540], caption='Figure 8. Velocity profile in the transition region.')]
    elements = _parse_page(tmp_path, draw, items)
    figures = [e for e in elements if e.element_type == 'figure']
    assert [f.figure_ref for f in figures] == ['Fig. 8', 'Fig. 9']
    assert sum('Intermittency distribution' in e.text for e in elements) == 1       # not repeated as loose text


def test_ruled_text_listing_under_a_table_caption_becomes_a_table(tmp_path):
    def draw(page):
        page.insert_text((108, 100), 'Table 10: Examples of incorrect reasoning.', fontsize=10)
        for y in (110, 170, 230):
            page.draw_line((108, y), (500, y))
        page.insert_text((112, 140), 'Question: how many apples are left in the basket?', fontsize=10)
        page.insert_text((112, 200), 'Answer: the basket holds 7 apples.', fontsize=10)
        page.insert_text((108, 300), 'The next section discusses these failures in detail.', fontsize=10)
    items = [_stub_item('text', 'Table 10: Examples of incorrect reasoning.', [108, 90, 500, 104]),
             _stub_item('text', 'Question: how many apples are left in the basket?', [112, 130, 420, 144]),
             _stub_item('text', 'Answer: the basket holds 7 apples.', [112, 190, 420, 204]),
             _stub_item('text', 'The next section discusses these failures in detail.', [108, 290, 420, 304])]
    elements = _parse_page(tmp_path, draw, items)
    table = next(e for e in elements if e.element_type == 'table')
    assert table.metadata['table_ref'] == 'Table 10' and 'holds 7 apples' in table.text
    loose = [e.text for e in elements if e.element_type != 'table']
    assert loose == ['The next section discusses these failures in detail.']


def test_figure_listed_after_the_text_below_it_is_moved_up(tmp_path):
    def draw(page):
        page.draw_rect(fitz.Rect(150, 60, 450, 260))
        page.insert_text((60, 320), 'The first paragraph of the page starts below the figure.', fontsize=10)
        page.insert_text((60, 360), 'The second paragraph follows it.', fontsize=10)
    items = [_stub_item('text', 'The first paragraph of the page starts below the figure.', [60, 310, 540, 324]),
             _stub_item('text', 'The second paragraph follows it.', [60, 350, 540, 364]),
             _stub_item('picture', '', [150, 60, 450, 260])]
    elements = _parse_page(tmp_path, draw, items)
    assert [e.element_type for e in elements] == ['figure', 'paragraph', 'paragraph']


def test_single_column_page_with_centred_floats_is_not_read_as_two_columns():
    def el(kind, *box):
        return DocumentElement(element_type=kind, text='x', page=1, bbox=list(box))
    single = [el('figure', 152, 64, 356, 221), el('figure', 148, 273, 357, 613), el('paragraph', 62, 622, 445, 646),
              el('equation', 199, 650, 433, 670), el('paragraph', 48, 675, 277, 685)]
    assert ReadingOrderGate.count_backwards(single)[1] == 0
    interleaved = [el('paragraph', 50, 100, 290, 200), el('paragraph', 320, 100, 560, 200),
                   el('paragraph', 50, 210, 290, 300), el('paragraph', 320, 210, 560, 300)]
    assert ReadingOrderGate.count_backwards(interleaved)[1] >= 1


def test_equation_number_printed_on_the_page_beats_the_one_read_from_the_image(tmp_path):
    def draw(page):
        page.insert_text((200, 114), 'n = f(x) + g(x)', fontsize=11)
        page.insert_text((480, 114), '(8)', fontsize=11)
    pdf = tmp_path / 'eq.pdf'
    doc = fitz.open()
    draw(doc.new_page(width=600, height=800))
    doc.save(str(pdf))
    doc.close()
    backend = VisionBackend(custom_caller=lambda path, prompt: 'n = f(x) + g(x) \\tag{9}')
    router = ScientificDocumentRouter(vision_backend=backend,
                                      config=RouterConfig(images_dir=tmp_path / 'img', auto_repair=False))
    stub = NS(iterate_items=lambda: iter([(_stub_item('formula', 'n = f(x) + g(x)', [195, 100, 500, 118]), 0)]))
    router._converter = lambda ocr: NS(convert=lambda path, page_range=None: NS(document=stub))
    elements = router._parse_runs(fitz.open(str(pdf)), pdf, 'p', {}, [(1, 1, False)])
    router._run_vision_jobs()
    assert [e.equation_ref for e in elements if e.element_type == 'equation'] == ['Eq. (8)']
