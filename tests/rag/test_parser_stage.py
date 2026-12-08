"""Parsing stage: triage-driven OCR routing, branch helpers, vision backend, reading-order gate, ingestion CLI."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from bl_pipeline.rag.llm_client import _message_content, generate
from bl_pipeline.rag.parsers.formula_reconciler import FormulaReconciler
from bl_pipeline.rag.parsers.quality_gates import ReadingOrderGate
from bl_pipeline.rag.parsers.router import (
    RouterConfig, ScientificDocumentRouter, _duplicates_existing, _iou, _page_runs, _top_left_bbox,
    reflow, text_agreement)
from bl_pipeline.rag.parsers.vision import VisionBackend
from bl_pipeline.rag.schema import (CanonicalFigure, DocumentElement, ElementType, PageMode, PageTriageResult)
from bl_pipeline.rag.structured_chunker import StructurePreservingChunker

ROOT = Path(__file__).resolve().parents[2]
SMALL_DIGITAL_PDF = ROOT / 'data/corpus_50/furst_straka_prihoda_simurda_2013.pdf'


def triage(mode):
    return PageTriageResult(page_num=1, page_mode=mode, confidence=0.9, text_density=2.0, image_coverage=0.1,
                            vector_density=0.0, text_layer_quality=1.0, raster_resolution_dpi=72.0)


# ------------------------------------------------------------------ Stage 0 routing and helpers
def test_ocr_decision_follows_triage_and_config_overrides():
    auto = ScientificDocumentRouter()
    assert not auto.needs_ocr(triage(PageMode.DIGITAL))
    assert auto.needs_ocr(triage(PageMode.HYBRID)) and auto.needs_ocr(triage(PageMode.SCANNED))
    assert ScientificDocumentRouter(config=RouterConfig(ocr_mode='always')).needs_ocr(triage(PageMode.DIGITAL))
    assert not ScientificDocumentRouter(config=RouterConfig(ocr_mode='never')).needs_ocr(triage(PageMode.SCANNED))


def test_page_runs_group_contiguous_pages_by_ocr_decision():
    assert _page_runs({1: False, 2: False, 3: True, 4: True, 5: False, 7: False}) == [
        (1, 2, False), (3, 4, True), (5, 5, False), (7, 7, False)]
    assert _page_runs({}) == []


def test_reflow_and_agreement():
    assert reflow('inter-\nmittent flow in a\nboundary layer') == 'intermittent flow in a boundary layer'
    assert text_agreement('Re  Theta = 5', 're theta=5') == 1.0
    assert text_agreement('', 'x') == 0.0 and text_agreement('abc', 'xyz') < 0.2


def test_bbox_conversion_handles_both_origins():
    bottom_left = NS(coord_origin='CoordOrigin.BOTTOMLEFT', l=10, r=50, t=700, b=650)
    top_left = NS(coord_origin='CoordOrigin.TOPLEFT', l=10, r=50, t=92, b=142)
    assert _top_left_bbox(bottom_left, 792) == [10.0, 92.0, 50.0, 142.0]
    assert _top_left_bbox(top_left, 792) == [10.0, 92.0, 50.0, 142.0]


def test_duplicate_detection_only_for_floats_and_equations():
    fig = DocumentElement(element_type='figure', page=2, bbox=[10, 10, 100, 100])
    twin = DocumentElement(element_type='figure', page=2, bbox=[11, 11, 101, 101])
    other_page = DocumentElement(element_type='figure', page=3, bbox=[10, 10, 100, 100])
    para = DocumentElement(element_type='paragraph', page=2, bbox=[10, 10, 100, 100])
    assert _iou(fig.bbox, twin.bbox) > 0.8
    assert _duplicates_existing(twin, [fig]) and not _duplicates_existing(other_page, [fig])
    assert not _duplicates_existing(para, [DocumentElement(element_type='paragraph', page=2, bbox=[10, 10, 100, 100])])


def test_prose_bleed_is_recognised_in_reconstructed_equations():
    looks = ScientificDocumentRouter.looks_like_prose
    assert not looks(r'F_{onset} = \max(F_{onset2} - F_{onset3}, 0)')
    assert not looks(r'Re_{\theta t} = 331.50[Tu - 0.5658]^{-0.671}F(\lambda_{\theta})')
    assert looks('follows:functionsboundary layer. The destruction relaminarization source is determined')


# ------------------------------------------------------------------ reconciler and gates
def test_unreliable_native_text_is_replaced_by_valid_vision_latex_but_reliable_native_wins():
    rec = FormulaReconciler()
    raw = 'Fonset3 max\n1 RT\n2:5\n3\n; 0'
    vision = r'F_{onset3} = \max\left(1 - \left(\frac{R_T}{2.5}\right)^3, 0\right)'
    swapped = rec.reconcile(native_text=raw, vlm_text=vision, native_reliable=False)
    assert swapped.best_source == 'vlm_fallback' and 'frac' in swapped.best_latex
    kept = rec.reconcile(native_text=r'R_T = \frac{\rho k}{\mu \omega}', vlm_text=vision, native_reliable=True)
    assert kept.best_source == 'native_glyph'


def column_page(order):
    boxes = {'L1': [50, 100, 290, 150], 'L2': [50, 160, 290, 210], 'R1': [310, 100, 550, 150], 'R2': [310, 160, 550, 210]}
    return [DocumentElement(element_type='paragraph', page=1, bbox=boxes[k], text=k) for k in order]


def test_reading_order_gate_accepts_column_order_and_flags_interleaving():
    gate = ReadingOrderGate()
    good = gate.evaluate_reading_order(column_page(['L1', 'L2', 'R1', 'R2']))
    bad = gate.evaluate_reading_order(column_page(['L1', 'R1', 'L2', 'R2']))
    assert good.passed and good.score == 1.0
    assert not bad.passed and bad.score < 0.85


def test_full_width_element_splits_bands():
    title = DocumentElement(element_type='heading', page=1, bbox=[50, 40, 550, 80], text='T')
    abstract = DocumentElement(element_type='paragraph', page=1, bbox=[50, 400, 550, 460], text='wide')
    body = column_page(['L1', 'L2', 'R1', 'R2'])
    ok = ReadingOrderGate().evaluate_reading_order([title, *body, abstract])
    assert ok.passed


# ------------------------------------------------------------------ vision backend
def test_vision_backend_disabled_custom_cache_and_failure(tmp_path):
    png = tmp_path / 'f.png'
    png.write_bytes(b'\x89PNG fake')
    assert VisionBackend().analyze_crop(png, 'p') is None and not VisionBackend().enabled
    calls = []
    backend = VisionBackend(custom_caller=lambda path, prompt: calls.append(prompt) or 'A line plot.', cache_dir=tmp_path / 'c')
    assert backend.describe_figure(png, 'Fig. 1 caption') == 'A line plot.'
    assert backend.describe_figure(png, 'Fig. 1 caption') == 'A line plot.'
    assert len(calls) == 1 and backend.cache_hits == 1 and 'Fig. 1 caption' in calls[0]
    broken = VisionBackend(custom_caller=lambda *_: 1 / 0)
    assert broken.describe_figure(png, 'x') is None and broken.errors == ['custom_caller:ZeroDivisionError']
    assert VisionBackend(custom_caller=lambda *_: 'UNREADABLE').transcribe_equation(png) is None
    assert VisionBackend(custom_caller=lambda *_: '$$x^2$$').transcribe_equation(png) == 'x^2'
    assert VisionBackend(custom_caller=lambda *_: 'x').analyze_crop(tmp_path / 'missing.png', 'p') is None


def test_vision_request_carries_the_image_to_an_openai_compatible_client(tmp_path):
    seen = {}

    class Completions:
        def create(self, **kwargs):
            seen.update(kwargs)
            msg = NS(content='A schematic of a wind tunnel.')
            return NS(choices=[NS(message=msg, finish_reason='stop')], model='m', usage=None)

    client = NS(chat=NS(completions=Completions()))
    png = tmp_path / 'f.png'
    png.write_bytes(b'\x89PNG data')
    backend = VisionBackend('gemini', client=client, rpm=None, min_interval=0.0, sleep=lambda s: None)
    assert backend.describe_figure(png, 'Fig. 3') == 'A schematic of a wind tunnel.'
    content = seen['messages'][0]['content']
    assert content[0]['type'] == 'text' and content[1]['image_url']['url'].startswith('data:image/png;base64,')
    assert seen['model'] == 'gemini-3.5-flash-lite'
    assert _message_content('plain', None) == 'plain'
    result = generate(client, 'm', 'q', images=[b'x'])
    assert result.status == 'ok'


def test_vision_http_failure_returns_none_and_records_error(tmp_path):
    class Completions:
        def create(self, **kwargs):
            raise ValueError('bad request')

    png = tmp_path / 'f.png'
    png.write_bytes(b'x')
    backend = VisionBackend('gemini', client=NS(chat=NS(completions=Completions())), rpm=None, min_interval=0.0,
                            sleep=lambda s: None)
    assert backend.describe_figure(png, '') is None and backend.errors and 'error' in backend.errors[0]


def test_figure_chunk_contains_the_vision_description():
    fig = DocumentElement(paper_id='p', element_type='figure', section_path='Results', caption='Fig. 1 Skin friction',
                          figure_ref='Fig. 1', text='[PLOT]\nCaption: Fig. 1 Skin friction',
                          canonical_figure=CanonicalFigure(vlm_description='Cf falls from 0.006 to 0.003 as Re_x grows.'))
    para = DocumentElement(paper_id='p', element_type='paragraph', section_path='Results', text='Intro text ' * 20)
    chunks = StructurePreservingChunker().chunk_elements([para, fig], paper_id='p')
    figure_chunk = next(c for c in chunks if c.element_type == 'figure')
    assert 'Cf falls from 0.006 to 0.003' in figure_chunk.content and 'Caption: Fig. 1 Skin friction' in figure_chunk.content


# ------------------------------------------------------------------ end to end on a real PDF
def fake_vision(path, prompt):
    return r'x = \frac{a}{b}' if 'LaTeX' in prompt else 'A line plot of Cf versus Re_x with two curves.'


@pytest.fixture(scope='module')
def parsed(tmp_path_factory):
    out = tmp_path_factory.mktemp('parse')
    backend = VisionBackend(custom_caller=fake_vision, cache_dir=out / 'vc')
    router = ScientificDocumentRouter(vision_backend=backend, config=RouterConfig(images_dir=out / 'img'))
    elements, report = router.parse_pdf(SMALL_DIGITAL_PDF, paper_id='furst')
    return elements, report, out, backend


def test_router_end_to_end_figures_equations_and_certificate(parsed):
    elements, report, out, backend = parsed
    types = {e.element_type for e in elements if not e.suppressed}
    assert {'heading', 'paragraph', 'figure', 'equation'} <= types
    figures = [e for e in elements if e.element_type == 'figure' and not e.metadata.get('decorative')]
    assert figures
    for fig in figures:
        crop = Path(fig.canonical_figure.image_crop_path)
        assert crop.exists() and crop.stat().st_size > 500
        assert 'Description: A line plot of Cf versus Re_x' in fig.text
    hard = [e for e in elements if e.element_type == 'equation' and e.metadata.get('classification') == 'hard']
    for e in hard:
        # the stub's LaTeX is unrelated to the glyph text: it is used, or (when native and neural agree with each
        # other and the vision answer disagrees with both) ignored as a likely hallucination and the equation stays
        # flagged for vision. Either way the outcome must be explicit.
        ignored = any('hallucination' in note for note in e.metadata['reconciliation_notes'])
        assert (e.metadata.get('latex_source') == 'vision' and not e.metadata['needs_vision']) or (
            ignored and e.metadata['needs_vision'])
    assert {'certified', 'quality_pass_rate_pct', 'reading_order_score', 'page_modes', 'ocr_pages', 'repairs',
            'vision_calls', 'certification_failures', 'text_coverage', 'reading_order_violation_rate'} <= set(report)
    assert report['certified'] == (not report['certification_failures'])
    assert report['vision_calls'] == backend.calls and report['ocr_pages'] == []
    assert all(0.0 <= e.confidence.overall_confidence <= 1.0 for e in elements)
    # reading order is a strict sequence and every figure keeps its caption text
    assert [e.reading_order for e in elements] == list(range(len(elements)))
    assert any(e.caption for e in figures)


def test_equation_without_vision_is_flagged_not_silently_trusted():
    router = ScientificDocumentRouter(config=RouterConfig(images_dir=None, auto_repair=False))
    elements, _ = router.parse_pdf(SMALL_DIGITAL_PDF, paper_id='furst')
    unreliable = [e for e in elements if e.element_type == 'equation' and e.metadata.get('needs_vision')]
    assert all(e.metadata.get('latex_source') != 'rule_based_reconstructor' for e in unreliable)
    reliable = [e for e in elements if e.element_type == 'equation' and not e.metadata.get('needs_vision')]
    assert all(e.metadata['latex_source'] == 'rule_based_reconstructor' for e in reliable)


def test_ingest_cli_writes_artifacts_skips_unchanged_and_strict_withholds(tmp_path, capsys, monkeypatch):
    sys.path.insert(0, str(ROOT / 'scripts'))
    import ingest_pdfs
    out = tmp_path / 'parsed'
    args = ['--pdf_dir', str(SMALL_DIGITAL_PDF.parent), '--out', str(out), '--papers', SMALL_DIGITAL_PDF.stem]
    assert ingest_pdfs.main(args) in (0, 1)
    data = json.loads((out / f'{SMALL_DIGITAL_PDF.stem}.elements.json').read_text(encoding='utf-8'))
    assert data['elements'] and data['source_sha256'] and 'certified' in data['report']
    assert 'element_results' not in data['report']
    summary = json.loads((out / 'ingest_summary.json').read_text(encoding='utf-8'))
    assert summary[0]['paper_id'] == SMALL_DIGITAL_PDF.stem and 'counts' in summary[0]
    capsys.readouterr()
    ingest_pdfs.main(args)
    assert 'up to date' in capsys.readouterr().out
    # the produced file feeds the RAG directly
    rows = [DocumentElement.from_dict(e) for e in data['elements']]
    assert rows and all(r.paper_id == SMALL_DIGITAL_PDF.stem for r in rows)
    with pytest.raises(SystemExit):
        ingest_pdfs.main(['--pdf_dir', str(SMALL_DIGITAL_PDF.parent), '--out', str(out), '--papers', 'nope'])


def test_symbol_font_private_use_characters_become_unicode():
    from bl_pipeline.rag.parsers.scientific_normalizer import normalize_scientific_text
    assert normalize_scientific_text('Re = 5  0.1,  and u/y') == 'Reθ = 5 ± 0.1, γ and ∂u/∂y'
    assert normalize_scientific_text('plain text stays') == 'plain text stays'
