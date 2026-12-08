"""Cited answers: labels, sentence splitting, number checks, support checking, repair, regeneration, audit."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from bl_pipeline.rag.citations import (NOT_ANSWERED, CitationChecker, LexicalScorer, LLMJudgeScorer, NLIScorer,
                                       Source, answer_with_citations, build_cited_prompt, extract_numbers,
                                       needs_citation, number_supported, parse_labels, render, sources_from_trace,
                                       split_sentences, strip_labels, summarize)
from bl_pipeline.rag.config import RAGConfig
from bl_pipeline.rag.engine import ScientificRAG
from bl_pipeline.rag.schema import DocumentElement
from bl_pipeline.rag.token_budgeter import RetrievedFocalItem, SemanticTokenBudgeter

WORDS = lambda t: len(t.split())


def test_parse_labels_variants():
    assert parse_labels('a [S1] b [S3, S2] c [S2][S4]') == ['S1', 'S3', 'S2', 'S4']
    assert parse_labels('x [S2-S4].') == ['S2', 'S3', 'S4']
    assert parse_labels('x [S1; S5]') == ['S1', 'S5']
    assert parse_labels('ref [12] and [Smith 2001]') == []
    assert strip_labels('Onset is at Re = 400 [S1][S2].') == 'Onset is at Re = 400.'


def test_split_sentences_keeps_decimals_abbreviations_and_trailing_labels():
    text = ('Mayle et al. report onset at Tu = 2.5% [S1]. See Fig. 3 for details, e.g. the x-distribution [S2]. '
            'The value is 0.0828 [S3].\n- A bullet claim [S4]')
    assert split_sentences(text) == [
        'Mayle et al. report onset at Tu = 2.5% [S1].',
        'See Fig. 3 for details, e.g. the x-distribution [S2].',
        'The value is 0.0828 [S3].',
        '- A bullet claim [S4]']
    assert split_sentences('Onset occurs early. [S1] Then it grows [S2].') == [
        'Onset occurs early. [S1]', 'Then it grows [S2].']


def test_extract_numbers_skips_identifiers_and_references():
    values = [v for _, v, _ in extract_numbers('H12=2.59 at S2 and Re_x5, see Fig. 3 and Eq. (7); 10,000,000 and 2×10−5')]
    assert values == [2.59, 10_000_000, 2e-5]
    assert [v for _, v, _ in extract_numbers('Tu = -1.5e-3 and 163 + exp(6.91)')] == [-0.0015, 163, 6.91]


def test_number_support_allows_rounding_to_claim_precision_only():
    assert number_supported(0.08, 2, [0.0828])
    assert number_supported(400.0, 0, [400.0])
    assert not number_supported(0.09, 2, [0.0828])
    assert not number_supported(2e-5, None, [2e-4])


def test_needs_citation():
    assert needs_citation('Transition starts at Re = 400.')
    assert not needs_citation(NOT_ANSWERED)
    assert not needs_citation('The sources do not report the pressure gradient.')
    assert not needs_citation('- ')


def test_short_labels_cost_fewer_tokens_and_map_back_to_ids():
    items = [RetrievedFocalItem('6f1c2d3e-aaaa-bbbb-cccc-1234567890ab', 'mayle_1991', 'paragraph', 'needle text',
                                section_path='Introduction', page=7),
             RetrievedFocalItem('0e9d8c7b-aaaa-bbbb-cccc-1234567890ab', 'ags_1980', 'paragraph', 'other text', page=2)]
    long = SemanticTokenBudgeter(500, WORDS).pack(items, expand=False)
    short = SemanticTokenBudgeter(500, WORDS, source_labels='short').pack(items, expand=False)
    assert short.text.startswith('[S1] mayle_1991, p. 7, Introduction\nneedle text')
    assert '[S2] ags_1980, p. 2\nother text' in short.text
    assert short.handles == {'S1': items[0].item_id, 'S2': items[1].item_id}
    assert long.handles == {i.item_id: i.item_id for i in items}
    assert short.token_count < long.token_count
    with pytest.raises(ValueError):
        SemanticTokenBudgeter(500, WORDS, source_labels='long')
    with pytest.raises(ValueError):
        RAGConfig(source_labels='long')


class Dense:
    def encode(self, texts, **kwargs):
        return np.array([[1.0, float('needle' in t)] for t in texts])


class Reranker:
    def predict(self, pairs):
        return np.array([float('needle' in t) for q, t in pairs])


def _engine(labels='short'):
    rag = ScientificRAG(RAGConfig(context_budget=300, source_labels=labels), WORDS, Dense(), Reranker())
    rag.index_elements([
        DocumentElement(paper_id='mayle_1991', text='The needle onset is at Re = 400 for Tu = 3%.',
                        section_path='Results', page=7, bbox=[10.0, 20.0, 300.0, 60.0]),
        DocumentElement(paper_id='ags_1980', text='Unrelated discussion of grids.', section_path='Setup', page=2)])
    return rag


def test_engine_trace_sources_with_page_and_bbox():
    rag = _engine()
    trace = rag.retrieve('needle onset')
    assert trace['context'].startswith('[S1] mayle_1991, p. 7')
    sources = sources_from_trace(trace, {c.chunk_id: c for c in rag.chunks})
    s1 = sources['S1']
    assert s1.paper_id == 'mayle_1991' and s1.page == 7 and 'Re = 400' in s1.text
    assert s1.bbox == [10.0, 20.0, 300.0, 60.0]
    with pytest.raises(ValueError):
        sources_from_trace(_engine('uuid').retrieve('needle onset'), {})


def _sources():
    return {
        'S1': Source('S1', 'c1', 'mayle_1991', 7, 'Results', 'paragraph',
                     'Transition onset occurs at Re_theta = 400 when the turbulence intensity Tu is 3 percent.'),
        'S2': Source('S2', 'c2', 'ags_1980', 2, 'Setup', 'paragraph',
                     'The wind tunnel used a square mesh grid to generate free-stream turbulence.'),
    }


def test_checker_verdicts_numbers_and_precision():
    checker = CitationChecker(LexicalScorer(), threshold=0.6)
    answer = ('Transition onset occurs at Re_theta = 400 when Tu is 3 percent [S1][S2]. '
              'Transition onset occurs at Re_theta = 500 when Tu is 3 percent [S1]. '
              'A square mesh grid generated the turbulence. '
              'The wind tunnel used a grid [S9]. '
              'The sources do not report the pressure gradient.')
    checks = checker.check(answer, _sources())
    assert [c.verdict for c in checks] == ['supported', 'unsupported', 'uncited', 'invalid_citation', 'not_a_claim']
    assert checks[0].irrelevant_labels == ['S2']
    assert checks[1].unsupported_numbers == ['500']
    assert checks[3].invalid_labels == ['S9']
    summary = summarize(checks)
    assert summary['claims'] == 4 and summary['supported'] == 1
    assert summary['citation_recall'] == 0.25 and summary['citation_precision'] == pytest.approx(2 / 3)


def test_repair_attaches_supporting_source_and_render_flags_the_rest():
    checker = CitationChecker(LexicalScorer(), threshold=0.6)
    sources = _sources()
    checks = checker.check('The wind tunnel used a square mesh grid [S1]. Onset occurs at Re_theta = 900 [S1].', sources)
    checker.repair(checks, sources)
    assert checks[0].verdict == 'repaired' and checks[0].labels == ['S2']
    assert checks[1].verdict == 'unsupported'
    assert render(checks) == ('The wind tunnel used a square mesh grid [S2]. '
                              'Onset occurs at Re_theta = 900 [S1] [unsupported].')
    assert render(checks, 'drop') == 'The wind tunnel used a square mesh grid [S2].'


def _trace():
    return {'context': '[S1] mayle_1991, p. 7, Results\n' + _sources()['S1'].text +
                       '\n\n---\n\n[S2] ags_1980, p. 2, Setup\n' + _sources()['S2'].text,
            'source_handles': {'S1': 'c1', 'S2': 'c2'}, 'gate': {'abstain': False}}


def _chunks():
    return {cid: NS(paper_id=s.paper_id, page=s.page, section_path=s.section, element_type='paragraph',
                    content=s.text, metadata={}) for cid, s in (('c1', _sources()['S1']), ('c2', _sources()['S2']))}


def _gen(*answers):
    calls = []

    def generate(prompt):
        calls.append(prompt)
        text = answers[min(len(calls), len(answers)) - 1]
        return NS(status='ok' if text else 'error', answer=text, raw_answer=text, requested_model='m',
                  actual_model='m', usage={'total_tokens': 1})
    return generate, calls


def test_answer_regenerates_once_with_feedback_and_keeps_better_answer():
    generate, calls = _gen('Onset occurs at Re_theta = 900 [S1].',
                           'Transition onset occurs at Re_theta = 400 when Tu is 3 percent [S1].')
    out = answer_with_citations('When does onset occur?', _trace(), _chunks(), generate,
                                CitationChecker(LexicalScorer(), 0.6))
    assert out.status == 'ok' and len(calls) == 2
    assert 'Onset occurs at Re_theta = 900' in calls[1]  # feedback lists the unsupported claim
    assert out.answer == 'Transition onset occurs at Re_theta = 400 when Tu is 3 percent [S1].'
    record = out.to_dict()
    assert record['summary']['citation_recall'] == 1.0
    assert record['sources']['S1']['cited'] and not record['sources']['S2']['cited']
    assert 'text' not in record['sources']['S1']
    assert [g['purpose'] for g in record['generations']] == ['answer', 'regenerate']
    assert all(len(g['prompt_sha256']) == 64 for g in record['generations'])


def test_answer_abstains_without_checking_and_skips_llm_when_gate_abstains():
    generate, calls = _gen(NOT_ANSWERED)
    out = answer_with_citations('q', _trace(), _chunks(), generate, CitationChecker(LexicalScorer()))
    assert out.status == 'abstained' and out.answer == NOT_ANSWERED and len(calls) == 1
    generate, calls = _gen('anything [S1].')
    out = answer_with_citations('q', {**_trace(), 'gate': {'abstain': True}}, _chunks(), generate,
                                CitationChecker(LexicalScorer()))
    assert out.status == 'abstained' and calls == []
    out = answer_with_citations('q', {'context': '', 'source_handles': {}}, {}, generate, CitationChecker(LexicalScorer()))
    assert out.status == 'no_context'


def test_generation_and_checker_failures_are_reported_not_hidden():
    generate, _ = _gen('')
    out = answer_with_citations('q', _trace(), _chunks(), generate, CitationChecker(LexicalScorer()))
    assert out.status == 'generation_error' and out.answer == ''

    class Broken:
        name = 'broken'

        def score(self, pairs):
            raise RuntimeError('model missing')
    generate, _ = _gen('Onset occurs at Re_theta = 400 [S1].')
    out = answer_with_citations('q', _trace(), _chunks(), generate, CitationChecker(Broken()))
    assert out.status == 'check_error' and out.checker['error'] == 'RuntimeError'
    assert out.answer == 'Onset occurs at Re_theta = 400 [S1].'


def test_prompt_requires_labels_and_includes_feedback():
    prompt = build_cited_prompt('Q?', 'CTX', ['bad claim'])
    assert '[S2]' in prompt and NOT_ANSWERED in prompt and '- bad claim' in prompt and 'CTX' in prompt
    assert 'previous answer' not in build_cited_prompt('Q?', 'CTX')


def test_nli_scorer_uses_entailment_label_and_softmax():
    class Model:
        model = NS(config=NS(id2label={0: 'CONTRADICTION', 1: 'NEUTRAL', 2: 'ENTAILMENT'}))
        tokenizer = None

        def predict(self, pairs, convert_to_numpy=True):
            return np.array([[0.0, 0.0, 5.0] if 'yes' in p else [5.0, 0.0, 0.0] for p, c in pairs])
    scores = NLIScorer(model=Model()).score([('yes passage', 'claim'), ('no passage', 'claim')])
    assert scores[0] > 0.98 and scores[1] < 0.01


def test_nli_scorer_windows_long_passages_and_takes_best_window():
    class Tok:
        def encode(self, a, b, **kwargs):
            return (a + ' ' + b).split()

    class Model:
        model = NS(config=NS(id2label={0: 'contradiction', 1: 'entailment', 2: 'neutral'}))
        tokenizer = Tok()
        seen = []

        def predict(self, pairs, convert_to_numpy=True):
            self.seen.extend(pairs)
            return np.array([[0, 5.0, 0] if 'Key fact here.' in p else [5.0, 0, 0] for p, c in pairs])
    passage = ' '.join(f'Filler sentence number {i}.' for i in range(30)) + ' Key fact here.'
    model = Model()
    score = NLIScorer(model=model, max_length=20).score([(passage, 'claim')])[0]
    assert score > 0.98 and len(model.seen) > 1
    assert all(len(Tok().encode(p, c)) <= 20 for p, c in model.seen)


def test_llm_judge_batches_and_rejects_unusable_output():
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        n = prompt.count('CLAIM:')
        return '[' + ','.join(f'{{"i": {i}, "supported": {"true" if i % 2 else "false"}}}' for i in range(1, n + 1)) + ']'
    scores = LLMJudgeScorer(ask, batch_size=2).score([('p', 'c')] * 3)
    assert scores == [1.0, 0.0, 1.0] and len(prompts) == 2
    with pytest.raises(ValueError):
        LLMJudgeScorer(lambda p: 'I think yes').score([('p', 'c')])
