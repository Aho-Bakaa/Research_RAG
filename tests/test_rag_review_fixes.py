"""Regression tests for review 783e9a9: genuine ranking/budget/provenance failures."""
import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bl_pipeline.rag.config import RAGConfig
from bl_pipeline.rag.crag_gate import RetrievalQualityGate
from bl_pipeline.rag.dependency_bundler import ScientificDependencyBundler
from bl_pipeline.rag.encoder_budget import split_to_fit
from bl_pipeline.rag.engine import ScientificRAG
from bl_pipeline.rag.evidence_selector import SupportingEvidenceSelector
from bl_pipeline.rag.mmr import select_diverse_chunks_mmr
from bl_pipeline.rag.structured_chunker import StructuredChunk, StructurePreservingChunker
from bl_pipeline.rag.token_budgeter import RetrievedFocalItem, SemanticTokenBudgeter


def test_complete_reference_checks_all_annotations_with_iterator_input():
    from bl_pipeline.rag.stage_wise_benchmark import complete_reference
    assert complete_reference(iter(['second annotation']), [{'missing'}, {'second annotation'}])


class Dense:
    def encode(self, texts, **kwargs):
        return np.asarray([[1., 0.] for _ in texts])


class Ranker:
    def predict(self, pairs):
        return np.asarray([10. if 'See Table' in text or 'General background' in text else 0.
                           for query, text in pairs])


def chunk(cid, text, kind='paragraph', section='Results'):
    return StructuredChunk(chunk_id=cid, parent_id='parent', paper_id='paper',
                           section_path=section, element_type=kind, content=text,
                           metadata={'source_evidence': [text]})


def engine(chunks, **config):
    rag = ScientificRAG(RAGConfig(retrieval_k=10, rerank_k=10, evidence_k=1, **config),
                        lambda text: len(text.split()), Dense(), Ranker())
    parent = chunk('parent', '\n\n'.join(c.content for c in chunks), 'parent')
    parent.parent_id = None
    rag.index_chunks([parent] + chunks)
    return rag


def test_mmr_reorders_full_pool_before_budgeting():
    candidates = [{'id': 'a', 'score': 1}, {'id': 'duplicate', 'score': .99},
                  {'id': 'different', 'score': .98}]
    ordered = select_diverse_chunks_mmr(candidates, [[1, 0], [1, 0], [0, 1]], 3, .5)
    assert [c['id'] for c in ordered] == ['a', 'different', 'duplicate']


def test_mmr_changes_admitted_context_under_binding_budget():
    chunks = [chunk('a', 'duplicate repeated result'), chunk('b', 'duplicate repeated second'),
              chunk('c', 'diverse independent finding')]
    rag = engine(chunks, context_budget=20, context_policy='reranked_pool_fill', sparse_rrf_weight=0)
    rag.vectors = np.array([[1., 0.], [1., 0.], [0., 1.]])
    rag.reranker = SimpleNamespace(predict=lambda pairs: np.array([1., .99, .98]))
    baseline = rag.retrieve('unrelated')
    rag.config = replace(rag.config, context_policy='mmr_pool_fill', mmr_lambda=.5)
    diverse = rag.retrieve('unrelated')
    assert 'repeated second' in baseline['context'] and 'independent finding' not in baseline['context']
    assert 'independent finding' in diverse['context'] and 'repeated second' not in diverse['context']


@pytest.mark.parametrize('text', ['longword ' * 300 + '. Next sentence.', 'x' * 1000])
def test_split_enforces_limit_and_preserves_every_character(text):
    parts = split_to_fit(text, lambda part: len(part) + 30 <= 120)
    assert ''.join(parts) == text
    assert all(len(part) + 30 <= 120 for part in parts)
    with pytest.raises(ValueError, match='prefix/query'):
        split_to_fit(text, lambda part: len(part) + 130 <= 120)


@pytest.mark.parametrize('kind', ['paragraph', 'figure', 'table', 'equation', 'code'])
def test_all_modalities_use_encoder_counter_not_reader_counter(kind):
    rag = ScientificRAG(RAGConfig(max_encoder_tokens=120), lambda text: 1,
                        Dense(), Ranker(), encoder_token_counter=len)
    original = chunk('child', 'x' * 1000, kind)
    parent = chunk('parent', original.content, 'parent'); parent.parent_id = None
    rag.index_chunks([parent, original])
    assert len(rag.chunks) > 1
    assert all(len(rag._embedding_text(c)) <= 120 for c in rag.chunks)
    assert all(c.metadata['full_source_text'] == original.content for c in rag.chunks)


def test_reranker_counts_query_and_special_tokens_and_windows_document():
    class Tokenizer:
        def encode(self, first, second, **kwargs):
            return list(range(len(first) + len(second) + 3))
    class CheckedRanker:
        tokenizer = Tokenizer()
        max_length = 90
        def predict(self, pairs):
            assert all(len(q) + len(d) + 3 <= 90 for q, d in pairs)
            return np.asarray([float('answer' in d) for q, d in pairs])
    rag = engine([chunk('child', 'x ' * 90 + 'answer')], context_budget=500)
    rag.reranker = CheckedRanker()
    scores, count = rag._rerank('question ' * 3, [0])
    assert count > 1 and scores.tolist() == [1.]


def test_reindexing_same_input_chunks_is_stable_and_does_not_mutate_parents():
    parent = chunk('parent', 'parent text', 'parent'); parent.parent_id = None
    child = chunk('child', 'x' * 1000)
    rag = ScientificRAG(RAGConfig(max_encoder_tokens=120), lambda text: 1,
                        Dense(), Ranker(), encoder_token_counter=len)
    first = [c.chunk_id for c in rag.index_chunks([parent, child])]
    second = [c.chunk_id for c in rag.index_chunks([parent, child])]
    assert first == second
    assert parent.chunk_id == 'parent' and child.parent_id == 'parent'


def test_dependency_closure_is_transitive_and_cycle_safe():
    chunks = [chunk('f', 'See Table 1.', section='A'),
              chunk('table', 'Table 1: Equation (2) supplies values.', 'figure', 'B'),
              chunk('eq', 'Equation (2) uses Table 1.', 'equation', 'C')]
    proposal = ScientificDependencyBundler(chunks).propose_bundles([chunks[0]], 'values')[0]
    assert {l['target_chunk_id'] for l in proposal['links']} == {'table', 'eq'}


def test_dependency_bundle_rejects_whole_unit_and_diagnostics_are_delivered():
    chunks = [chunk('f', 'See Table 1.', section='A'),
              chunk('table', 'Table 1: ' + 'measurement ' * 100, 'figure', 'B')]
    small = engine(chunks, context_budget=40, context_policy='dependency_bundle').retrieve('Table 1')
    # The oversized dependency is rejected whole, but the retrieved passage stays.
    assert 'See Table 1.' in small['context'] and 'measurement' not in small['context']
    assert not small['dependency_diagnostics']['admitted_links']
    assert small['dependency_diagnostics']['dropped_infeasible_links']
    large = engine(chunks, context_budget=200, context_policy='dependency_bundle').retrieve('Table 1')
    assert large['dependency_diagnostics']['admitted_links']
    assert all(link['target_text'] in large['context']
               for link in large['dependency_diagnostics']['admitted_links'])
    assert large['context_tokens'] <= 200


def test_shuffled_control_matches_lengths_or_explicitly_excludes_bundle():
    chunks = [chunk('f', 'See Table 1.', section='A'),
              chunk('t', 'Table 1: measured values.', 'figure', 'B'),
              chunk('random', 'Four unrelated control words.', section='C')]
    bundler = ScientificDependencyBundler(chunks, token_counter=lambda text: len(text.split()))
    shuffled = bundler.propose_bundles([chunks[0]], 'values', mode='shuffled')[0]
    assert not shuffled['unmatched_control_ids']
    assert shuffled['links'][0]['target_chunk_id'] == 'random'
    assert shuffled['links'][0]['token_cost'] == 4
    unmatched = ScientificDependencyBundler(chunks[:2]).propose_bundles([chunks[0]], 'values', mode='shuffled')[0]
    assert unmatched['unmatched_control_ids'] == ['t']


def test_visible_rank_six_can_be_cited():
    candidates = [(chunk(str(i), f'paragraph {i}'), 1.) for i in range(6)]
    selector = SupportingEvidenceSelector(policy='paragraph_calibrated')
    _, delivered, _ = selector.select_evidence('paragraph', candidates, candidates[:5], 'paragraph 5')
    assert delivered == ['paragraph 5']


def test_out_of_pool_dependency_can_be_cited_without_gold():
    focal = chunk('f', 'See Table 1.', section='A')
    table = chunk('t', 'Table 1: The measured result is 42.', 'figure', 'B')
    parent = chunk('parent', focal.content + '\n\n' + table.content, 'parent'); parent.parent_id = None
    rag = ScientificRAG(RAGConfig(retrieval_k=1, rerank_k=1, evidence_k=1,
        sparse_rrf_weight=0, context_policy='dependency_bundle',
        evidence_selection_policy='paragraph_calibrated'), lambda text: len(text.split()), Dense(), Ranker())
    rag.index_chunks([parent, focal, table])
    rag.reranker = SimpleNamespace(predict=lambda pairs: np.array([
        11. if 'measured' in text else 10. for _, text in pairs]))
    result = rag.retrieve('result')
    assert len(result['rankings']['reranked']) == 1
    assert table.content in result['delivered_evidence']
    assert result['selection_trace']['citation_reranker_windows'] == 1


def test_domain_checks_are_opt_in_and_inspect_delivered_context():
    question = 'What is the transition onset correlation?'
    contents = [{'content': 'Only instruments are described.', 'rerank_score': -100}]
    assert RetrievalQualityGate().evaluate_retrieval(question, contents).is_sufficient is None
    assert RetrievalQualityGate(domain_checks=True).evaluate_retrieval(question, contents).verdict == 'INCOMPLETE_EVIDENCE'
    rag = engine([chunk('c', contents[0]['content'])], domain_checks=True)
    assert rag.retrieve(question)['gate']['verdict'] == 'INCOMPLETE_EVIDENCE'


def test_missing_qdrant_does_not_silently_accept_persistent_location(monkeypatch, tmp_path):
    import bl_pipeline.rag.qdrant_store as module
    monkeypatch.setattr(module, '_HAS_QDRANT', False)
    for location in (tmp_path / 'db', 'https://example.invalid'):
        with pytest.raises(ImportError, match='persistent'):
            module.QdrantMultiTrackStore(location)
    assert module.QdrantMultiTrackStore(':memory:').client is not None


def test_loader_follows_scroll_cursor():
    class Client:
        def scroll(self, collection, offset=None, **kwargs):
            if collection == 'parent':
                return [SimpleNamespace(id='parent', payload={'chunk_id': 'parent', 'paper_id': 'paper'})], None
            i = offset or 0
            return [SimpleNamespace(id=str(i), payload={'chunk_id': str(i), 'parent_id': 'parent',
                    'paper_id': 'paper', 'content': f'paragraph {i}'})], i+1 if i < 2 else None
    rag = engine([])
    assert rag.load_from_qdrant(SimpleNamespace(client=Client()), tracks=['text']) == 3
    assert {c.content for c in rag.chunks} == {'paragraph 0', 'paragraph 1', 'paragraph 2'}


def test_oracle_run_is_quarantined(monkeypatch, tmp_path):
    from bl_pipeline.rag.run_stage_wise_qasper import parse_args, run
    gold = 'The accuracy is seventy percent.'
    dataset = {'paper': {'abstract': 'General background.', 'full_text': [
        {'section_name': 'Results', 'paragraphs': [gold]}], 'qas': [{'question_id': 'q',
        'question': 'What is the accuracy?', 'answers': [{'answer': {'unanswerable': False,
        'extractive_spans': ['seventy percent'], 'free_form_answer': '', 'yes_no': None, 'evidence': [gold]}}]}]}}
    path = tmp_path / 'data.json'; path.write_text(json.dumps(dataset))
    out = tmp_path / 'run'
    monkeypatch.setattr(sys, 'argv', ['review', '--dev_path', str(path), '--output_dir', str(out),
        '--tokenizer', 'approx:subword', '--context_policy', 'dependency_bundle', '--dependency_mode', 'oracle'])
    rag = ScientificRAG(RAGConfig(context_policy='dependency_bundle', dependency_mode='oracle'),
                        lambda text: len(text.split()), Dense(), Ranker())
    report = run(parse_args(), pipeline=rag, token_counter=lambda text: len(text.split()))
    assert report['evaluation_condition'] == 'oracle_dependency_diagnostic'
    assert report['gold_assisted'] and report['evidence_f1'] is None and report['retrieval'] is None
    assert not (out / 'predictions.jsonl').exists()
    assert (out / 'diagnostic_predictions.jsonl').exists()
