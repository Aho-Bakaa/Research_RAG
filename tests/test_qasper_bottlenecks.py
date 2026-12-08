import numpy as np
import pytest

from bl_pipeline.rag.config import RAGConfig
from bl_pipeline.rag.engine import ScientificRAG
from bl_pipeline.rag.qasper_adapter import qasper_elements
from bl_pipeline.rag.token_budgeter import SemanticTokenBudgeter
from scripts.analyze_qasper_bottlenecks import (
    attribute_failure, make_items, paired_ci, reconstruct_chunks, validate_record,
)


class Dense:
    def encode(self, texts, **kwargs):
        return np.array([[1., float('target' in text)] for text in texts])


class Reranker:
    def predict(self, pairs):
        return np.array([float('target' in text) for _, text in pairs])


def fixture_record():
    paper = {'abstract': '', 'full_text': [
        {'section_name': 'Results', 'paragraphs': ['target answer ' * 30, 'distractor text ' * 30]},
        {'section_name': 'Method', 'paragraphs': ['method definition ' * 30]}], 'figures_and_tables': []}
    config = RAGConfig(retrieval_k=3, rerank_k=3, evidence_k=1, context_budget=300)
    counter = lambda text: len(text.split())
    engine = ScientificRAG(config, counter, Dense(), Reranker())
    engine.index_elements(qasper_elements('paper', paper))
    record = {'question_id': 'q', 'paper_id': 'paper', 'question': 'target',
              'references': [{'type': 'extractive', 'answer': 'answer',
                              'evidence': [paper['full_text'][0]['paragraphs'][0]]}],
              'retrieval': engine.retrieve('target', 'paper')}
    return record, reconstruct_chunks('paper', paper), config, counter


def test_replay_reproduces_engine_and_rejects_context_drift():
    record, (_, children, parents), config, counter = fixture_record()
    validate_record(record, children, parents, config.to_dict(), counter)
    record['retrieval']['context'] += ' corruption'
    with pytest.raises(ValueError, match='did not reproduce'):
        validate_record(record, children, parents, config.to_dict(), counter)


def test_selection_is_gold_independent_and_budget_is_enforced():
    record, (_, children, parents), _, counter = fixture_record()
    for policy in ('focal', 'parent', 'parent_bm25', 'ranked_pool'):
        items = make_items(record, children, parents, policy)
        changed_gold = dict(record, references=[{'answer': 'other', 'evidence': ['nonexistent']}])
        assert items == make_items(changed_gold, children, parents, policy)
        packed = SemanticTokenBudgeter(90, counter).pack(items, record['question'])
        assert packed.token_count <= 90


def test_failure_attribution_separates_missing_source_and_packing_loss():
    record, (elements, children, _), _, _ = fixture_record()
    assert attribute_failure(record, elements, children)[0] == 'complete_in_context'
    record['retrieval']['context'] = ''
    assert attribute_failure(record, elements, children)[0] == 'context_packing'
    record['references'][0]['evidence'] = ['missing source evidence']
    assert attribute_failure(record, elements, children)[0] == 'source_missing'


def test_bootstrap_is_question_weighted_with_paper_clusters():
    rows = [{'paper_id': 'a', 'variants': {'left': {'m': 0.}, 'right': {'m': 1.}}},
            {'paper_id': 'a', 'variants': {'left': {'m': 0.}, 'right': {'m': 1.}}},
            {'paper_id': 'b', 'variants': {'left': {'m': 1.}, 'right': {'m': 1.}}}]
    result = paired_ci(rows, 'left', 'right', samples=500, seed=1)['m']
    assert result['paired_n'] == 3
    assert result['difference_right_minus_left'] == 2 / 3
    assert result['paper_cluster_95ci'] == [0., 1.]
