from dataclasses import replace
import numpy as np
import pytest
from bl_pipeline.rag.config import RAGConfig
from bl_pipeline.rag.engine import ScientificRAG
from bl_pipeline.rag.run_stage_wise_qasper import qasper_elements


class Dense:
    def __init__(self): self.calls = 0
    def encode(self, texts, **kwargs):
        self.calls += 1
        return np.ones((len(texts), 2))


class Ranker:
    def __init__(self): self.calls = 0
    def predict(self, pairs):
        self.calls += 1
        return np.arange(len(pairs), 0, -1, dtype=float)


def make_rag():
    dense, ranker = Dense(), Ranker()
    rag = ScientificRAG(RAGConfig(), lambda text:len(text.split()), dense, ranker)
    rag.index_elements(qasper_elements('p', {'abstract': 'Introduction to the experiment.',
        'full_text': [{'section_name':'Results', 'paragraphs':['The result was forty two.']}]}))
    return rag, dense, ranker


def test_variants_share_one_ranking_without_mutating_configuration():
    rag, dense, ranker = make_rag()
    original = rag.config
    policies = ('parent_expansion','reranked_pool_fill','mmr_pool_fill','dependency_bundle')
    result = rag.retrieve_variants('What result?', {p:replace(original,context_policy=p) for p in policies}, 'p')
    assert dense.calls == 2  # Index plus one query embedding.
    assert ranker.calls == 1
    assert rag.config is original
    assert all(r['rankings'] == result['parent_expansion']['rankings'] for r in result.values())
    for policy in policies:
        assert result[policy]['context_policy'] == policy


def test_variants_reject_changed_retrieval_or_oracle():
    rag, _, _ = make_rag()
    with pytest.raises(ValueError, match='retrieval'):
        rag.retrieve_variants('q', {'bad':replace(rag.config, sparse_rrf_weight=.2)})
    with pytest.raises(ValueError, match='oracle'):
        rag.retrieve_variants('q', {'bad':replace(rag.config,dependency_mode='oracle')})


def test_empty_scope_has_consistent_trace_for_all_variants():
    rag, _, ranker = make_rag()
    result = rag.retrieve_variants('q', {'pool':replace(rag.config,context_policy='reranked_pool_fill')}, 'missing')
    assert not result['pool']['context'] and result['pool']['gate']['abstain']
    assert result['pool']['selection_trace']['visible_evidence'] == []
    assert ranker.calls == 0
