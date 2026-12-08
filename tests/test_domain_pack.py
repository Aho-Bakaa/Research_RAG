"""Domain packs: domain knowledge is configuration, and other fields can plug in."""
import numpy as np
import pytest

from bl_pipeline.rag.config import RAGConfig
from bl_pipeline.rag.crag_gate import RetrievalQualityGate
from bl_pipeline.rag.domain import available_packs, load_domain_pack, parse_pack
from bl_pipeline.rag.engine import ScientificRAG
from bl_pipeline.rag.structured_chunker import StructuredChunk


def test_builtin_packs_load_and_shares_sum_to_one():
    assert {'generic', 'boundary_layer_transition'} <= set(available_packs())
    for name in ('generic', 'boundary_layer_transition'):
        pack = load_domain_pack(name)
        assert abs(sum(t.target_share for t in pack.question_types) - 1) < 1e-9
    assert load_domain_pack('generic').gap_rules == ()
    assert load_domain_pack('boundary_layer_transition').symbol_normalizer() is not None


def test_invalid_packs_are_rejected(tmp_path):
    with pytest.raises(ValueError, match='Unknown domain pack'):
        load_domain_pack('no_such_field')
    base = {'name': 'x', 'question_types': [{'id': 'a', 'answer_kind': 'extractive', 'target_share': 0.5}]}
    with pytest.raises(ValueError, match='sum to'):
        parse_pack(base, tmp_path)
    with pytest.raises(ValueError, match='answer_kind'):
        parse_pack({'name': 'x', 'question_types': [{'id': 'a', 'answer_kind': 'essay', 'target_share': 1}]}, tmp_path)
    with pytest.raises(ValueError, match='Invalid regular expression'):
        parse_pack({'name': 'x', 'gap_rules': [{'query_patterns': ['('], 'evidence_pattern': 'a', 'gap': 'g'}]}, tmp_path)


def test_custom_pack_file_drives_the_gate(tmp_path):
    path = tmp_path / 'battery.yaml'
    path.write_text("""
name: battery
gap_rules:
  - id: capacity_fade
    query_patterns: ['\\bcapacity\\b']
    evidence_pattern: '\\b(fade|cycles?)\\b'
    gap: Missing cycling data
""", encoding='utf-8')
    gate = RetrievalQualityGate(domain_checks=True, domain_pack=str(path))
    missing = gate.evaluate_retrieval('What limits capacity?', [{'content': 'The cathode is NMC811.'}])
    assert missing.verdict == 'INCOMPLETE_EVIDENCE' and missing.detected_gaps == ['Missing cycling data']
    ok = gate.evaluate_retrieval('What limits capacity?', [{'content': 'Fade after 500 cycles.'}])
    assert ok.verdict == 'NO_DOMAIN_GAPS_DETECTED' and ok.is_sufficient is None
    # Boundary-layer rules do not leak into another domain.
    assert gate.evaluate_retrieval('transition onset?', [{'content': 'x'}]).verdict == 'NOT_ASSESSED'


def test_generic_pack_never_applies_physics_rules():
    gate = RetrievalQualityGate(domain_checks=True, domain_pack='generic')
    verdict = gate.evaluate_retrieval('What is the transition onset correlation?', [{'content': 'Unrelated.'}])
    assert verdict.verdict == 'NOT_ASSESSED'


def test_config_validates_pack_and_symbol_requirements():
    with pytest.raises(ValueError, match='Unknown domain pack'):
        RAGConfig(domain_pack='nope')
    with pytest.raises(ValueError, match='symbol dictionary'):
        RAGConfig(domain_pack='generic', normalize_symbols=True)
    assert RAGConfig(domain_pack='boundary_layer_transition', normalize_symbols=True).normalize_symbols


class Dense:
    def encode(self, texts, **kwargs):
        return np.asarray([[1., 0.] for _ in texts])


class Ranker:
    def predict(self, pairs):
        return np.zeros(len(pairs))


def _rag(normalize):
    rag = ScientificRAG(RAGConfig(retrieval_k=2, rerank_k=2, evidence_k=1, domain_pack='boundary_layer_transition',
                                  normalize_symbols=normalize), lambda t: len(t.split()), Dense(), Ranker())
    parent = StructuredChunk(chunk_id='p', parent_id=None, paper_id='a', section_path='S', element_type='parent',
                             content='x')
    kids = [StructuredChunk(chunk_id=c, parent_id='p', paper_id='a', section_path='S', element_type='paragraph',
                            content=t) for c, t in (('fsti', 'Onset moves upstream as FSTI rises.'),
                                                    ('other', 'The plate has a sharp leading edge.'))]
    rag.index_chunks([parent] + kids)
    return rag


def test_symbol_normalization_lets_bm25_match_aliases():
    query = 'How does turbulence intensity move onset?'
    plain, normalized = _rag(False), _rag(True)
    assert 'FSTI' in plain._lexical_texts[0]
    assert plain._lexical_query(query) == query
    # "turbulence intensity" (query) and "FSTI" (document) meet at the canonical "Tu".
    assert 'Tu' in normalized._lexical_query(query).split()
    assert 'Tu' in normalized._lexical_texts[0].split()
    assert 'Tu' not in plain._lexical_texts[0].split()
