"""Retrieval wiring: payload filters, Qdrant-backed dense search, query routing, pool dedup, parent-section ranking."""
import numpy as np
import pytest

from bl_pipeline.rag.config import RAGConfig
from bl_pipeline.rag.dedup import drop_near_duplicates
from bl_pipeline.rag.engine import ScientificRAG
from bl_pipeline.rag.qdrant_store import QdrantMultiTrackStore
from bl_pipeline.rag.router import QueryRouter, chunk_boost, track_of
from bl_pipeline.rag.schema import DocumentElement

FEATURES = ('needle', 'alpha', 'beta', 'equation', 'figure')


class UnitDense:
    """Deterministic unit vectors over a few keywords plus a bias, so cosine == dot product."""
    max_seq_length = 512

    def encode(self, texts, **kwargs):
        rows = []
        for text in texts:
            low = text.lower()
            v = np.array([float(low.count(f)) for f in FEATURES] + [0.5])
            rows.append(v / np.linalg.norm(v))
        return np.array(rows)


class Reranker:
    def predict(self, pairs):
        return np.array([float(t.lower().count('needle')) for _, t in pairs])


def engine(store=None, **config):
    return ScientificRAG(RAGConfig(context_budget=400, **config), lambda t: len(t.split()), UnitDense(), Reranker(),
                         store=store)


def para(paper, text, section='Results', **kw):
    return DocumentElement(paper_id=paper, text=text, section_path=section, element_type='paragraph', **kw)


def corpus():
    return [
        para('a', 'alpha needle first finding about the boundary', 'Intro'),
        para('a', 'beta unrelated sentence about something else', 'Intro'),
        DocumentElement(paper_id='a', element_type='equation', text='needle = alpha + beta equation',
                        equation_ref='Eq. (3)', section_path='Method'),
        DocumentElement(paper_id='a', element_type='equation', text='needle = beta equation two',
                        equation_ref='Eq. (4)', section_path='Method'),
        para('b', 'alpha needle second paper finding', 'Results'),
        DocumentElement(paper_id='b', element_type='figure', text='Figure 1: needle figure caption alpha',
                        figure_ref='Fig. 1', section_path='Results'),
    ]


def ids(trace, name='hybrid'):
    return [r['chunk_id'] for r in trace['rankings'][name]]


def test_filters_restrict_element_type_section_and_paper():
    rag = engine()
    rag.index_elements(corpus())
    only_eq = rag.retrieve('needle alpha', filters={'element_type': 'equation'})
    by_id = {c.chunk_id: c for c in rag.chunks}
    assert only_eq['rankings']['hybrid'] and all(by_id[i].element_type == 'equation' for i in ids(only_eq))
    scoped = rag.retrieve('needle alpha', filters={'section_path': ['Intro'], 'paper_id': 'a'})
    assert all(by_id[i].section_path == 'Intro' and by_id[i].paper_id == 'a' for i in ids(scoped))
    assert rag.retrieve('needle', filters={'element_type': 'table'})['rankings']['hybrid'] == []


def test_store_backed_dense_matches_in_memory_and_persists_tracks():
    plain = engine()
    plain.index_elements(corpus())
    store = QdrantMultiTrackStore(':memory:', vector_size=len(FEATURES) + 1)
    backed = engine(store=store)
    backed.index_elements(corpus())
    for query, flt in [('needle alpha', None), ('needle', {'element_type': 'equation'}), ('alpha', {'paper_id': 'b'})]:
        a, b = plain.retrieve(query, filters=flt), backed.retrieve(query, filters=flt)
        assert [x['evidence'] for x in a['rankings']['dense']] == [x['evidence'] for x in b['rankings']['dense']]
        assert a['context'] == b['context']
    assert store.search('equation', [1, 1, 1, 1, 1, 1], limit=5)
    assert store.search('figure', [1, 1, 1, 1, 1, 1], limit=5)
    assert store.search('parent', [1, 1, 1, 1, 1, 1], limit=5)


def test_store_dimension_mismatch_is_rejected():
    with pytest.raises(ValueError, match='vector_size'):
        engine(store=QdrantMultiTrackStore(':memory:', vector_size=3)).index_elements(corpus())


def test_query_router_tracks_and_references():
    router = QueryRouter()
    route = router.route_query('What does Eq. (3) say about the needle?')
    assert route.target_equation_ref == '3' and 'equation' in route.primary_tracks
    fig = router.route_query('Show the plot in Fig. 2')
    assert fig.target_figure_ref == '2' and fig.track_weights['figure'] > 1.0
    assert track_of('equation') == 'equation' and track_of('paragraph') == 'text' and track_of('heading') == 'text'
    assert router.route_query('plain question about something').track_weights['text'] == 1.0


def test_query_routing_prefers_cited_equation_and_is_off_by_default():
    base = engine()
    base.index_elements(corpus())
    assert base.retrieve('needle Eq. (4) equation')['routing'] is None
    routed = engine(query_routing=True)
    routed.index_elements(corpus())
    trace = routed.retrieve('needle Eq. (4) equation')
    by_id = {c.chunk_id: c for c in routed.chunks}
    top = by_id[ids(trace)[0]]
    assert top.element_type == 'equation' and top.metadata['equation_ref'] == 'Eq. (4)'
    assert trace['routing']['target_equation_ref'] == '4'


def test_chunk_boost_section_scope():
    router = QueryRouter()
    chunk = type('C', (), {'element_type': 'paragraph', 'metadata': {}, 'section_path': '4.1 Results'})()
    assert chunk_boost(router.route_query('in section 4.1 what is reported'), chunk) > chunk_boost(
        router.route_query('what is reported'), chunk)


def test_dedup_pool_keeps_better_ranked_copy():
    els = [para('a', 'alpha needle shared boilerplate sentence about boundary layers', 'S'),
           para('b', 'alpha needle shared boilerplate sentence about boundary layers', 'S'),
           para('a', 'beta distinct content', 'T')]
    off = engine()
    off.index_elements(els)
    assert len(ids(off.retrieve('alpha needle'))) == 3
    on = engine(dedup_pool=True)
    on.index_elements(els)
    trace = on.retrieve('alpha needle')
    assert len(ids(trace)) == 2 and len(trace['dedup']['dropped']) == 1
    dropped = trace['dedup']['dropped'][0]
    assert dropped['chunk_id'] != dropped['kept_chunk_id']


def test_drop_near_duplicates_threshold_and_order():
    texts = ['The quick brown fox jumps over the lazy dog today', 'the quick brown fox jumps over the lazy dog today!',
             'A completely different sentence about turbulence', 'The quick brown fox jumps over the lazy dog']
    kept, dropped = drop_near_duplicates(texts, 0.8)
    assert kept == [0, 2] and dropped == {1: 0, 3: 0}
    assert drop_near_duplicates(texts, 1.0)[0] == [0, 2, 3]
    assert drop_near_duplicates(['', ''], 0.9)[0] == [0, 1]


def test_parent_section_ranking_lifts_children_of_the_better_section():
    # Two children with identical text: only their parent sections differ, so only the parent list can reorder them.
    els = [para('a', 'alpha beta shared statement', 'Sec A'), para('a', 'alpha beta shared statement', 'Sec B')]
    off = engine()
    off.index_elements(els)
    assert off.parent_vectors is None
    on = engine(parent_rrf_weight=3.0)
    on.index_elements(els)
    assert on.parent_vectors is not None and len(on._parent_row) == 2
    by_id = {c.chunk_id: c for c in on.chunks}
    section_of = lambda trace: [by_id[i].section_path for i in ids(trace)]
    assert section_of(on.retrieve('alpha')) == ['Sec A', 'Sec B']      # tie falls back to index order
    query_vec = on._encode([on.config.query_instruction + 'alpha'])[0]
    on.parent_vectors = np.array([[-x for x in query_vec] if pid == next(c.parent_id for c in on.chunks
                                  if c.section_path == 'Sec A') else list(query_vec)
                                  for pid, _ in sorted(on._parent_row.items(), key=lambda kv: kv[1])])
    assert section_of(on.retrieve('alpha')) == ['Sec B', 'Sec A']
    assert ids(off.retrieve('alpha')) == [c.chunk_id for c in off.chunks]


def test_config_validation_for_new_options():
    with pytest.raises(ValueError):
        RAGConfig(dedup_threshold=0)
    with pytest.raises(ValueError):
        RAGConfig(parent_rrf_weight=-1)
    assert RAGConfig().query_routing is False and RAGConfig().dedup_pool is False
