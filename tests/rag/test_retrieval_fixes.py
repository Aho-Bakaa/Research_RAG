"""Regressions for defects found by independent verification of the retrieval wiring."""
import numpy as np
import pytest

from bl_pipeline.rag.config import RAGConfig
from bl_pipeline.rag.dedup import drop_near_duplicates
from bl_pipeline.rag.engine import ScientificRAG
from bl_pipeline.rag.qdrant_store import QdrantMultiTrackStore
from bl_pipeline.rag.router import QueryRouter, chunk_boost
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


def store():
    return QdrantMultiTrackStore(vector_size=6)


def filler(paper, n):
    return [para(paper, f'alpha needle filler number {i} ' + 'needle ' * i, f'S{i}') for i in range(n)]


def test_reindexing_replaces_a_papers_points():
    s = store()
    rag = engine(store=s, retrieval_k=3, rerank_k=3, evidence_k=3)
    rag.index_elements(filler('a', 4))
    rag.index_elements([para('a', 'beta rewritten text', 'New')])
    points, _ = s.client.scroll('text', limit=100)
    assert len(points) == 1
    assert len(ids(rag.retrieve('needle alpha'), 'dense')) == 1


def test_another_corpus_in_a_shared_store_does_not_reduce_recall():
    s = store()
    first = engine(store=s, retrieval_k=3, rerank_k=3, evidence_k=3)
    first.index_elements([para('a', 'beta first', 'A'), para('a', 'beta second', 'B'), para('a', 'beta third', 'C')])
    second = engine(store=s, retrieval_k=3, rerank_k=3, evidence_k=3)
    second.index_elements(filler('z', 6))
    assert len(ids(first.retrieve('needle alpha'), 'dense')) == 3


def test_failed_indexing_keeps_the_previous_index():
    rag = engine(store=QdrantMultiTrackStore(vector_size=6))
    rag.index_elements(corpus())
    before = [c.chunk_id for c in rag.chunks]
    rag.store = QdrantMultiTrackStore(vector_size=9)
    with pytest.raises(ValueError, match='dimension'):
        rag.index_elements([para('c', 'something else', 'X')])
    assert [c.chunk_id for c in rag.chunks] == before and len(rag.vectors) == len(before)


@pytest.mark.parametrize('use_store', [False, True])
def test_filter_values_behave_the_same_on_both_paths(use_store):
    rag = engine(store=store() if use_store else None)
    rag.index_elements(corpus())
    assert ids(rag.retrieve('needle', filters={'page': 1.0}), 'dense')
    assert ids(rag.retrieve('needle', filters={'page': [None, 1]}), 'dense')
    assert ids(rag.retrieve('needle', filters={'page': []}), 'dense') == []
    assert ids(rag.retrieve('needle', paper_id='a', filters={'paper_id': 'b'}), 'dense') == []
    both = rag.retrieve('needle', paper_id='a', filters={'paper_id': ['a', 'b']})
    papers = {c.chunk_id: c.paper_id for c in rag.chunks}
    assert ids(both, 'dense') and {papers[i] for i in ids(both, 'dense')} == {'a'}
    with pytest.raises(ValueError):
        rag.retrieve('needle', filters={'page': {'gte': 1}})


def test_parent_ranking_only_counts_sections_in_scope():
    rag = engine(parent_rrf_weight=1000.0, retrieval_k=2, rerank_k=2, evidence_k=2)
    rag.index_elements([para('t', 'alpha needle target', 'T1'), para('t', 'beta target', 'T2')] + filler('z', 6))
    q = rag._encode(['needle alpha'])[0]
    ortho = rag._encode(['figure'])[0]
    section = {c.parent_id: (c.paper_id, c.section_path) for c in rag.chunks}
    # Every out-of-scope section matches the query better than both target sections; T2 beats T1.
    for pid, row in rag._parent_row.items():
        paper, name = section[pid]
        rag.parent_vectors[row] = q if paper == 'z' else (0.5 * q if name == 'T2' else ortho)
    ranked = rag._rank_candidates('needle alpha', 't')
    assert rag.chunks[ranked['hybrid'][0]].section_path == 'T2'


def test_dependency_bundle_respects_filters():
    rag = engine(context_policy='dependency_bundle')
    rag.index_elements([
        para('a', 'alpha needle as shown in Eq. (3) the value grows', 'Method'),
        DocumentElement(paper_id='a', element_type='equation', text='needle = alpha + beta equation',
                        equation_ref='Eq. (3)', section_path='Method'),
    ])
    trace = rag.retrieve('needle alpha Eq. (3)', filters={'element_type': 'equation'})
    kinds = {c.chunk_id: c.element_type for c in rag.chunks}
    assert trace['selected_ids'] and all(kinds[i] == 'equation' for i in trace['selected_ids'])


def chunk(element_type, metadata=None, section='2 Method'):
    return type('C', (), {'element_type': element_type, 'metadata': metadata or {}, 'section_path': section})()


def test_router_reference_forms():
    r = QueryRouter()
    for query in ('see §3', 'in Sec. 3 what', 'in sect. 3 what', 'section 3 reports'):
        assert r.route_query(query).section_scoped == '3', query
    assert r.route_query('what is Eq. (A.1)?').target_equation_ref == 'A.1'
    assert r.route_query('Table 2 lists what').target_table_ref == '2'
    assert r.route_query('the equation is used').target_equation_ref is None
    assert chunk_boost(r.route_query('section 1 says'), chunk('paragraph', section='1: Introduction')) == 1.5


def test_router_labels_keep_their_type():
    r = QueryRouter()
    qasper_table = chunk('figure', {'figure_ref': 'Table 2'})
    assert chunk_boost(r.route_query('what does Table 2 show'), qasper_table) > 2
    assert chunk_boost(r.route_query('what does Figure 2 show'), qasper_table) == 1.0
    appendix = chunk('equation', {'equation_ref': 'Eq. (A.1)'})
    plain = chunk('equation', {'equation_ref': 'Eq. (1)'})
    route = r.route_query('what is Eq. (1)')
    assert chunk_boost(route, plain) > chunk_boost(route, appendix)


def test_router_does_not_penalise_floats_on_plain_questions():
    route = QueryRouter().route_query('what values does the correlation take for this dataset distribution')
    assert set(route.track_weights.values()) == {1.0}


@pytest.mark.parametrize('first,second', [
    ('y = a + b x - c z^2', 'y = a - b x + c z^2'),
    (r'\frac{T_1}{T_2} = r', r'\frac{T_2}{T_1} = r'),
])
def test_dedup_keeps_equations_that_differ_in_sign_or_order(first, second):
    assert drop_near_duplicates([first, second], 0.9, exact_only=[True, True])[0] == [0, 1]
    assert drop_near_duplicates([first, first], 0.9, exact_only=[True, True])[0] == [0]


def test_dedup_keeps_negated_or_renumbered_prose():
    base = 'the flow in the downstream region of the flat plate remained laminar for all of the runs reported here'
    assert drop_near_duplicates([base, base.replace('remained', 'remained not')], 0.9)[0] == [0, 1]
    numbered = base + ' at 3 percent'
    assert drop_near_duplicates([numbered, numbered.replace('3', '6')], 0.9)[0] == [0, 1]
