import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
from bl_pipeline.rag.config import RAGConfig
from bl_pipeline.rag.engine import ScientificRAG,DocumentBM25
from bl_pipeline.rag.qasper_adapter import qasper_elements
from bl_pipeline.rag.schema import DocumentElement
from bl_pipeline.rag.structured_chunker import StructurePreservingChunker
from bl_pipeline.rag.token_budgeter import RetrievedFocalItem,SemanticTokenBudgeter
from bl_pipeline.rag.crag_gate import RetrievalQualityGate
from bl_pipeline.rag.llm_client import generate,GenerationResult
from bl_pipeline.rag.stage_wise_benchmark import context_metrics,ranking_metrics,compute_token_f1,compute_paragraph_f1
from bl_pipeline.rag.run_stage_wise_qasper import run,bind_manifest

class Dense:
    def encode(self,texts,**kwargs):
        return np.array([[1.0,float('needle' in t)] for t in texts])
class Reranker:
    def predict(self,pairs): return np.array([float('needle' in t) for q,t in pairs])

def rag(budget=300):
    return ScientificRAG(RAGConfig(context_budget=budget),lambda t:len(t.split()),Dense(),Reranker())

def paper(text='needle is red'):
    return {'abstract':'','full_text':[{'section_name':'Results','paragraphs':[text]}],'figures_and_tables':[]}

def annotation(answer='red',unanswerable=False):
    return {'answer':{'unanswerable':unanswerable,'extractive_spans':[] if unanswerable else [answer],
                     'free_form_answer':'','yes_no':None,'evidence':[] if unanswerable else ['needle is red']}}

def test_parent_retains_all_children():
    els=[DocumentElement(paper_id='p',text=f'Paragraph {i} '+'x '*100,section_path='R') for i in range(12)]
    chunks=StructurePreservingChunker().chunk_elements(els)
    parent=next(x for x in chunks if x.element_type=='parent')
    assert els[-1].text in parent.content

def test_hard_budget_and_focal_priority():
    b=SemanticTokenBudgeter(60,lambda t:len(t.split()))
    items=[RetrievedFocalItem('a','p','paragraph','long '*1000),RetrievedFocalItem('b','p','paragraph','needle',parent_section_text='extra '*100)]
    out=b.pack(items)
    assert out.token_count<=60 and out.omitted_ids==['a'] and 'needle' in out.text

def test_explicit_counter_required():
    with pytest.raises(ValueError): SemanticTokenBudgeter(100)

def test_gate_disabled_not_claimed_sufficient():
    g=RetrievalQualityGate().evaluate_retrieval('NLP question',[{'content':'NLP evidence','rerank_score':-100}])
    assert not g.abstain and g.is_sufficient is None

def test_gate_explicit_threshold():
    assert RetrievalQualityGate(-2).evaluate_retrieval('q',[{'rerank_score':-3}]).abstain

def test_filter_applies_to_both_branches():
    r=rag(); r.index_elements(qasper_elements('a',paper())+qasper_elements('b',paper('needle needle wrong')))
    trace=r.retrieve('needle','a')
    allowed={c.chunk_id for c in r.chunks if c.paper_id=='a'}
    for ranking in trace['rankings'].values(): assert all(x['chunk_id'] in allowed for x in ranking)
    assert 'wrong' not in trace['context']

def test_ids_stable_and_papers_separate():
    r=rag(); els=qasper_elements('a',paper())+qasper_elements('b',paper())
    a=r.index_elements(els); b=r.index_elements(els)
    assert [x.chunk_id for x in a]==[x.chunk_id for x in b]
    assert {x.paper_id for x in b}=={'a','b'}

def test_float_parent_and_focal_survive():
    p=paper(); p['figures_and_tables']=[{'caption':'needle figure caption'}]
    r=rag(); chunks=r.index_elements(qasper_elements('p',p))
    ids={c.chunk_id for c in chunks if c.element_type=='parent'}
    assert all(c.parent_id in ids for c in chunks if c.element_type!='parent')
    assert 'FLOAT SELECTED: needle figure caption' in r.retrieve('needle','p')['delivered_evidence']

def test_context_density_counts_only_contained_text():
    refs=[{'evidence':['abc','missing long evidence']},{'evidence':['abc']}]
    m=context_metrics('abc',refs)
    assert m['contained_gold_character_fraction']==1 and m['gold_evidence_recall']==.5
    assert m['complete_reference_coverage']==1

def test_hit_is_not_recall_and_common_mrr_cutoff():
    m=ranking_metrics([{'evidence':['a']}],[{'evidence':['a','b']}],5)
    assert m['hit']==1 and m['union_evidence_recall']==.5 and m['complete_reference_coverage']==0

def test_lexical_frequency_preserved():
    assert DocumentBM25(['needle needle','needle noise']).score('needle')[0]>DocumentBM25(['needle needle','needle noise']).score('needle')[1]

class Client:
    def __init__(self,value): self.value=value; self.calls=[]; self.chat=NS(completions=self)
    def create(self,**kwargs):
        self.calls.append(kwargs)
        if isinstance(self.value,Exception): raise self.value
        return NS(model='actual-model',choices=[NS(message=NS(content=self.value),finish_reason='stop')],usage=None)

def test_transport_failure_never_refusal():
    c=Client(ValueError('bad request')); result=generate(c,'requested','prompt')
    assert result.status=='error' and result.answer=='' and len(c.calls)==1

def test_empty_answer_is_failure():
    assert generate(Client(''),'m','p').status=='invalid_output'

def test_actual_model_recorded():
    r=generate(Client('red'),'requested','prompt')
    assert r.actual_model=='actual-model' and r.requested_model=='requested'

def test_manifest_rejects_changed_configuration(tmp_path):
    bind_manifest(tmp_path,{'budget':1})
    with pytest.raises(ValueError): bind_manifest(tmp_path,{'budget':2})


def test_run_defaults_to_proxy_and_preserves_hashed_source(tmp_path):
    import hashlib
    import zipfile
    from bl_pipeline.rag.run_stage_wise_qasper import digest
    args=runner_args(tmp_path)
    args.tokenizer='hf:encoder-only'
    args.max_gen_queries=0
    run(args,pipeline=rag(),token_counter=lambda text:len(text.split()))
    output=Path(args.output_dir)
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['tokenizer_role']=='proxy' and manifest['tokenizer_is_proxy']
    with zipfile.ZipFile(output/'source.zip') as archive:
        hashes={name:hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    assert digest(hashes)==manifest['source_sha256']


def test_reader_tokenizer_claim_requires_reader_identity(tmp_path):
    args=runner_args(tmp_path)
    args.tokenizer_role='reader'
    args.llm_model=None
    args.max_gen_queries=0
    with pytest.raises(ValueError,match='reader tokenizer requires'):
        run(args,pipeline=rag(),token_counter=lambda text:len(text.split()))

def test_official_metric_edge_cases():
    assert compute_token_f1('The red, red cat','red cat')==.8
    assert compute_token_f1('','')==0
    assert compute_paragraph_f1([],[])[0]==1
    assert compute_paragraph_f1(['a'],['a','b'])[0]==pytest.approx(2/3)

def runner_args(tmp_path):
    data={'p':{**paper(),'qas':[{'question_id':'q1','question':'What color?','answers':[annotation()]},
                              {'question_id':'q2','question':'What color?','answers':[annotation()]}]}}
    dataset=tmp_path/'data.json'; dataset.write_text(json.dumps(data))
    return NS(dev_path=str(dataset),output_dir=str(tmp_path/'run'),tokenizer='test:words',max_papers=0,
              max_gen_queries=-1,seed=42,dense_model='fake',reranker_model='fake',dense_revision=None,reranker_revision=None,
              retrieval_k=30,rerank_k=30,evidence_k=5,context_budget=300,gate_threshold=None,
              no_parent_expansion=False,oracle_gold_evidence=False,llm_provider='groq',llm_model='fake',max_output_tokens=50,
              max_prompt_tokens=None,request_delay=0)

def test_full_pipeline_resume_and_failure_denominator(tmp_path):
    args=runner_args(tmp_path); client=Client('red')
    first=run(args,pipeline=rag(),client=client,token_counter=lambda t:len(t.split()))
    assert first['generation']['scored']==2 and first['generation']['answer_f1']==1
    assert len(client.calls)==2
    second=run(args,pipeline=rag(),client=client,token_counter=lambda t:len(t.split()))
    assert len(client.calls)==2 and second['generation']['answer_f1']==1
    records=list((Path(args.output_dir)/'records').glob('*.json'))
    record=json.loads(records[0].read_text()); record['predicted_answer']='tampered'; records[0].write_text(json.dumps(record))
    with pytest.raises(ValueError): run(args,pipeline=rag(),client=client,token_counter=lambda t:len(t.split()))

def test_all_failed_requests_still_scored(tmp_path):
    args=runner_args(tmp_path)
    report=run(args,pipeline=rag(),client=Client(ValueError('fail')),token_counter=lambda t:len(t.split()))
    assert report['generation']['scored']==2 and report['generation']['answer_f1']==0
    assert report['generation']['statuses']=={'error':2}

def test_no_generation_exports_all_evidence(tmp_path):
    args=runner_args(tmp_path); args.max_gen_queries=0
    report=run(args,pipeline=rag(),token_counter=lambda t:len(t.split()))
    assert report['generation']['answer_f1'] is None
    assert len((Path(args.output_dir)/'predictions.jsonl').read_text().splitlines())==2


def test_oracle_gold_evidence_direct_context(tmp_path):
    args=runner_args(tmp_path); args.oracle_gold_evidence=True; client=Client('red')
    report=run(args,pipeline=None,client=client,token_counter=lambda t:len(t.split()))
    assert report['generation']['scored']==2 and report['generation']['answer_f1']==1.0
    records=list((Path(args.output_dir)/'records').glob('*.json'))
    r=json.loads(records[0].read_text())
    assert 'needle is red' in r['prompt']

def test_canonical_table_and_figure_roundtrip_and_chunking():
    from bl_pipeline.rag.schema import CanonicalTable, CanonicalTableCell, CanonicalFigure, PlotMetadata, CellContentType, FigureType
    cell = CanonicalTableCell(row_idx=0, col_idx=0, raw_text="Re", content_type=CellContentType.FORMULA, math_latex="$Re$")
    table = CanonicalTable(bbox=[0.0, 0.0, 100.0, 100.0], num_rows=1, num_cols=1, cells=[cell], caption="Test Table")
    plot_meta = PlotMetadata(x_axis="x", y_axis="y", units="m/s", approximate_trends=["increasing"])
    figure = CanonicalFigure(figure_type=FigureType.PLOT, bbox=[0.0, 0.0, 200.0, 200.0], caption="Test Figure", plot_metadata=plot_meta)

    el_table = DocumentElement(element_type="table", paper_id="p1", text="| Re |\n| --- |\n| 1 |", canonical_table=table)
    el_fig = DocumentElement(element_type="figure", paper_id="p1", text="Fig 1: Plot", canonical_figure=figure)

    d_table = el_table.to_dict()
    assert isinstance(d_table["canonical_table"], dict)
    roundtrip_table = DocumentElement.from_dict(d_table)
    assert isinstance(roundtrip_table.canonical_table, CanonicalTable)
    assert roundtrip_table.canonical_table.cells[0].content_type == CellContentType.FORMULA

    d_fig = el_fig.to_dict()
    assert isinstance(d_fig["canonical_figure"], dict)
    roundtrip_fig = DocumentElement.from_dict(d_fig)
    assert isinstance(roundtrip_fig.canonical_figure, CanonicalFigure)
    assert roundtrip_fig.canonical_figure.figure_type == FigureType.PLOT

    chunker = StructurePreservingChunker()
    chunks = chunker.chunk_elements([el_table, el_fig], paper_id="p1")
    tbl_chunks = [c for c in chunks if c.element_type == "table"]
    fig_chunks = [c for c in chunks if c.element_type == "figure"]
    assert len(tbl_chunks) == 1 and "canonical_table" in tbl_chunks[0].metadata
    assert len(fig_chunks) == 1 and "canonical_figure" in fig_chunks[0].metadata

def test_schema_deserializers_accept_typed_instances_and_page_triage_roundtrips():
    from bl_pipeline.rag.schema import (
        CanonicalTable, CanonicalTableCell, CanonicalFigure, ConfidenceVector,
        DocumentElement, PageMode, PageTriageResult, PlotMetadata,
    )
    cell = CanonicalTableCell(0, 0, raw_text='42')
    table = CanonicalTable([0, 0, 1, 1], 1, 1, [cell])
    plot = PlotMetadata(x_axis='time')
    figure = CanonicalFigure(plot_metadata=plot)
    element = DocumentElement(canonical_table=table, canonical_figure=figure)
    for model, value in ((CanonicalTableCell, cell), (CanonicalTable, table),
                         (PlotMetadata, plot), (CanonicalFigure, figure),
                         (ConfidenceVector, element.confidence), (DocumentElement, element)):
        assert model.from_dict(value) is value

    triage = PageTriageResult(1, PageMode.SCANNED, .9, .1, .8, .1, .2, 150)
    restored = PageTriageResult.from_dict(triage.to_dict())
    assert restored == triage and restored.page_mode is PageMode.SCANNED
    assert PageTriageResult.from_dict(triage) is triage

def test_document_bm25_empty_and_punctuation_queries():
    bm25 = DocumentBM25(["The quick brown fox", "jumped over the lazy dog"])
    assert bm25.score("") == [0.0, 0.0]
    assert bm25.score("??? !!! ,,, ...") == [0.0, 0.0]
    assert bm25.score("   ") == [0.0, 0.0]
    assert bm25.score("+ =")[0] == 0.0

def test_token_budgeter_null_and_boundary_safety():
    b = SemanticTokenBudgeter(50, lambda t: len(t.split()))
    out_none = b.pack(None)
    assert out_none.token_count == 0 and out_none.included_ids == []

    item_with_nulls = RetrievedFocalItem(
        item_id="x",
        paper_id="p",
        element_type="paragraph",
        content="hello world",
        parent_section_text=None,
        cross_reference_texts=None,
        sibling_texts=None,
    )
    out = b.pack([item_with_nulls])
    assert out.token_count <= 50 and "x" in out.included_ids

def test_quality_gate_robust_to_missing_and_none_scores():
    gate = RetrievalQualityGate(threshold=0.5)
    v1 = gate.evaluate_retrieval("q", [{"score": 0.8}])
    assert not v1.abstain
    v2 = gate.evaluate_retrieval("q", [{"content": "no score"}])
    assert v2.abstain

def test_llm_client_clean_answer_and_empty_choices():
    from bl_pipeline.rag.llm_client import clean_answer
    assert clean_answer(None) == ""
    assert clean_answer("") == ""

    class EmptyChoicesClient:
        def __init__(self):
            self.chat = NS(completions=self)
        def create(self, **kwargs):
            return NS(model="m", choices=[], usage=None)

    res = generate(EmptyChoicesClient(), "m", "prompt")
    assert res.status == "invalid_output"

def test_chunk_ids_deterministic_across_single_and_batch_indexing():
    r1 = rag()
    els_a = qasper_elements("a", paper("alpha content"))
    els_b = qasper_elements("b", paper("beta content"))

    joint = r1.index_elements(els_a + els_b)
    b_joint_ids = [c.chunk_id for c in joint if c.paper_id == "b"]

    r2 = rag()
    separate = r2.index_elements(els_b)
    b_separate_ids = [c.chunk_id for c in separate if c.paper_id == "b"]

    assert b_joint_ids == b_separate_ids

def test_raw_nested_schema_inputs_roundtrip_and_both_chunkers():
    from bl_pipeline.rag.schema import CanonicalTable, CanonicalFigure, ConfidenceVector
    from bl_pipeline.rag.hierarchical_chunker import HierarchicalTreeChunker
    table = {'bbox': [0, 0, 1, 1], 'num_rows': 1, 'num_cols': 1,
             'cells': [{'row_idx': 0, 'col_idx': 0, 'raw_text': 'Re', 'content_type': 'FORMULA'}]}
    figure = {'figure_type': 'PLOT', 'plot_metadata': {'x_axis': 'time'}}
    elements = [DocumentElement(element_type='table', paper_id='p', text='Table values',
                                canonical_table=table, confidence={'overall_confidence': .5}),
                DocumentElement(element_type='figure', paper_id='p', text='Figure caption',
                                canonical_figure=figure)]
    restored = [DocumentElement.from_dict(json.loads(json.dumps(el.to_dict()))) for el in elements]
    assert isinstance(restored[0].canonical_table, CanonicalTable)
    assert isinstance(restored[0].confidence, ConfidenceVector)
    assert restored[0].canonical_table.cells[0].raw_text == 'Re'
    assert isinstance(restored[1].canonical_figure, CanonicalFigure)
    assert restored[1].canonical_figure.plot_metadata.x_axis == 'time'
    assert CanonicalTable(**table).to_dict()['cells'][0]['raw_text'] == 'Re'
    assert CanonicalFigure(**figure).to_dict()['plot_metadata']['x_axis'] == 'time'
    # Also cover raw mappings assigned after construction, bypassing __post_init__.
    reassigned = DocumentElement()
    reassigned.confidence = {'overall_confidence': .5}
    reassigned.canonical_table = table
    reassigned.canonical_figure = figure
    assert reassigned.to_dict()['canonical_figure']['plot_metadata']['x_axis'] == 'time'
    typed_table = CanonicalTable(**table)
    typed_table.cells = table['cells']
    assert typed_table.to_dict()['cells'][0]['raw_text'] == 'Re'
    typed_figure = CanonicalFigure()
    typed_figure.plot_metadata = {'x_axis': 'time'}
    assert typed_figure.to_dict()['plot_metadata']['x_axis'] == 'time'
    for inputs in (elements, restored):
        chunks = StructurePreservingChunker().chunk_elements(inputs, paper_id='p')
        nodes = HierarchicalTreeChunker().build_tree(inputs, paper_id='p').leaf_nodes
        for output in (chunks, nodes):
            assert any('canonical_table' in c.metadata for c in output)
            assert any('canonical_figure' in c.metadata for c in output)


@pytest.mark.parametrize('score', [None, float('nan'), float('inf'), 'bad'])
def test_gate_invalid_reranker_uses_valid_fallback(score):
    assert not RetrievalQualityGate(.5).evaluate_retrieval(
        'q', [{'rerank_score': score, 'score': .8}]).abstain


@pytest.mark.parametrize('chunk', [{}, {'rerank_score': None}, {'score': float('nan')},
                                  {'score': float('inf')}, {'score': 'bad'}, {'score': True}])
def test_gate_invalid_scores_never_become_zero(chunk):
    result = RetrievalQualityGate(-2).evaluate_retrieval('q', [chunk])
    assert result.abstain and result.verdict == 'INVALID_SCORES'


def test_gate_zero_score_has_precedence_over_fallback():
    assert RetrievalQualityGate(.5).evaluate_retrieval(
        'q', [{'rerank_score': 0.0, 'score': .8}]).abstain


def test_budgeter_skips_null_expansion_entries():
    item = RetrievedFocalItem('x', 'p', 'paragraph', 'focal',
                             cross_reference_texts=[None, 'definition'],
                             sibling_texts=[None, 'sibling'])
    result = SemanticTokenBudgeter(50, lambda t: len(t.split())).pack([item])
    assert 'definition' in result.text and 'sibling' in result.text
    assert result.token_count <= 50


@pytest.mark.parametrize('shell_value', ['shell-test-key', None, ''])
def test_client_shell_precedence_and_file_fallback(tmp_path, monkeypatch, shell_value):
    from bl_pipeline.rag import llm_client
    import openai
    monkeypatch.setattr(llm_client, 'ROOT', tmp_path)
    (tmp_path / '.env').write_text('GROQ_API_KEY="file-test-key"\n', encoding='utf-8')
    if shell_value is None: monkeypatch.delenv('GROQ_API_KEY', raising=False)
    else: monkeypatch.setenv('GROQ_API_KEY', shell_value)
    calls = []
    monkeypatch.setattr(openai, 'OpenAI', lambda **kw: calls.append(kw))
    llm_client.make_client('groq')
    assert calls[0]['api_key'] == (shell_value or 'file-test-key')


def test_lock_write_failure_closes_descriptor_removes_lock_and_allows_retry(tmp_path, monkeypatch):
    from bl_pipeline.rag import run_stage_wise_qasper as runner
    import os
    args = runner_args(tmp_path)
    closed = []
    real_close = os.close
    def close(fd):
        real_close(fd)
        closed.append(fd)
    def fail_write(*args): raise OSError('injected write failure')
    with monkeypatch.context() as patches:
        patches.setattr(runner.os, 'write', fail_write)
        patches.setattr(runner.os, 'close', close)
        with pytest.raises(OSError, match='injected write failure'):
            run(args, pipeline=rag(), client=Client('red'), token_counter=lambda t: len(t.split()))
    assert len(closed) == 1
    with pytest.raises(OSError): os.fstat(closed[0])
    assert not (Path(args.output_dir) / 'RUNNING.lock').exists()
    report = run(args, pipeline=rag(), client=Client('red'), token_counter=lambda t: len(t.split()))
    assert report['generation']['scored'] == 2


def test_existing_run_lock_is_never_removed(tmp_path):
    args = runner_args(tmp_path)
    run(args, pipeline=rag(), client=Client('red'), token_counter=lambda t: len(t.split()))
    lock = Path(args.output_dir) / 'RUNNING.lock'
    lock.write_text('another-owner')
    with pytest.raises(RuntimeError, match='in use'):
        run(args, pipeline=rag(), client=Client('red'), token_counter=lambda t: len(t.split()))
    assert lock.read_text() == 'another-owner'


