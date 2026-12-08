from bl_pipeline.rag.gold_context import gold_context_trace, reader_diagnostic_eligible
from test_rag_contract import runner_args, Client
from bl_pipeline.rag.run_stage_wise_qasper import run
import json
from pathlib import Path


def ref(evidence, kind='extractive'):
    return {'evidence': evidence, 'type': kind, 'answer': 'red'}


def count(text):
    return len(text.split())


def test_shortest_reference_avoids_union_budget_contamination():
    trace = gold_context_trace([ref(['long evidence exceeds budget']), ref(['red'])], 1, count)
    assert trace['context'] == 'red'
    assert trace['gold_diagnostic']['reference_index'] == 1
    assert trace['gold_diagnostic']['selected_reference_complete']
    assert trace['gate']['is_sufficient'] is None


def test_incomplete_reference_records_omissions_and_float_provenance():
    trace = gold_context_trace([ref(['too long for budget', 'FLOAT SELECTED: red'])], 1, count)
    assert trace['omitted_ids'] == ['gold:0:0']
    assert trace['delivered_evidence'] == ['FLOAT SELECTED: red']
    assert not trace['gold_diagnostic']['selected_reference_complete']
    assert trace['context_tokens'] == 1


def test_empty_and_mixed_annotations_are_ineligible():
    assert not reader_diagnostic_eligible([ref([])])
    assert not reader_diagnostic_eligible([ref(['red']), ref([], 'none')])
    trace = gold_context_trace([ref([])], 2, count)
    assert not trace['gold_diagnostic']['selected_reference_complete']
    assert trace['gate']['is_sufficient'] is None


def test_over_budget_gold_calls_reader_without_automatic_refusal(tmp_path):
    args = runner_args(tmp_path)
    args.oracle_gold_evidence = True
    args.context_budget = 1
    client = Client('red')
    report = run(args, client=client, token_counter=count)
    assert len(client.calls) == 2
    assert report['gold_diagnostic']['incomplete_reference_questions'] == 2
    assert report['gold_diagnostic']['complete_reference_generation']['scored'] == 0
    assert report['retrieval'] is None and report['evidence_f1'] is None
    records = [json.loads(p.read_text()) for p in (Path(args.output_dir)/'records').glob('*.json')]
    assert all(r['generation']['status'] == 'ok' for r in records)


def test_oracle_generation_excludes_unanswerable_questions(tmp_path):
    args = runner_args(tmp_path)
    args.oracle_gold_evidence = True
    path = Path(args.dev_path)
    data = json.loads(path.read_text())
    data['p']['qas'][1]['answers'][0]['answer']['unanswerable'] = True
    path.write_text(json.dumps(data))
    client = Client('red')
    report = run(args, client=client, token_counter=count)
    assert len(client.calls) == 1
    assert report['generation']['scheduled'] == 1
    assert report['gold_diagnostic']['excluded_questions'] == 1
    assert report['gold_diagnostic']['complete_reference_generation']['answer_f1'] == 1
