import json
from pathlib import Path
from types import SimpleNamespace as NS
import pytest

from scripts import run_paired_reader as reader


class Client:
    def __init__(self, error=None):
        self.calls=[]; self.error=error; self.chat=NS(completions=self)
    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error: raise self.error
        return NS(model='fixed-reader', choices=[NS(message=NS(content='blue'), finish_reason='stop')],
                  usage={'prompt_tokens': 20, 'completion_tokens': 2})


def prepared(tmp_path):
    requests=[]
    for qid in ('q1','q2'):
        for condition in ('parent','ranked_pool'):
            prompt='Use the evidence: blue. What color?'
            requests.append({'question_id':qid,'paper_id':'paper','condition':condition,
                'request_id':reader.digest([qid,condition]),'prompt':prompt,
                'prompt_sha256':reader.sha(prompt.encode()),
                'references_for_scoring_only':[{'answer':'SECRET_GOLD_ANSWER','evidence':['blue'],'type':'extractive'}]})
    raw=''.join(json.dumps(r)+'\n' for r in requests).encode()
    manifest={'question_ids':['q1','q2'],'conditions':['parent','ranked_pool'],
              'requests_sha256':reader.sha(raw),'rag_source_sha256':reader.source_hash(),
              'script_sha256':reader.sha(Path(reader.__file__).read_bytes()),
              'provider':'gemini','requested_model':'fixed-reader','reasoning_effort':'none',
              'max_output_tokens':512,'pricing_usd_per_million':{'input':.3,'output':2.5}}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    (tmp_path/'requests.jsonl').write_bytes(raw)
    return NS(output=tmp_path,max_new_requests=0,cost_cap_usd=1.,delay=0), requests


def test_interrupted_pair_resume_never_repeats_calls_or_leaks_gold(tmp_path):
    args,_=prepared(tmp_path); client=Client(); args.max_new_requests=1
    partial=reader.execute(args,client)
    assert partial['paired_questions']==0 and not partial['complete']
    args.max_new_requests=0
    full=reader.execute(args,client)
    assert full['complete'] and full['paired_questions']==2 and len(client.calls)==4
    assert full['condition_results']['parent']['paired_answer_f1']==0
    assert all('SECRET_GOLD_ANSWER' not in call['messages'][0]['content'] for call in client.calls)
    assert all(call['reasoning_effort']=='none' for call in client.calls)
    reader.execute(args,client)
    assert len(client.calls)==4


def test_cost_guard_stops_before_any_request(tmp_path):
    args,_=prepared(tmp_path); args.cost_cap_usd=1e-9; client=Client()
    report=reader.execute(args,client)
    assert not client.calls and report['completed_requests']==0
    assert not list((tmp_path/'attempts').iterdir())


def test_unresolved_attempt_is_not_silently_retried(tmp_path):
    args,requests=prepared(tmp_path); client=Client()
    (tmp_path/'attempts').mkdir()
    (tmp_path/'attempts'/(requests[0]['request_id']+'.json')).write_text('{}')
    with pytest.raises(RuntimeError,match='interrupted request'):
        reader.execute(args,client)
    assert not client.calls and not (tmp_path/'RUNNING.lock').exists()


def test_quota_failure_stops_and_is_not_refusal(tmp_path):
    class QuotaError(Exception): status_code=429
    args,_=prepared(tmp_path); client=Client(QuotaError('redacted'))
    report=reader.execute(args,client)
    assert len(client.calls)==1 and report['statuses']=={'error':1}
    record=json.loads(next((tmp_path/'records').glob('*.json')).read_text())
    assert record['generation']['answer']=='' and record['generation']['status_code']==429


def test_changed_prepared_inputs_are_rejected(tmp_path):
    args,_=prepared(tmp_path)
    with (tmp_path/'requests.jsonl').open('a') as f: f.write('\n')
    with pytest.raises(ValueError,match='request file changed'):
        reader.execute(args,Client())
