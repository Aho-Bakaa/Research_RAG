"""Prepare immutable paired contexts, then evaluate them with an explicit reader.

Preparation makes no inference requests. Execution never reruns retrieval, never
switches providers, and does not put reference answers into model requests.
"""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bl_pipeline.rag.config import load_token_counter
from bl_pipeline.rag.llm_client import build_prompt, generate, make_client
from bl_pipeline.rag.run_stage_wise_qasper import atomic_json, bind_manifest, preserve_source, source_hash
from bl_pipeline.rag.stage_wise_benchmark import references, score_answer
from bl_pipeline.rag.token_budgeter import SemanticTokenBudgeter
from scripts.analyze_qasper_bottlenecks import reconstruct_chunks, make_items, validate_record, paired_ci
from scripts.compare_rag_runs import load_run, digest


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def prepare(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Preparation requires a new directory; use execute to resume')
    if getattr(args, 'selection_run', False):
        return prepare_selection(args)
    manifest, records = load_run(args.run)
    if set(records) != set(manifest['question_ids']):
        raise ValueError('Complete source retrieval run required')
    if manifest.get('oracle_gold_evidence') or manifest['pipeline']['gate_threshold'] is not None:
        raise ValueError('This experiment requires ordinary retrieval with gating disabled')
    data_bytes = args.dataset.read_bytes()
    if sha(data_bytes) != manifest['dataset_sha256']:
        raise ValueError('Dataset differs from source run')
    data = json.loads(data_bytes)
    counter = lru_cache(maxsize=4096)(load_token_counter(manifest['tokenizer']))
    order = sorted(records, key=lambda q: sha(f'{args.seed}:{q}'.encode()))
    cache, requests = {}, []
    for index, qid in enumerate(order):
        record = records[qid]
        pid = record['paper_id']
        if pid not in cache:
            cache[pid] = reconstruct_chunks(pid, data[pid])
        _, children, parents = cache[pid]
        qa = next(q for q in data[pid]['qas'] if q['question_id'] == qid)
        if record['references'] != references(qa) or record['question'] != qa['question']:
            raise ValueError('Source references or question differ from dataset')
        validate_record(record, children, parents, manifest['pipeline'], counter)
        pool = SemanticTokenBudgeter(manifest['pipeline']['context_budget'], counter).pack(
            make_items(record, children, parents, 'ranked_pool'), record['question'])
        contexts = {'parent': record['retrieval']['context'], 'ranked_pool': pool.text}
        if build_prompt(record['question'], contexts['parent']) != record['prompt']:
            raise ValueError('Prompt template differs from original run')
        for condition in sorted(contexts, key=lambda c: sha(f'{args.seed}:{qid}:{c}'.encode())):
            prompt = build_prompt(record['question'], contexts[condition])
            requests.append({'request_id': digest([qid, condition]), 'question_id': qid, 'paper_id': pid,
                             'condition': condition, 'prompt': prompt, 'prompt_sha256': sha(prompt.encode()),
                             'context_sha256': sha(contexts[condition].encode()),
                             'context_proxy_tokens': counter(contexts[condition]),
                             'source_record_sha256': record['record_sha256'],
                             'references_for_scoring_only': record['references']})
        if (index + 1) % 100 == 0:
            print(f'Prepared {index+1}/{len(order)} paired questions', flush=True)
    raw = ''.join(json.dumps(r, sort_keys=True, ensure_ascii=False)+'\n' for r in requests).encode('utf-8')
    config = {'schema_version': 1, 'experiment': 'paired_context_reader', 'source_run_id': digest(manifest),
              'dataset_sha256': manifest['dataset_sha256'], 'rag_source_sha256': source_hash(),
              'script_sha256': sha(Path(__file__).read_bytes()), 'requests_sha256': sha(raw),
              'question_ids': order, 'conditions': ['parent', 'ranked_pool'], 'requests': len(requests),
              'seed': args.seed, 'provider': args.provider, 'requested_model': args.model,
              'reasoning_effort': args.reasoning_effort, 'temperature': 0, 'max_output_tokens': args.max_tokens,
              'context_budget': manifest['pipeline']['context_budget'], 'tokenizer': manifest['tokenizer'],
              'tokenizer_role': 'proxy', 'pricing_usd_per_million': {'input': args.input_price, 'output': args.output_price},
              'pricing_source': 'https://ai.google.dev/gemini-api/docs/pricing',
              'pricing_checked_date': '2026-10-26',
              'protocol': 'All dev questions; seeded order, interleaved conditions; no model fallback; failures score zero; max-over-reference answer F1'}
    bind_manifest(args.output, config)
    (args.output/'requests.jsonl').write_bytes(raw)
    preserve_source(args.output, config['rag_source_sha256'])
    (args.output/'reader-script.py').write_bytes(Path(__file__).read_bytes())
    approximate_input_tokens = sum(r['context_proxy_tokens'] + 120 for r in requests)
    estimate = {'questions': len(order), 'requests': len(requests),
                'approximate_input_cost_usd_at_proxy_token_count': approximate_input_tokens*args.input_price/1e6,
                'maximum_output_cost_usd': len(requests)*args.max_tokens*args.output_price/1e6,
                'note': 'Paid-tier equivalent estimate, not an account invoice. Input tokenizer is a proxy. Runtime reserves UTF-8 byte length plus 512 tokens per request as a conservative input allowance.'}
    atomic_json(args.output/'preflight.json', estimate)
    print(json.dumps(estimate, indent=2))


def prepare_selection(args):
    """Bind reader requests to saved fresh-policy contexts, without rerunning retrieval."""
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Preparation requires a new directory')
    manifest, records = load_run(args.run)
    if manifest.get('experiment') != 'fresh_shared_retrieval_selection_dev':
        raise ValueError('Expected a shared-retrieval selection experiment')
    if set(records) != set(manifest['question_ids']):
        raise ValueError('Complete source selection run required')
    if manifest['source_sha256'] != source_hash():
        raise ValueError('RAG code differs from the selection run; preserve or explicitly review provenance before preparation')
    conditions = ['parent_expansion', args.candidate_policy]
    if conditions[0] == conditions[1] or any(c not in manifest['configurations'] for c in conditions):
        raise ValueError('Candidate must be a distinct evaluated policy')
    data_bytes = args.dataset.read_bytes()
    if sha(data_bytes) != manifest['dataset_sha256']:
        raise ValueError('Dataset differs from selection run')
    data = json.loads(data_bytes)
    counter = load_token_counter(manifest['tokenizer'])
    order = sorted(records, key=lambda q: sha(f'{args.seed}:{q}'.encode()))
    requests = []
    for qid in order:
        record = records[qid]
        qa = next(q for q in data[record['paper_id']]['qas'] if q['question_id'] == qid)
        if record['references'] != references(qa) or record['question'] != qa['question']:
            raise ValueError('Question/references differ from dataset')
        for condition in sorted(conditions, key=lambda c: sha(f'{args.seed}:{qid}:{c}'.encode())):
            trace = record['conditions'][condition]['retrieval']
            config = manifest['configurations'][condition]
            if config['dependency_mode'] == 'oracle' or config['gate_threshold'] is not None:
                raise ValueError('Reader comparison requires ordinary ungated retrieval')
            context = trace['context']
            if counter(context) != trace['context_tokens'] or trace['context_tokens'] > config['context_budget']:
                raise ValueError('Context length/provenance mismatch')
            prompt = build_prompt(record['question'], context)
            requests.append({'request_id': digest([qid, condition]), 'question_id': qid,
                'paper_id': record['paper_id'], 'condition': condition, 'prompt': prompt,
                'prompt_sha256': sha(prompt.encode()), 'context_sha256': sha(context.encode()),
                'context_proxy_tokens': trace['context_tokens'], 'source_record_sha256': record['record_sha256'],
                'references_for_scoring_only': record['references']})
    raw = ''.join(json.dumps(r, sort_keys=True, ensure_ascii=False)+'\n' for r in requests).encode()
    config = {'schema_version': 1, 'experiment': 'paired_reader_from_fresh_selection',
        'source_run_id': digest(manifest), 'dataset_sha256': manifest['dataset_sha256'],
        'rag_source_sha256': source_hash(), 'script_sha256': sha(Path(__file__).read_bytes()),
        'requests_sha256': sha(raw), 'question_ids': order, 'conditions': conditions,
        'requests': len(requests), 'seed': args.seed, 'provider': args.provider,
        'requested_model': args.model, 'reasoning_effort': args.reasoning_effort,
        'temperature': 0, 'max_output_tokens': args.max_tokens,
        'context_budget': manifest['configurations'][conditions[0]]['context_budget'],
        'tokenizer': manifest['tokenizer'], 'tokenizer_role': 'proxy',
        'pricing_usd_per_million': {'input': args.input_price, 'output': args.output_price},
        'pricing_source': 'https://ai.google.dev/gemini-api/docs/pricing', 'pricing_checked_date': '2026-10-28',
        'source_full_dev': len(order) == manifest['dataset_questions'],
        'protocol': 'Seeded question order; interleaved conditions; identical reader/prompt; no model fallback; failures score zero; dev exploratory.'}
    bind_manifest(args.output, config)
    (args.output/'requests.jsonl').write_bytes(raw)
    preserve_source(args.output, config['rag_source_sha256'])
    (args.output/'reader-script.py').write_bytes(Path(__file__).read_bytes())
    estimate = {'questions': len(order), 'requests': len(requests),
        'approximate_input_cost_usd_at_proxy_token_count': sum(r['context_proxy_tokens']+120 for r in requests)*args.input_price/1e6,
        'maximum_output_cost_usd': len(requests)*args.max_tokens*args.output_price/1e6,
        'note': 'Paid-tier equivalent estimate; not an invoice. Runtime enforces an explicit cumulative cost allowance.'}
    atomic_json(args.output/'preflight.json', estimate)
    print(json.dumps(estimate, indent=2))


def load_prepared(directory):
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    raw = (directory/'requests.jsonl').read_bytes()
    if sha(raw) != manifest['requests_sha256']:
        raise ValueError('Prepared request file changed')
    requests = [json.loads(line) for line in raw.decode('utf-8').splitlines()]
    expected = {(q, c) for q in manifest['question_ids'] for c in manifest['conditions']}
    if len(requests) != len(expected) or {(r['question_id'], r['condition']) for r in requests} != expected:
        raise ValueError('Prepared requests are not complete pairs')
    for r in requests:
        if r['request_id'] != digest([r['question_id'], r['condition']]) or sha(r['prompt'].encode()) != r['prompt_sha256']:
            raise ValueError('Invalid prepared request identity')
    return manifest, requests


def load_response(path, run_id, request):
    record = json.loads(path.read_text(encoding='utf-8'))
    checksum = record.pop('record_sha256', None)
    if checksum != digest(record) or record['run_id'] != run_id or record['request_sha256'] != digest(request):
        raise ValueError('Reader record integrity failure')
    record['record_sha256'] = checksum
    return record


def reservation(request, manifest):
    prices = manifest['pricing_usd_per_million']
    return ((len(request['prompt'].encode('utf-8')) + 512)*prices['input'] +
            manifest['max_output_tokens']*prices['output'])/1e6


def usage_cost(usage, manifest, fallback):
    if not isinstance(usage, dict): return fallback
    inp, out = usage.get('prompt_tokens'), usage.get('completion_tokens')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
           for v in (inp, out)):
        return fallback
    prices = manifest['pricing_usd_per_million']
    return (inp*prices['input'] + out*prices['output'])/1e6


def summarize(directory):
    manifest, requests = load_prepared(directory)
    run_id = digest(manifest)
    groups = {c: {} for c in manifest['conditions']}
    spent, models, statuses = 0., Counter(), Counter()
    for request in requests:
        path = directory/'records'/(request['request_id']+'.json')
        if not path.exists(): continue
        record = load_response(path, run_id, request)
        gen = record['generation']
        spent += record['accounted_cost_usd']
        statuses[gen['status']] += 1
        if gen['actual_model']: models[gen['actual_model']] += 1
        f1, kind = score_answer(gen['answer'], request['references_for_scoring_only'])
        usage = gen['usage'] or {}
        groups[request['condition']][request['question_id']] = {
            'paper_id': request['paper_id'], 'answer_f1': f1, 'best_reference_type': kind,
            'success': float(gen['status'] == 'ok'), 'prompt_tokens': usage.get('prompt_tokens'),
            'completion_tokens': usage.get('completion_tokens'), 'answer': gen['answer']}
    paired = set.intersection(*(set(g) for g in groups.values()))
    baseline, candidate = manifest['conditions']
    rows = [{'paper_id': groups[baseline][q]['paper_id'], 'variants': {
             c: {k: groups[c][q][k] for k in ('answer_f1', 'success', 'prompt_tokens', 'completion_tokens')}
             for c in groups}} for q in sorted(paired)]
    summary = {'run_id': run_id, 'scheduled_questions': len(manifest['question_ids']),
               'completed_requests': sum(statuses.values()), 'paired_questions': len(paired),
               'complete': len(paired) == len(manifest['question_ids']), 'statuses': dict(statuses),
               'actual_models': dict(models), 'mixed_actual_models': len(models) > 1,
               'paid_tier_equivalent_accounted_usd': spent,
               'condition_results': {c: {'completed': len(g),
                   'paired_answer_f1': sum(g[q]['answer_f1'] for q in paired)/len(paired) if paired else None}
                   for c, g in groups.items()},
               'paired_comparison': paired_ci(rows, baseline, candidate) if rows else None,
               'limitations': ['Model ID is an API alias; backend weights are not independently pinned.',
                              'Context budgets use the same BGE tokenizer proxy; actual reader prompt usage is recorded.',
                              'Incomplete runs are diagnostics, not full-dev benchmark results.',
                              'This evaluates a selection change, not a new dependency-closure method.']}
    atomic_json(directory/'report.json', summary)
    return summary


def execute(args, client=None):
    manifest, requests = load_prepared(args.output)
    if source_hash() != manifest['rag_source_sha256'] or sha(Path(__file__).read_bytes()) != manifest['script_sha256']:
        raise ValueError('Reader code changed since preparation; preserve the prepared version or create a new experiment')
    run_id = digest(manifest)
    lock = args.output/'RUNNING.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        try: os.write(fd, str(os.getpid()).encode())
        finally: os.close(fd)
        record_dir, attempt_dir = args.output/'records', args.output/'attempts'
        record_dir.mkdir(exist_ok=True); attempt_dir.mkdir(exist_ok=True)
        prior = {}
        for request in requests:
            path = record_dir/(request['request_id']+'.json')
            if path.exists(): prior[request['request_id']] = load_response(path, run_id, request)
        spent = sum(record['accounted_cost_usd'] for record in prior.values())
        models = {record['generation']['actual_model'] for record in prior.values()
                  if record['generation']['actual_model']}
        if len(models) > 1: raise ValueError('Existing responses contain different actual model identities')
        done, failures = 0, 0
        for request in requests:
            path = record_dir/(request['request_id']+'.json')
            attempt_path = attempt_dir/(request['request_id']+'.json')
            if request['request_id'] in prior: continue
            if attempt_path.exists():
                raise RuntimeError('An interrupted request has no persisted response; reconcile it before resuming, do not silently repeat it')
            if args.max_new_requests and done >= args.max_new_requests: break
            reserved = reservation(request, manifest)
            if spent + reserved > args.cost_cap_usd:
                print('Stopped before request: conservative cost allowance would exceed cap', flush=True)
                break
            if client is None: client = make_client(manifest['provider'])
            start = datetime.now(timezone.utc).isoformat()
            atomic_json(attempt_path, {'run_id': run_id, 'request_id': request['request_id'],
                                      'started_at': start, 'reserved_cost_usd': reserved})
            before = time.perf_counter()
            gen = generate(client, manifest['requested_model'], request['prompt'],
                           max_tokens=manifest['max_output_tokens'], max_attempts=1,
                           reasoning_effort=manifest['reasoning_effort'])
            cost = usage_cost(gen.usage, manifest, reserved)
            record = {'run_id': run_id, 'request_sha256': digest(request), 'question_id': request['question_id'],
                      'condition': request['condition'], 'generation': asdict(gen), 'started_at': start,
                      'finished_at': datetime.now(timezone.utc).isoformat(),
                      'generation_seconds': time.perf_counter()-before,
                      'reserved_cost_usd': reserved, 'accounted_cost_usd': cost}
            record['record_sha256'] = digest(record)
            atomic_json(path, record)
            spent += cost; done += 1
            if gen.actual_model: models.add(gen.actual_model)
            failures = 0 if gen.status == 'ok' else failures + 1
            if done % 10 == 0: print(f'New requests {done}; accounted USD {spent:.4f}; last status {gen.status}', flush=True)
            if gen.status_code in (400, 401, 403, 404, 429) or failures >= 3 or len(models) > 1:
                print(f'Stopped for reader status: {gen.status}/{gen.error_type}/{gen.status_code}', flush=True)
                break
            if args.delay: time.sleep(args.delay)
        report = summarize(args.output)
        print(json.dumps(report, indent=2))
        return report
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--run', type=Path, required=True)
    prep.add_argument('--selection-run', action='store_true', help='Use fresh shared-retrieval selection records')
    prep.add_argument('--candidate-policy', default='reranked_pool_fill', choices=['reranked_pool_fill','mmr_pool_fill','dependency_bundle'])
    prep.add_argument('--dataset', type=Path, default=ROOT/'data/benchmarks/qasper/qasper-dev-v0.3.json')
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--provider', default='gemini', choices=['gemini'])
    prep.add_argument('--model', default='gemini-2.5-flash')
    prep.add_argument('--reasoning-effort', default='none')
    prep.add_argument('--max-tokens', type=int, default=512)
    prep.add_argument('--seed', type=int, default=42)
    prep.add_argument('--input-price', type=float, default=.30)
    prep.add_argument('--output-price', type=float, default=2.50)
    run = sub.add_parser('execute')
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--max-new-requests', type=int, default=0)
    run.add_argument('--cost-cap-usd', type=float, required=True)
    run.add_argument('--delay', type=float, default=.5)
    show = sub.add_parser('report')
    show.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        if args.max_tokens <= 0 or args.input_price < 0 or args.output_price < 0:
            parser.error('Invalid generation or pricing limits')
        prepare(args)
    elif args.command == 'execute':
        if args.max_new_requests < 0 or not math.isfinite(args.cost_cap_usd) or args.cost_cap_usd <= 0 or args.delay < 0:
            parser.error('Invalid execution limits')
        execute(args)
    else: print(json.dumps(summarize(args.output), indent=2))


if __name__ == '__main__': main()
