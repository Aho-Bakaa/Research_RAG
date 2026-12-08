"""Fresh QASPER selection experiment: shared real retrieval, four context arms.

Reader generation is separate. Gold evidence is used only for scoring, never for
retrieval, bundle proposal, context selection, or supporting citation selection.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bl_pipeline.rag.config import RAGConfig, load_token_counter
from bl_pipeline.rag.engine import ScientificRAG
from bl_pipeline.rag.evidence_selector import SupportingEvidenceSelector
from bl_pipeline.rag.run_stage_wise_qasper import (
    atomic_json, bind_manifest, digest, preserve_source, qasper_elements, source_hash,
)
from bl_pipeline.rag.stage_wise_benchmark import (
    references, context_metrics, compute_paragraph_f1, complete_reference,
)
from scripts.analyze_qasper_bottlenecks import paired_ci

DENSE_REVISION = '5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'
RERANK_REVISION = '233902d25c440f23af6f7d6e94d2946bac0bee0a'
POLICIES = ('parent_expansion', 'reranked_pool_fill', 'mmr_pool_fill', 'dependency_bundle')
CITATIONS = ('all_focal', 'top_k_chunks', 'paragraph_calibrated', 'all_visible')


def metric_row(record, policy):
    refs = record['references']; result = record['conditions'][policy]
    trace = result['retrieval']
    gold_sets = [set(r['evidence']) for r in refs if r['evidence']]
    diag = trace.get('dependency_diagnostics') or {}
    decisions = diag.get('bundle_decisions', [])
    values = {**context_metrics(trace['context'], refs), 'tokens': trace['context_tokens'],
              'empty_context': float(not trace['context']),
              'bundle_rejection_fraction': (sum(not d['admitted'] for d in decisions)/len(decisions)) if decisions else None}
    for name, evidence in result['citations'].items():
        f1, precision, recall = max((compute_paragraph_f1(evidence, r['evidence']) for r in refs), key=lambda x:x[0])
        values.update({f'{name}_f1': f1, f'{name}_precision': precision, f'{name}_recall': recall,
                       f'{name}_count': len(evidence),
                       f'{name}_complete': float(complete_reference(evidence, gold_sets)) if gold_sets else None})
    return values


def summarize(directory, manifest, records):
    rows = [{'paper_id': r['paper_id'], 'variants': {p: metric_row(r, p) for p in POLICIES}} for r in records]
    aggregate = {}
    for policy in POLICIES:
        aggregate[policy] = {}
        for metric in rows[0]['variants'][policy] if rows else []:
            values = [r['variants'][policy][metric] for r in rows if r['variants'][policy][metric] is not None]
            aggregate[policy][metric] = {'n': len(values), 'mean': sum(values)/len(values) if values else None}
    by_answerability = {}
    for label in ('answerable', 'mixed', 'unanswerable'):
        selected = []
        for record in records:
            kinds = {r['type'] for r in record['references']}
            group = 'unanswerable' if kinds == {'none'} else 'mixed' if 'none' in kinds else 'answerable'
            if group == label:
                selected.append(record)
        by_answerability[label] = {'n': len(selected), 'evidence_f1': {
            p: {c: sum(metric_row(r, p)[c+'_f1'] for r in selected)/len(selected) if selected else None
                for c in CITATIONS} for p in POLICIES}}
    result = {'experiment': 'fresh_shared_retrieval_selection_dev', 'run_id': digest(manifest),
        'questions': len(records), 'papers': len({r['paper_id'] for r in records}),
        'complete': len(records) == len(manifest['question_ids']),
        'full_dev': len(records) == manifest['dataset_questions'],
        'generation_calls': 0, 'aggregate': aggregate, 'by_answerability': by_answerability,
        'versus_parent': {p: paired_ci(rows, 'parent_expansion', p) for p in POLICIES if p != 'parent_expansion'},
        'note': 'Exploratory dev comparison; identical retrieval per question and maximum proxy-token budget. Actual usage differs. No answer-F1 or SOTA claim.'}
    atomic_json(directory/'report.json', result)
    for policy in POLICIES:
        for citation in CITATIONS:
            path = directory/f'predictions-{policy}-{citation}.jsonl'
            with path.open('w', encoding='utf-8') as out:
                for r in records:
                    out.write(json.dumps({'question_id': r['question_id'], 'predicted_answer': '',
                        'predicted_evidence': r['conditions'][policy]['citations'][citation]})+'\n')
    return result


def run(args):
    import torch
    torch.set_num_threads(args.threads)
    raw = args.dataset.read_bytes(); data = json.loads(raw)
    all_questions = [(pid, qa) for pid, paper in data.items() for qa in paper['qas']]
    selected = all_questions[:args.max_questions] if args.max_questions else all_questions
    qids = [qa['question_id'] for _, qa in selected]
    cache = Path.home()/'.cache/huggingface/hub'
    dense = cache/f'models--BAAI--bge-small-en-v1.5/snapshots/{DENSE_REVISION}'
    reranker = cache/f'models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots/{RERANK_REVISION}'
    if not dense.is_dir() or not reranker.is_dir():
        raise ValueError('Pinned local model snapshots must exist; no automatic download or model fallback')
    config = RAGConfig(dense_model=str(dense), reranker_model=str(reranker),
                       evidence_selection_policy='paragraph_calibrated', context_budget=2048)
    configs = {p: replace(config, context_policy=p) for p in POLICIES}
    manifest = {'schema_version': 1, 'experiment': 'fresh_shared_retrieval_selection_dev',
        'question_ids': qids, 'dataset_questions': len(all_questions),
        'dataset_sha256': hashlib.sha256(raw).hexdigest(), 'source_sha256': source_hash(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'dense_revision': DENSE_REVISION, 'reranker_revision': RERANK_REVISION,
        'configurations': {name: cfg.to_dict() for name, cfg in configs.items()},
        'citation_policies': list(CITATIONS), 'tokenizer': 'hf:'+str(dense), 'tokenizer_role': 'proxy',
        'retrieval_scope': 'known_paper', 'threads': args.threads,
        'protocol': 'Fixed four context arms, fixed citation policies. One shared top-30 retrieval/reranking per question. No oracle, no generation, no hyperparameter search.'}
    bind_manifest(args.output, manifest)
    lock = args.output/'RUNNING.lock'
    fd = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        try:
            os.write(fd, str(os.getpid()).encode())
        finally:
            os.close(fd)
        preserve_source(args.output, manifest['source_sha256'])
        (args.output/'experiment-script.py').write_bytes(Path(__file__).read_bytes())
        record_dir = args.output/'records'; record_dir.mkdir(exist_ok=True)
        counter = lru_cache(maxsize=8192)(load_token_counter(manifest['tokenizer']))
        rag = None; current_pid = None; records = []
        start = time.perf_counter()
        for pid, qa in selected:
            qid = qa['question_id']; dest = record_dir/(digest(qid)+'.json')
            if dest.exists():
                record = json.loads(dest.read_text(encoding='utf-8'))
                check = record.pop('record_sha256')
                if check != digest(record) or record['run_id'] != digest(manifest):
                    raise ValueError('Existing record does not match the immutable experiment')
                record['record_sha256'] = check
            else:
                if rag is None:
                    rag = ScientificRAG(config, counter)
                if current_pid != pid:
                    rag.index_elements(qasper_elements(pid, data[pid]))
                    current_pid = pid
                before = time.perf_counter()
                traces = rag.retrieve_variants(qa['question'], configs, pid)
                by_id = {c.chunk_id:c for c in rag.chunks}
                conditions = {}
                shared_ranking = None
                for name, trace in traces.items():
                    if shared_ranking is None:
                        shared_ranking = trace['rankings']
                    elif trace['rankings'] != shared_ranking:
                        raise AssertionError('Policy arms did not share the identical candidate ranking')
                    if trace['context_tokens'] > config.context_budget:
                        raise AssertionError('Context budget exceeded')
                    ordered = [(by_id[c['chunk_id']], score) for c, score in
                               zip(trace['rankings']['reranked'], trace['rerank_scores'])]
                    score_by_id = {c.chunk_id:score for c,score in ordered}
                    focal = [(by_id[cid], score_by_id[cid]) for cid in trace['focal_ids']]
                    citations = {'paragraph_calibrated': trace['delivered_evidence'],
                                 'all_visible': trace['selection_trace']['visible_evidence']}
                    for citation in ('all_focal', 'top_k_chunks'):
                        _, delivered, _ = SupportingEvidenceSelector(policy=citation).select_evidence(
                            qa['question'], ordered, focal, trace['context'], gate_abstain=trace['gate']['abstain'])
                        citations[citation] = delivered
                    conditions[name] = {'retrieval': trace, 'citations': citations}
                record = {'question_id': qid, 'paper_id': pid, 'question': qa['question'],
                    'references': references(qa), 'run_id': digest(manifest), 'conditions': conditions,
                    'seconds_all_arms_shared_retrieval': time.perf_counter()-before}
                record['record_sha256'] = digest(record)
                atomic_json(dest, record)
            records.append(record)
            if len(records)%10 == 0:
                print(f'Completed {len(records)}/{len(selected)} questions; elapsed {time.perf_counter()-start:.1f}s', flush=True)
        report = summarize(args.output, manifest, records)
        print(json.dumps({'questions': report['questions'], 'full_dev': report['full_dev'],
            'results': {p: {k:v['mean'] for k,v in values.items() if k in
                ('complete_reference_coverage','tokens','empty_context','paragraph_calibrated_f1','top_k_chunks_f1')}
                for p,values in report['aggregate'].items()}}, indent=2))
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT/'data/benchmarks/qasper/qasper-dev-v0.3.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-questions', type=int, default=0, help='0 = full dev; positive = labeled prefix smoke test')
    run(parser.parse_args())
