"""Paired, paper-cluster bootstrap comparison for immutable QASPER run folders."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from bl_pipeline.rag.stage_wise_benchmark import (
    compute_paragraph_f1, context_metrics, ranking_metrics, score_answer,
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_run(directory):
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    run_id = digest(manifest)
    records = {}
    for path in (directory/'records').glob('*.json'):
        raw = json.loads(path.read_text(encoding='utf-8'))
        check = raw.pop('record_sha256', None)
        if check != digest(raw) or raw.get('run_id') != run_id:
            raise ValueError(f'Invalid record checksum/config for {path}')
        raw['record_sha256'] = check
        qid = raw['question_id']
        if qid in records:
            raise ValueError(f'Duplicate question {qid} in {directory}')
        records[qid] = raw
    return manifest, records


def per_question(record):
    refs = record['references']
    values = {
        'evidence_f1': max(compute_paragraph_f1(record['predicted_evidence'], r['evidence'])[0]
                           for r in refs),
    }
    for stage in ('dense', 'bm25', 'hybrid', 'reranked'):
        for k in (5, 10, 20):
            result = ranking_metrics(record['retrieval']['rankings'][stage], refs, k)
            if result is not None:
                for metric in ('hit', 'union_evidence_recall', 'complete_reference_coverage', 'mrr'):
                    values[f'{stage}@{k}.{metric}'] = result[metric]
    cm = context_metrics(record['retrieval']['context'], refs)
    for metric in ('gold_evidence_recall', 'complete_reference_coverage'):
        if cm[metric] is not None:
            values[f'context.{metric}'] = cm[metric]
    if record['generation']['status'] != 'not_requested':
        values['answer_f1'] = score_answer(record['predicted_answer'], refs)[0]
        values['answer_type'] = score_answer(record['predicted_answer'], refs)[1]
    return values


def paired_cluster_bootstrap(left, right, samples=10000, seed=42):
    """Resample papers and keep all within-paper question pairs together."""
    common = sorted(set(left) & set(right))
    papers = defaultdict(list)
    for qid in common:
        if left[qid]['paper_id'] != right[qid]['paper_id']:
            raise ValueError(f'Paper identity mismatch for {qid}')
        papers[left[qid]['paper_id']].append(qid)
    paper_ids = sorted(papers)
    if not paper_ids:
        raise ValueError('No matched paper/question records')
    left_values = {q: per_question(left[q]) for q in common}
    right_values = {q: per_question(right[q]) for q in common}
    metrics = sorted(set().union(*(set(left_values[q]) & set(right_values[q])
                                  for q in common)) - {'answer_type'})
    point = {}
    boot = {m: [] for m in metrics}
    rng = random.Random(seed)

    def means(selected_papers, metric):
        diffs = []
        for paper in selected_papers:
            for qid in papers[paper]:
                if metric in left_values[qid] and metric in right_values[qid]:
                    diffs.append(right_values[qid][metric] - left_values[qid][metric])
        return sum(diffs)/len(diffs) if diffs else None

    for metric in metrics:
        point[metric] = means(paper_ids, metric)
    for _ in range(samples):
        draw = [rng.choice(paper_ids) for _ in paper_ids]
        for metric in metrics:
            delta = means(draw, metric)
            if delta is not None:
                boot[metric].append(delta)
    intervals = {}
    for metric, values in boot.items():
        values.sort()
        matched_metric_questions = [q for q in common
                                    if metric in left_values[q] and metric in right_values[q]]
        intervals[metric] = {
            'left_mean': sum(left_values[q][metric] for q in matched_metric_questions) / len(matched_metric_questions),
            'right_mean': sum(right_values[q][metric] for q in matched_metric_questions) / len(matched_metric_questions),
            'paired_difference_right_minus_left': point[metric],
            'cluster_bootstrap_95ci': [values[int(.025*(len(values)-1))],
                                       values[int(.975*(len(values)-1))]] if values else None,
        }
    return {'matched_questions': len(common), 'matched_papers': len(paper_ids),
            'bootstrap_samples': samples, 'seed': seed, 'metrics': intervals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    parser.add_argument('--bootstrap-samples', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.bootstrap_samples <= 0:
        parser.error('--bootstrap-samples must be positive')
    left_manifest, left = load_run(args.left)
    right_manifest, right = load_run(args.right)
    if left_manifest['dataset_sha256'] != right_manifest['dataset_sha256']:
        raise ValueError('Runs use different dataset artifacts')
    result = {
        'left': str(args.left), 'right': str(args.right),
        'left_pipeline': left_manifest['pipeline'], 'right_pipeline': right_manifest['pipeline'],
        'comparison': paired_cluster_bootstrap(left, right, args.bootstrap_samples, args.seed),
        'interpretation': 'Positive differences favor right. Percentile intervals resample papers, preserving within-paper question clusters.',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result['comparison'], indent=2))


if __name__ == '__main__':
    main()
