"""Evidence selection ablation with the saved reader context held byte-for-byte fixed."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_rag_runs import load_run, digest
from scripts.analyze_qasper_bottlenecks import aggregate, paired_ci
from bl_pipeline.rag.stage_wise_benchmark import compute_paragraph_f1


def analyze(run, output):
    manifest, records = load_run(run)
    if set(records) != set(manifest['question_ids']):
        raise ValueError('A complete frozen run is required')
    rows = []
    ks = (1, 2, 3, 5, 10, 30)
    for qid in manifest['question_ids']:
        r = records[qid]
        retrieval = r['retrieval']
        variants = {}
        for k in ks:
            ranking = retrieval['rankings']['reranked'][:k] if not retrieval['gate']['abstain'] else []
            evidence = list(dict.fromkeys(e for chunk in ranking for e in chunk['evidence']
                            if e.strip() and e.removeprefix('FLOAT SELECTED: ').strip() in retrieval['context']))
            f1, precision, recall = max((compute_paragraph_f1(evidence, ref['evidence'])
                                        for ref in r['references']), key=lambda x: x[0])
            variants[f'k{k}'] = {'evidence_f1': f1, 'precision_best_f1_reference': precision,
                                 'recall_best_f1_reference': recall, 'predicted_units': len(evidence)}
            if k == manifest['pipeline']['evidence_k'] and evidence != r['predicted_evidence']:
                raise ValueError(f'Baseline citations did not reproduce: {qid}')
        rows.append({'question_id': qid, 'paper_id': r['paper_id'], 'variants': variants})
    baseline = f'k{manifest["pipeline"]["evidence_k"]}'
    result = {'run_id': digest(manifest), 'questions': len(rows),
              'context_policy': 'Saved context is unchanged for every variant',
              'selection': 'First k reranked chunks, union of their source paragraphs visible in the saved context',
              'metrics': {f'k{k}': aggregate([r['variants'][f'k{k}'] for r in rows]) for k in ks},
              'comparisons': {f'k{k}_minus_{baseline}': paired_ci(rows, baseline, f'k{k}')
                              for k in ks if f'k{k}' != baseline},
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'limitations': ['Exploratory dev parameter sweep; no claim of held-out improvement.',
                             'Evidence scoring does not show which passages the reader actually used.',
                             'A lower citation count is not a substitute for detecting genuinely supporting evidence.']}
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: {m: v['mean'] for m, v in metrics.items()}
                      for k, metrics in result['metrics'].items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.run, args.output)
