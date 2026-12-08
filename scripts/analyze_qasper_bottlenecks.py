"""Audit frozen QASPER retrieval and replay context policies without model inference.

Gold annotations are used only after context selection, for scoring and failure
attribution. The original context must reproduce exactly before any comparison.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bl_pipeline.rag.config import load_token_counter
from bl_pipeline.rag.engine import DocumentBM25
from bl_pipeline.rag.qasper_adapter import qasper_elements
from bl_pipeline.rag.structured_chunker import StructurePreservingChunker
from bl_pipeline.rag.token_budgeter import RetrievedFocalItem, SemanticTokenBudgeter
from bl_pipeline.rag.stage_wise_benchmark import (
    compute_paragraph_f1, context_metrics, ranking_metrics, references, summarize,
)
from scripts.audit_qasper_research_inputs import normalize_evidence
from scripts.compare_rag_runs import load_run, digest


def reconstruct_chunks(paper_id, paper):
    """Reproduce engine IDs; every saved ranking is subsequently checked against these."""
    elements = qasper_elements(paper_id, paper)
    chunks = StructurePreservingChunker().chunk_elements(elements, paper_id=paper_id)
    mapping = {c.chunk_id: str(uuid.uuid5(uuid.NAMESPACE_URL,
               f'{c.paper_id}:{c.section_path}:{i}:{c.content}')) for i, c in enumerate(chunks)}
    for chunk in chunks:
        old = chunk.chunk_id
        chunk.chunk_id = mapping[old]
        chunk.parent_id = mapping.get(chunk.parent_id, chunk.parent_id)
    return elements, {c.chunk_id: c for c in chunks if c.element_type != 'parent'}, {
        c.chunk_id: c for c in chunks if c.element_type == 'parent'}


def chunk_evidence(chunk):
    return list(dict.fromkeys(chunk.metadata.get('source_evidence', [chunk.content])))


def make_items(record, children, parents, policy):
    retrieval = record['retrieval']
    ranking = retrieval['rankings']['reranked']
    score_by_id = dict(zip((c['chunk_id'] for c in ranking), retrieval['rerank_scores']))
    ids = ([c['chunk_id'] for c in ranking] if policy == 'ranked_pool'
           else retrieval['selected_ids'])
    if retrieval['gate']['abstain']:
        ids = []
    items = []
    for cid in ids:
        chunk = children[cid]
        parent_text = parents[chunk.parent_id].content if policy.startswith('parent') else ''
        if policy == 'parent_bm25':
            paragraphs = parent_text.split('\n\n')
            scores = DocumentBM25(paragraphs).score(record['question'])
            parent_text = '\n\n'.join(paragraphs[i] for i in
                                     sorted(range(len(paragraphs)), key=lambda i: (-scores[i], i)))
        items.append(RetrievedFocalItem(cid, chunk.paper_id, chunk.element_type, chunk.content,
                     score_by_id[cid], chunk.section_path, chunk.page,
                     parent_section_text=parent_text))
    return items


def validate_record(record, children, parents, config, counter):
    retrieval = record['retrieval']
    for stage, ranking in retrieval['rankings'].items():
        for entry in ranking:
            chunk = children.get(entry['chunk_id'])
            if chunk is None or chunk_evidence(chunk) != entry['evidence']:
                raise ValueError(f'Chunk reconstruction differs: {record["question_id"]}/{stage}')
    expected = [] if retrieval['gate']['abstain'] else [
        c['chunk_id'] for c in retrieval['rankings']['reranked'][:config['evidence_k']]]
    if expected != retrieval['selected_ids']:
        raise ValueError('Saved evidence selection differs from manifest policy')
    policy = 'parent' if config['expand_parents'] else 'focal'
    items = make_items(record, children, parents, policy)
    packed = SemanticTokenBudgeter(config['context_budget'], counter).pack(items, record['question'])
    if (packed.text != retrieval['context'] or packed.token_count != retrieval['context_tokens']
            or packed.omitted_ids != retrieval['omitted_ids']):
        raise ValueError(f'Original context did not reproduce: {record["question_id"]}')


def complete(evidence, ref_sets):
    return any(ref <= evidence for ref in ref_sets)


def attribute_failure(record, elements, children):
    refs = record['references']
    ref_sets = [set(r['evidence']) for r in refs if r['evidence']]
    if not ref_sets:
        return 'no_gold_evidence', {}
    source = {e for element in elements for e in element.metadata['source_evidence']}
    normalized = {normalize_evidence(e) for e in source}
    indexed = {e for chunk in children.values() for e in chunk_evidence(chunk)}
    retrieval = record['retrieval']
    pool = {e for c in retrieval['rankings']['reranked'] for e in c['evidence']}
    selected = set(retrieval['selected_evidence'])
    final = bool(context_metrics(retrieval['context'], refs)['complete_reference_coverage'])
    flags = {'source_complete_exact': complete(source, ref_sets),
             'source_complete_normalized': any(all(normalize_evidence(e) in normalized for e in s)
                                               for s in ref_sets),
             'index_complete': complete(indexed, ref_sets),
             'candidate_complete': complete(pool, ref_sets),
             'selection_complete': complete(selected, ref_sets), 'context_complete': final}
    if final:
        label = 'complete_in_context'
    elif not flags['source_complete_exact']:
        label = 'source_format_mismatch' if flags['source_complete_normalized'] else 'source_missing'
    elif not flags['index_complete']:
        label = 'index_loss'
    elif not flags['candidate_complete']:
        label = 'candidate_retrieval'
    elif not flags['selection_complete']:
        label = 'top_k_selection'
    else:
        label = 'context_packing'
    return label, flags


def score_context(packed, items, children, refs):
    evidence = list(dict.fromkeys(e for item in items for e in chunk_evidence(children[item.item_id])
                    if e.strip() and e.removeprefix('FLOAT SELECTED: ').strip() in packed.text))
    return {**context_metrics(packed.text, refs), 'tokens': packed.token_count,
            'evidence_f1': max(compute_paragraph_f1(evidence, r['evidence'])[0] for r in refs),
            'focal_units_included': len(packed.included_ids), 'focal_units_omitted': len(packed.omitted_ids)}


def aggregate(rows):
    keys = sorted(set().union(*(set(row) for row in rows)))
    return {key: {'n': sum(row.get(key) is not None for row in rows),
                  'mean': float(np.mean([row[key] for row in rows if row.get(key) is not None]))
                  if any(row.get(key) is not None for row in rows) else None}
            for key in keys}


def paired_ci(rows, left, right, samples=10000, seed=42):
    """Question-weighted differences; resample entire papers, never individual QA rows."""
    papers = sorted({r['paper_id'] for r in rows})
    pindex = {p: i for i, p in enumerate(papers)}
    keys = sorted(set().union(*(set(r['variants'][left]) & set(r['variants'][right]) for r in rows)))
    sums = np.zeros((len(papers), len(keys)))
    counts = np.zeros_like(sums)
    for row in rows:
        for j, key in enumerate(keys):
            a, b = row['variants'][left].get(key), row['variants'][right].get(key)
            if a is not None and b is not None:
                sums[pindex[row['paper_id']], j] += b - a
                counts[pindex[row['paper_id']], j] += 1
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(papers), np.full(len(papers), 1 / len(papers)), size=samples)
    numerator, denominator = weights @ sums, weights @ counts
    result = {}
    for j, key in enumerate(keys):
        valid = denominator[:, j] > 0
        if counts[:, j].sum() == 0:
            continue
        boot = numerator[valid, j] / denominator[valid, j]
        result[key] = {'paired_n': int(counts[:, j].sum()),
                      'difference_right_minus_left': float(sums[:, j].sum() / counts[:, j].sum()),
                      'paper_cluster_95ci': np.quantile(boot, [.025, .975]).tolist()}
    return result


def analyze(directory, dataset, output, budgets=(1024, 2048, 4096), allow_partial=False, samples=10000):
    manifest, records = load_run(directory)
    complete_run = set(records) == set(manifest['question_ids'])
    if not complete_run and not allow_partial:
        raise ValueError('Full manifest question set required; use --allow-partial only for labeled diagnostics')
    if set(records) - set(manifest['question_ids']):
        raise ValueError('Unexpected question records')
    if manifest.get('oracle_gold_evidence'):
        raise ValueError('Gold-context diagnostics cannot be replayed as retrieval experiments')
    raw = dataset.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest['dataset_sha256']:
        raise ValueError('Dataset differs from frozen run')
    data = json.loads(raw)
    counter = lru_cache(maxsize=4096)(load_token_counter(manifest['tokenizer']))
    config = manifest['pipeline']
    if config['context_budget'] not in budgets:
        budgets = tuple(sorted(set(budgets) | {config['context_budget']}))
    policies = ('focal', 'parent', 'parent_bm25', 'ranked_pool')
    variants = [f'{policy}_{budget}' for budget in budgets for policy in policies]
    rows, paper_cache, stages = [], {}, defaultdict(list)
    for qid in manifest['question_ids']:
        if qid not in records:
            continue
        record = records[qid]
        pid = record['paper_id']
        if pid not in paper_cache:
            paper_cache[pid] = reconstruct_chunks(pid, data[pid])
        elements, children, parents = paper_cache[pid]
        qa = next(q for q in data[pid]['qas'] if q['question_id'] == qid)
        if record['references'] != references(qa) or record['question'] != qa['question']:
            raise ValueError('Saved question or references differ from dataset')
        validate_record(record, children, parents, config, counter)
        label, flags = attribute_failure(record, elements, children)
        ref_sets = [set(r['evidence']) for r in record['references'] if r['evidence']]
        groups = ['all']
        if ref_sets:
            groups += ['with_evidence']
            if all(len(s) > 1 for s in ref_sets): groups += ['multiple_evidence_required']
            if all(any(e.startswith('FLOAT SELECTED') for e in s) for s in ref_sets):
                groups += ['float_evidence_required']
            else: groups += ['text_only_reference_available']
        else: groups += ['without_evidence']
        groups += ['type_' + kind for kind in {r['type'] for r in record['references']}]
        result = {'question_id': qid, 'paper_id': pid, 'question': record['question'],
                  'source_record_sha256': record['record_sha256'], 'failure_category': label,
                  'stages': flags, 'groups': groups, 'variants': {}}
        for policy in policies:
            items = make_items(record, children, parents, policy)
            for budget in budgets:
                packed = SemanticTokenBudgeter(budget, counter).pack(items, record['question'])
                result['variants'][f'{policy}_{budget}'] = score_context(packed, items, children, record['references'])
        for stage, ranking in record['retrieval']['rankings'].items():
            for k in (5, 10, 20, 30):
                metric = ranking_metrics(ranking, record['references'], k)
                if metric is not None:
                    stages[f'{stage}@{k}'].append(metric)
        rows.append(result)
        if len(rows) % 100 == 0:
            print(f'Replayed {len(rows)}/{len(records)}', flush=True)
    group_summaries = {}
    for group in sorted({group for row in rows for group in row['groups']}):
        subset = [row for row in rows if group in row['groups']]
        group_summaries[group] = {'questions': len(subset), 'failure_counts': dict(Counter(
            row['failure_category'] for row in subset)), 'variants': {
            variant: aggregate([row['variants'][variant] for row in subset]) for variant in variants}}
    comparisons = {}
    for budget in budgets:
        for policy in ('focal', 'parent_bm25', 'ranked_pool'):
            left, right = f'parent_{budget}', f'{policy}_{budget}'
            comparisons[f'{right}_minus_{left}'] = paired_ci(rows, left, right, samples=samples)
    transitions = Counter(f'selected_{r["stages"]["selection_complete"]}_context_{r["stages"]["context_complete"]}'
                          for r in rows if r['stages'])
    result = {'source_run': str(directory), 'run_id': digest(manifest),
              'dataset_sha256': manifest['dataset_sha256'], 'source_sha256': manifest['source_sha256'],
              'analysis_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'complete_question_set': complete_run, 'questions': len(rows),
              'papers': len(paper_cache), 'baseline_context_reproduced_exactly': len(rows),
              'tokenizer': manifest['tokenizer'],
              'tokenizer_role': 'encoder proxy; no reader selected for this retrieval-only run',
              'manifest_tokenizer_proxy_flag': manifest['tokenizer_is_proxy'],
              'budgets': list(budgets), 'policies': {
                  'focal': 'Original selected focal chunks, no expansion.',
                  'parent': 'Original selected focal chunks, then parent paragraphs in source order.',
                  'parent_bm25': 'Same focal chunks, then per-parent paragraphs ordered by query BM25.',
                  'ranked_pool': 'Fill budget with whole chunks from the same full reranked candidate pool; no expansion.'},
              'bootstrap': {'samples': samples, 'seed': 42, 'unit': 'paper', 'estimator': 'question-weighted mean'},
              'selection_to_context_transitions': dict(transitions),
              'stage_ranking_metrics': {k: aggregate(v) for k, v in stages.items()},
              'groups': group_summaries, 'paired_policy_comparisons': comparisons,
              'saved_run_summary': summarize(list(records.values()), set(manifest['generation_ids'])),
              'limitations': ['This evaluates text/evidence coverage, not answer quality or semantic sufficiency.',
                             'Input is supplied QASPER text and float captions, not parsed PDFs or images.',
                             'Policies see questions and source text only; gold is used after packing for scoring.',
                             'Budget comparisons use the same tokenizer proxy, not a chosen reader tokenizer.',
                             'Differences on dev are exploratory; no multiple-comparison correction or held-out confirmation.',
                             'Normalized source availability is a diagnostic; scoring retains exact official evidence strings.']}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'analysis.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    with (output / 'question-analysis.jsonl').open('w', encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps({'questions': len(rows), 'complete': complete_run,
                      'failures': group_summaries['all']['failure_counts'],
                      'transitions': dict(transitions)}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data/benchmarks/qasper/qasper-dev-v0.3.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budgets', type=int, nargs='+', default=[1024, 2048, 4096])
    parser.add_argument('--bootstrap-samples', type=int, default=10000)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    if min(args.budgets) <= 0 or args.bootstrap_samples <= 0:
        parser.error('Budgets and bootstrap samples must be positive')
    analyze(args.run, args.dataset, args.output, tuple(args.budgets), args.allow_partial, args.bootstrap_samples)
