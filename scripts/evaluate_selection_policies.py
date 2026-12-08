"""Comprehensive Evaluation of Context Selection Policies with a Fixed Reader.

Compares:
1. no_expansion (Control 1 / Baseline)
2. query_ranked_parent (Control 2)
3. current_parent (Existing ScientificRAG)
4. pool_filling (Greedy Pool Filling)
5. relevance_diversity (MMR & Section-Diversity)
6. dependency_bundles (Explicit Scientific Dependency Bundles)

All policies operate on the exact same candidate pool and maximum token budget (2048 tokens).
Evaluates full-dev (1005 questions) retrieval/coverage and paired live-reader generation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bl_pipeline.rag.config import load_token_counter
from bl_pipeline.rag.engine import DocumentBM25
from bl_pipeline.rag.llm_client import build_prompt, clean_answer
from bl_pipeline.rag.stage_wise_benchmark import (
    compute_paragraph_f1, compute_token_f1, context_metrics, references, score_answer,
)
from bl_pipeline.rag.token_budgeter import RetrievedFocalItem, SemanticTokenBudgeter
from scripts.analyze_qasper_bottlenecks import chunk_evidence, reconstruct_chunks
from scripts.compare_rag_runs import digest, load_run


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r'\w+', (text or '').lower()) if len(t) > 2]


def jaccard_similarity(tokens1: list[str], tokens2: list[str]) -> float:
    if not tokens1 or not tokens2:
        return 0.0
    s1, s2 = set(tokens1), set(tokens2)
    return len(s1 & s2) / len(s1 | s2)


def build_dependency_bundle(chunk, all_children_list):
    """Resolve explicit dependencies: referenced tables/figures, reverse cites, and sibling chunks."""
    cross_refs = []
    siblings = []

    # 1. Figure/Table mentions in chunk text
    num_refs = re.findall(r'\b(?:Table|Figure|Fig\.|Tab\.)\s*(\d+)', chunk.content, re.IGNORECASE)
    for other in all_children_list:
        if other.chunk_id == chunk.chunk_id:
            continue
        is_target_fig = any(k in other.section_path.lower() for k in ['figure', 'table'])
        if is_target_fig and any(re.search(rf'\b(?:Table|Figure|Fig\.|Tab\.)\s*{n}\b',
                                           other.content + ' ' + other.section_path, re.IGNORECASE)
                                 for n in num_refs):
            cross_refs.append(other.content)
        # Reverse cite: if chunk is a table/figure and other cites it
        if any(k in chunk.section_path.lower() for k in ['figure', 'table']):
            tbl_nums = re.findall(r'\b(?:Table|Figure|Fig\.|Tab\.)\s*(\d+)',
                                  chunk.section_path + ' ' + chunk.content[:100], re.IGNORECASE)
            if tbl_nums and any(re.search(rf'\b(?:Table|Figure|Fig\.|Tab\.)\s*{tn}\b',
                                          other.content, re.IGNORECASE) for tn in tbl_nums):
                cross_refs.append(other.content)

    # 2. Section siblings (adjacent chunks in same section)
    same_sec = [c for c in all_children_list if c.section_path == chunk.section_path and c.element_type != 'parent']
    if len(same_sec) > 1:
        try:
            idx = next(i for i, c in enumerate(same_sec) if c.chunk_id == chunk.chunk_id)
            if idx > 0:
                siblings.append(same_sec[idx - 1].content)
            if idx < len(same_sec) - 1:
                siblings.append(same_sec[idx + 1].content)
        except StopIteration:
            pass

    return list(dict.fromkeys(cross_refs)), list(dict.fromkeys(siblings))


POLICIES = [
    'no_expansion',          # Control 1: Top-k reranked child chunks only
    'query_ranked_parent',   # Control 2: Top-k reranked child chunks + BM25 query-ranked parent paragraphs
    'current_parent',        # Baseline: Top-k reranked child chunks + doc-order parent expansion
    'pool_filling',          # Greedy fill from 30 reranked candidates
    'relevance_diversity',   # MMR-style selection over 30 reranked candidates
    'dependency_bundles',    # Top-k focal items + explicit figure/table/sibling dependencies
]


def build_selection_items(record, children, parents, policy, question):
    retrieval = record['retrieval']
    ranking = retrieval['rankings']['reranked']
    score_by_id = dict(zip((c['chunk_id'] for c in ranking), retrieval['rerank_scores']))
    all_children = list(children.values())

    if retrieval['gate']['abstain']:
        return []

    if policy == 'no_expansion':
        ids = retrieval['selected_ids']
        return [
            RetrievedFocalItem(cid, children[cid].paper_id, children[cid].element_type,
                               children[cid].content, score_by_id.get(cid, 0.0),
                               children[cid].section_path, children[cid].page)
            for cid in ids
        ]

    elif policy == 'query_ranked_parent':
        ids = retrieval['selected_ids']
        items = []
        for cid in ids:
            c = children[cid]
            parent_text = parents[c.parent_id].content if c.parent_id in parents else ''
            if parent_text:
                paras = parent_text.split('\n\n')
                scores = DocumentBM25(paras).score(question)
                parent_text = '\n\n'.join(paras[i] for i in sorted(range(len(paras)), key=lambda i: (-scores[i], i)))
            items.append(RetrievedFocalItem(cid, c.paper_id, c.element_type, c.content,
                                           score_by_id.get(cid, 0.0), c.section_path, c.page,
                                           parent_section_text=parent_text))
        return items

    elif policy == 'current_parent':
        ids = retrieval['selected_ids']
        return [
            RetrievedFocalItem(cid, children[cid].paper_id, children[cid].element_type,
                               children[cid].content, score_by_id.get(cid, 0.0),
                               children[cid].section_path, children[cid].page,
                               parent_section_text=parents[children[cid].parent_id].content if children[cid].parent_id in parents else '')
            for cid in ids
        ]

    elif policy == 'pool_filling':
        ids = [c['chunk_id'] for c in ranking]
        return [
            RetrievedFocalItem(cid, children[cid].paper_id, children[cid].element_type,
                               children[cid].content, score_by_id.get(cid, 0.0),
                               children[cid].section_path, children[cid].page)
            for cid in ids
        ]

    elif policy == 'relevance_diversity':
        pool_ids = [c['chunk_id'] for c in ranking]
        pool_chunks = [children[cid] for cid in pool_ids]
        scores = [score_by_id.get(cid, 0.0) for cid in pool_ids]

        min_s, max_s = min(scores), max(scores)
        range_s = (max_s - min_s) if (max_s - min_s) > 1e-6 else 1.0
        norm_scores = [(s - min_s) / range_s for s in scores]
        tokenized_pool = [tokenize(c.content) for c in pool_chunks]

        selected_indices = []
        selected_sections = set()
        unselected = list(range(len(pool_ids)))

        while unselected:
            if not selected_indices:
                best_idx = 0
            else:
                best_idx = -1
                best_utility = -1e9
                for i in unselected:
                    rel = norm_scores[i]
                    max_sim = max(jaccard_similarity(tokenized_pool[i], tokenized_pool[s]) for s in selected_indices)
                    sec_penalty = 0.3 if pool_chunks[i].section_path in selected_sections else 0.0
                    utility = rel - 0.4 * max_sim - sec_penalty
                    if utility > best_utility:
                        best_utility = utility
                        best_idx = i
            unselected.remove(best_idx)
            selected_indices.append(best_idx)
            selected_sections.add(pool_chunks[best_idx].section_path)

        return [
            RetrievedFocalItem(pool_chunks[idx].chunk_id, pool_chunks[idx].paper_id,
                               pool_chunks[idx].element_type, pool_chunks[idx].content,
                               score_by_id.get(pool_chunks[idx].chunk_id, 0.0),
                               pool_chunks[idx].section_path, pool_chunks[idx].page)
            for idx in selected_indices
        ]

    elif policy == 'dependency_bundles':
        ids = retrieval['selected_ids']
        items = []
        for cid in ids:
            c = children[cid]
            cross_refs, siblings = build_dependency_bundle(c, all_children)
            items.append(RetrievedFocalItem(cid, c.paper_id, c.element_type, c.content,
                                           score_by_id.get(cid, 0.0), c.section_path, c.page,
                                           parent_section_text='',
                                           cross_reference_texts=cross_refs,
                                           sibling_texts=siblings))
        return items

    raise ValueError(f'Unknown policy: {policy}')


def paired_cluster_bootstrap(rows, left_key, right_key, metric_key, samples=5000, seed=42):
    """Cluster-bootstrap difference (right minus left) resampling whole papers."""
    papers = sorted({r['paper_id'] for r in rows})
    pindex = {p: i for i, p in enumerate(papers)}
    sums = np.zeros(len(papers))
    counts = np.zeros(len(papers))

    for r in rows:
        val_l = r['variants'][left_key].get(metric_key)
        val_r = r['variants'][right_key].get(metric_key)
        if val_l is not None and val_r is not None:
            sums[pindex[r['paper_id']]] += (val_r - val_l)
            counts[pindex[r['paper_id']]] += 1

    total_diff = sums.sum()
    total_count = counts.sum()
    if total_count == 0:
        return None

    mean_diff = total_diff / total_count
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(papers), np.full(len(papers), 1.0 / len(papers)), size=samples)
    boot_numer = weights @ sums
    boot_denom = weights @ counts
    valid = boot_denom > 0
    boot_diffs = boot_numer[valid] / boot_denom[valid]
    ci = np.quantile(boot_diffs, [0.025, 0.975]).tolist()

    return {
        'n': int(total_count),
        'mean_diff': float(mean_diff),
        'ci_95': ci,
        'p_positive': float((boot_diffs > 0).mean())
    }


def extract_delivered_evidence(packed_text, items, children):
    """Extract citation evidence units delivered inside the packed text."""
    evidence = []
    for item in items:
        ch = children.get(item.item_id)
        if ch:
            evs = chunk_evidence(ch)
            for e in evs:
                norm_e = e.removeprefix('FLOAT SELECTED: ').strip()
                if norm_e and norm_e in packed_text:
                    evidence.append(e)
    return list(dict.fromkeys(evidence))


def run_fulldev_selection(run_dir: Path, dataset_path: Path, out_dir: Path):
    """Run pure context selection & coverage replay across all 1,005 QASPER dev questions."""
    out_file = out_dir / 'fulldev_selection_summary.json'
    if out_file.exists():
        print(f"Loading existing full-dev summary from {out_file}")
        summary = json.loads(out_file.read_text(encoding='utf-8'))
        return summary, []

    print("=" * 70)
    print("STAGE 1: FULL-DEV SELECTION & COVERAGE EVALUATION (1,005 QUESTIONS)")
    print("=" * 70)

    manifest, records = load_run(run_dir)
    data = json.loads(dataset_path.read_bytes())
    counter = lru_cache(maxsize=8192)(load_token_counter(manifest['tokenizer']))
    budget = manifest['pipeline']['context_budget']
    budgeter = SemanticTokenBudgeter(budget, counter)

    qids = manifest['question_ids']
    paper_cache = {}
    rows = []
    policy_metrics = {p: defaultdict(list) for p in POLICIES}

    t0_all = time.perf_counter()
    for idx, qid in enumerate(qids):
        record = records[qid]
        pid = record['paper_id']
        if pid not in paper_cache:
            paper_cache[pid] = reconstruct_chunks(pid, data[pid])
        elements, children, parents = paper_cache[pid]

        q_text = record['question']
        refs = record['references']
        row = {'question_id': qid, 'paper_id': pid, 'variants': {}}

        for policy in POLICIES:
            t0 = time.perf_counter()
            items = build_selection_items(record, children, parents, policy, q_text)
            packed = budgeter.pack(items, q_text)
            sel_lat_ms = (time.perf_counter() - t0) * 1000.0

            evidence = extract_delivered_evidence(packed.text, items, children)
            cov = context_metrics(packed.text, refs)

            f1, prec, rec = 0.0, 0.0, 0.0
            if any(r['evidence'] for r in refs):
                f1, prec, rec = max((compute_paragraph_f1(evidence, r['evidence']) for r in refs),
                                    key=lambda x: x[0])

            var_metrics = {
                'context_tokens': packed.token_count,
                'selection_latency_ms': sel_lat_ms,
                'complete_reference_coverage': cov.get('complete_reference_coverage', 0.0),
                'union_evidence_recall': cov.get('union_evidence_recall', 0.0),
                'evidence_f1': f1,
                'evidence_precision': prec,
                'evidence_recall': rec,
                'delivered_units': len(evidence),
                'included_focal_items': len(packed.included_ids),
                'omitted_focal_items': len(packed.omitted_ids),
            }
            row['variants'][policy] = var_metrics
            for k, v in var_metrics.items():
                if v is not None:
                    policy_metrics[policy][k].append(v)

        rows.append(row)
        if (idx + 1) % 200 == 0 or (idx + 1) == len(qids):
            print(f"  Processed {idx + 1}/{len(qids)} questions ({time.perf_counter() - t0_all:.1f}s)", flush=True)

    summary = {
        'total_questions': len(rows),
        'context_budget': budget,
        'policies': {
            p: {k: {'mean': float(np.mean(vals)), 'median': float(np.median(vals)), 'std': float(np.std(vals))}
                for k, vals in p_dict.items()}
            for p, p_dict in policy_metrics.items()
        },
        'paired_comparisons_vs_no_expansion': {
            p: {m: paired_cluster_bootstrap(rows, 'no_expansion', p, m)
                for m in ['complete_reference_coverage', 'union_evidence_recall', 'evidence_f1', 'context_tokens']}
            for p in POLICIES if p != 'no_expansion'
        },
        'paired_comparisons_vs_current_parent': {
            p: {m: paired_cluster_bootstrap(rows, 'current_parent', p, m)
                for m in ['complete_reference_coverage', 'union_evidence_recall', 'evidence_f1', 'context_tokens']}
            for p in POLICIES if p != 'current_parent'
        }
    }

    out_file.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f"\nFull-dev selection summary saved to {out_file}")
    return summary, rows


def select_stratified_sample(records, qids, data, n_questions=20, seed=42):
    """Select a stratified sample of questions balanced across answer types and papers."""
    rng = np.random.default_rng(seed)
    by_type = defaultdict(list)

    for qid in qids:
        r = records[qid]
        ref = r['references'][0]
        kind = ref['type']
        by_type[kind].append(qid)

    # Stratified target counts (approximate representative distribution)
    # Extractive: 10, Abstractive: 5, Boolean: 3, Unanswerable/none: 2 = 20 total
    targets = {'extractive': 10, 'abstractive': 5, 'boolean': 3, 'none': 2}
    selected = []
    used_papers = set()

    for kind, target in targets.items():
        candidates = by_type.get(kind, [])
        rng.shuffle(candidates)
        picked = 0
        for qid in candidates:
            pid = records[qid]['paper_id']
            if pid not in used_papers or len(used_papers) >= 15:
                selected.append(qid)
                used_papers.add(pid)
                picked += 1
                if picked >= target:
                    break
        if picked < target:
            for qid in candidates:
                if qid not in selected:
                    selected.append(qid)
                    picked += 1
                    if picked >= target:
                        break

    return selected[:n_questions]


def generate_with_genai_client(client, model: str, prompt: str, max_retries: int = 5, retry_delay: float = 4.5):
    """Call Google GenAI SDK directly with rate-limit backoff."""
    for attempt in range(1, max_retries + 1):
        try:
            res = client.models.generate_content(
                model=model,
                contents=prompt,
                config={
                    'temperature': 0.0,
                    'max_output_tokens': 512,
                }
            )
            raw = res.text or ''
            ans = clean_answer(raw)
            usage = res.usage_metadata
            p_tokens = getattr(usage, 'prompt_token_count', None)
            c_tokens = getattr(usage, 'candidates_token_count', None)
            return {
                'status': 'ok' if ans else 'empty_answer',
                'answer': ans,
                'raw_answer': raw,
                'prompt_tokens': p_tokens,
                'completion_tokens': c_tokens,
                'actual_model': model,
                'error': None
            }
        except Exception as exc:
            err_msg = str(exc)
            if '429' in err_msg or 'RESOURCE_EXHAUSTED' in err_msg:
                print(f"    [Rate limit 429] Waiting {retry_delay * attempt:.1f}s before retry {attempt}...", flush=True)
                time.sleep(retry_delay * attempt)
            elif attempt == max_retries:
                return {
                    'status': 'error',
                    'answer': '',
                    'raw_answer': '',
                    'prompt_tokens': None,
                    'completion_tokens': None,
                    'actual_model': None,
                    'error': f"{type(exc).__name__}: {err_msg[:120]}"
                }
            else:
                time.sleep(2.0)
    raise AssertionError('Unreachable')


def run_fixed_reader_evaluation(run_dir: Path, dataset_path: Path, out_dir: Path,
                                n_questions: int = 20, model: str = 'gemini-3.5-flash-lite',
                                delay: float = 4.2, seed: int = 42):
    """Run live fixed-reader evaluation on paired contexts across all 6 selection policies."""
    print("\n" + "=" * 70)
    print(f"STAGE 2: FIXED-READER GENERATION EVALUATION ({n_questions} QUESTIONS x 6 POLICIES = {n_questions * 6} REQUESTS)")
    print(f"Reader Model: {model} (Temperature: 0, via google-genai)")
    print("=" * 70)

    manifest, records = load_run(run_dir)
    data = json.loads(dataset_path.read_bytes())
    counter = lru_cache(maxsize=8192)(load_token_counter(manifest['tokenizer']))
    budget = manifest['pipeline']['context_budget']
    budgeter = SemanticTokenBudgeter(budget, counter)

    sample_qids = select_stratified_sample(records, manifest['question_ids'], data, n_questions, seed)
    print(f"Selected {len(sample_qids)} stratified questions across {len({records[q]['paper_id'] for q in sample_qids})} unique papers.")

    # Initialize Google GenAI client
    from google import genai
    key = os.environ.get('GEMINI_API_KEY')
    if not key:
        env_p = ROOT / '.env'
        if env_p.exists():
            for line in env_p.read_text(encoding='utf-8').splitlines():
                if line.startswith('GEMINI_API_KEY='):
                    key = line.split('=', 1)[1].strip().strip('"').strip("'")
    if not key:
        raise ValueError('GEMINI_API_KEY not found in environment or .env')
    client = genai.Client(api_key=key)

    rec_dir = out_dir / 'live_records'
    rec_dir.mkdir(parents=True, exist_ok=True)

    paper_cache = {}
    rows = []
    total_reqs = len(sample_qids) * len(POLICIES)
    req_counter = 0

    t_start_all = time.perf_counter()
    for q_idx, qid in enumerate(sample_qids):
        record = records[qid]
        pid = record['paper_id']
        if pid not in paper_cache:
            paper_cache[pid] = reconstruct_chunks(pid, data[pid])
        elements, children, parents = paper_cache[pid]

        q_text = record['question']
        refs = record['references']
        row = {'question_id': qid, 'paper_id': pid, 'question': q_text, 'variants': {}}

        for policy in POLICIES:
            req_counter += 1
            req_id = hashlib.sha256(f"{qid}:{policy}:{seed}".encode()).hexdigest()[:16]
            rec_path = rec_dir / f"{req_id}.json"

            if rec_path.exists():
                live_record = json.loads(rec_path.read_text(encoding='utf-8'))
                if live_record.get('status') == 'ok':
                    row['variants'][policy] = live_record
                    continue

            t_sel0 = time.perf_counter()
            items = build_selection_items(record, children, parents, policy, q_text)
            packed = budgeter.pack(items, q_text)
            sel_lat_ms = (time.perf_counter() - t_sel0) * 1000.0

            prompt = build_prompt(q_text, packed.text)
            evidence = extract_delivered_evidence(packed.text, items, children)
            cov = context_metrics(packed.text, refs)

            # Call fixed reader LLM via google-genai
            t_gen0 = time.perf_counter()
            gen_res = generate_with_genai_client(client, model, prompt)
            gen_lat_s = time.perf_counter() - t_gen0

            ans_f1, ref_kind = score_answer(gen_res['answer'], refs)
            ev_f1, ev_prec, ev_rec = 0.0, 0.0, 0.0
            if any(r['evidence'] for r in refs):
                ev_f1, ev_prec, ev_rec = max((compute_paragraph_f1(evidence, r['evidence']) for r in refs),
                                             key=lambda x: x[0])

            live_record = {
                'request_id': req_id,
                'question_id': qid,
                'paper_id': pid,
                'policy': policy,
                'model': model,
                'actual_model': gen_res['actual_model'],
                'status': gen_res['status'],
                'answer': gen_res['answer'],
                'raw_answer': gen_res['raw_answer'],
                'answer_f1': ans_f1,
                'reference_type': ref_kind,
                'evidence_f1': ev_f1,
                'evidence_precision': ev_prec,
                'evidence_recall': ev_rec,
                'delivered_units': len(evidence),
                'complete_reference_coverage': cov.get('complete_reference_coverage', 0.0),
                'union_evidence_recall': cov.get('union_evidence_recall', 0.0),
                'context_tokens': packed.token_count,
                'prompt_tokens': gen_res['prompt_tokens'],
                'completion_tokens': gen_res['completion_tokens'],
                'selection_latency_ms': sel_lat_ms,
                'generation_latency_s': gen_lat_s,
            }
            rec_path.write_text(json.dumps(live_record, indent=2), encoding='utf-8')
            elapsed = time.perf_counter() - t_start_all
            print(f"  [{req_counter:3d}/{total_reqs}] {policy:20s} (Q{q_idx+1:2d}) -> Ans F1: {live_record['answer_f1']:.3f} | Ev F1: {live_record['evidence_f1']:.3f} | Lat: {gen_lat_s:.2f}s | Ans: {repr(live_record['answer'][:30])} | Elapsed: {elapsed:.1f}s", flush=True)

            if delay:
                time.sleep(delay)

            row['variants'][policy] = live_record

        rows.append(row)

    # Compute aggregate metrics per policy
    policy_metrics = {p: defaultdict(list) for p in POLICIES}
    for r in rows:
        for p, rec in r['variants'].items():
            for k in ['answer_f1', 'evidence_f1', 'evidence_precision', 'evidence_recall',
                      'complete_reference_coverage', 'union_evidence_recall',
                      'context_tokens', 'prompt_tokens', 'completion_tokens',
                      'selection_latency_ms', 'generation_latency_s']:
                val = rec.get(k)
                if val is not None:
                    policy_metrics[p][k].append(val)

    summary = {
        'questions_evaluated': len(rows),
        'reader_model': model,
        'context_budget': budget,
        'policies': {
            p: {k: {'mean': float(np.mean(vals)), 'median': float(np.median(vals)), 'std': float(np.std(vals))}
                for k, vals in p_dict.items()}
            for p, p_dict in policy_metrics.items()
        },
        'paired_comparisons_vs_no_expansion': {
            p: {m: paired_cluster_bootstrap(rows, 'no_expansion', p, m)
                for m in ['answer_f1', 'evidence_f1', 'context_tokens', 'prompt_tokens', 'generation_latency_s']}
            for p in POLICIES if p != 'no_expansion'
        },
        'paired_comparisons_vs_current_parent': {
            p: {m: paired_cluster_bootstrap(rows, 'current_parent', p, m)
                for m in ['answer_f1', 'evidence_f1', 'context_tokens', 'prompt_tokens', 'generation_latency_s']}
            for p in POLICIES if p != 'current_parent'
        }
    }

    out_file = out_dir / 'reader_evaluation_summary.json'
    out_file.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f"\nReader evaluation summary saved to {out_file}")
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path,
                        default=ROOT / 'runs/exp2_fulldev_retrieval_20261026')
    parser.add_argument('--dataset', type=Path,
                        default=ROOT / 'data/benchmarks/qasper/qasper-dev-v0.3.json')
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'runs/selection_evaluation_experiment_20261027')
    parser.add_argument('--num-questions', type=int, default=20)
    parser.add_argument('--model', default='gemini-3.5-flash-lite')
    parser.add_argument('--delay', type=float, default=4.2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Load or compute full-dev selection replay
    fulldev_summary, _ = run_fulldev_selection(args.run_dir, args.dataset, args.output_dir)

    # Stage 2: Run fixed-reader generation on paired sample
    reader_summary, rows = run_fixed_reader_evaluation(
        args.run_dir, args.dataset, args.output_dir,
        n_questions=args.num_questions, model=args.model,
        delay=args.delay, seed=args.seed
    )

    print("\n" + "=" * 70)
    print("ALL EVALUATIONS COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == '__main__':
    main()
