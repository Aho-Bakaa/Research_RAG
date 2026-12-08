"""Replay frozen retrieval to locate selection, packing, and citation losses.

No model inference and no annotations in selection. Restores the frozen chunker,
adapter, schema and packer from a hash-verified archive, then requires every saved
ranking and baseline context to reproduce before scoring controlled packings.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import types
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bl_pipeline.rag.config import load_token_counter
from bl_pipeline.rag.stage_wise_benchmark import context_metrics, references, complete_reference
from bl_pipeline.rag.token_budgeter import RetrievedFocalItem, SemanticTokenBudgeter
from scripts.compare_rag_runs import load_run, digest
from scripts.analyze_qasper_bottlenecks import paired_ci


def frozen_modules(archive_path, expected_hash):
    with zipfile.ZipFile(archive_path) as archive:
        sources = {name: archive.read(name) for name in archive.namelist()}
    if digest({n: hashlib.sha256(raw).hexdigest() for n, raw in sources.items()}) != expected_hash:
        raise ValueError('Frozen source archive does not match retrieval manifest')
    package = '_diagnostic_frozen_rag'
    root = types.ModuleType(package); root.__path__ = []
    sys.modules[package] = root
    modules = {}
    for name in ('schema', 'structured_chunker', 'qasper_adapter', 'token_budgeter'):
        full_name = f'{package}.{name}'
        module = types.ModuleType(full_name)
        module.__package__ = package
        sys.modules[full_name] = module
        # Only redirect package imports; implementation and archived bytes remain intact.
        code = sources[name + '.py'].decode('utf-8-sig').replace('from bl_pipeline.rag.', f'from {package}.')
        exec(compile(code, f'{archive_path}!/{name}.py', 'exec'), module.__dict__)
        modules[name] = module
    return modules


def run(args):
    manifest, records = load_run(args.run)
    if manifest.get('gold_assisted') or manifest.get('oracle_gold_evidence') or manifest['pipeline'].get('dependency_mode') == 'oracle':
        raise ValueError('Cannot diagnose deployable retrieval using a gold-assisted run')
    if set(records) != set(manifest['question_ids']):
        raise ValueError('Full manifest question set required')
    raw = args.dataset.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest['dataset_sha256']:
        raise ValueError('Dataset hash mismatch')
    data = json.loads(raw)
    frozen = frozen_modules(args.source_archive, manifest['source_sha256'])
    counter = lru_cache(maxsize=8192)(load_token_counter(manifest['tokenizer']))
    budget = manifest['pipeline']['context_budget']
    args.output.mkdir(parents=True, exist_ok=True)
    rows, cache, counts, losses, bottlenecks = [], {}, Counter(), Counter(), Counter()
    for qid in manifest['question_ids']:
        record = records[qid]; pid = record['paper_id']; retrieval = record['retrieval']
        qa = next(q for q in data[pid]['qas'] if q['question_id'] == qid)
        if record['references'] != references(qa) or record['question'] != qa['question']:
            raise ValueError('Saved question/reference mismatch')
        if pid not in cache:
            elements = frozen['qasper_adapter'].qasper_elements(pid, data[pid])
            chunks = frozen['structured_chunker'].StructurePreservingChunker().chunk_elements(elements, paper_id=pid)
            mapping = {c.chunk_id: str(uuid.uuid5(uuid.NAMESPACE_URL,
                f'{c.paper_id}:{c.section_path}:{i}:{c.content}')) for i, c in enumerate(chunks)}
            for c in chunks:
                c.chunk_id, c.parent_id = mapping[c.chunk_id], mapping.get(c.parent_id, c.parent_id)
            children = {c.chunk_id: c for c in chunks if c.element_type != 'parent'}
            parents = {c.chunk_id: c for c in chunks if c.element_type == 'parent'}
            cache[pid] = elements, children, parents
        elements, children, parents = cache[pid]
        for ranking in retrieval['rankings'].values():
            for entry in ranking:
                c = children[entry['chunk_id']]
                if entry['evidence'] != c.metadata.get('source_evidence', [c.content]):
                    raise ValueError('Frozen ranking failed reconstruction')
        ordered = retrieval['rankings']['reranked']
        scores = dict(zip([c['chunk_id'] for c in ordered], retrieval['rerank_scores']))

        def items(ids, parent=False, cls=RetrievedFocalItem):
            return [cls(item_id=cid, paper_id=pid, element_type=children[cid].element_type,
                content=children[cid].content, score=scores[cid], section_path=children[cid].section_path,
                page=children[cid].page,
                parent_section_text=parents[children[cid].parent_id].content if parent else '') for cid in ids]

        legacy_items = items(retrieval['selected_ids'], manifest['pipeline']['expand_parents'],
                             frozen['token_budgeter'].RetrievedFocalItem)
        legacy = frozen['token_budgeter'].SemanticTokenBudgeter(budget, counter).pack(legacy_items, record['question'])
        if legacy.text != retrieval['context'] or legacy.token_count != retrieval['context_tokens']:
            raise ValueError(f'Baseline context does not reproduce for {qid}')
        ref_sets = [set(r['evidence']) for r in record['references'] if r['evidence']]
        complete = lambda evidence: complete_reference(evidence, ref_sets)
        keys = lambda entries: [e for c in entries for e in c['evidence']]
        top = ordered[:manifest['pipeline']['evidence_k']]
        flags = {
            'source': complete(e for el in elements for e in el.metadata['source_evidence']),
            'index': complete(e for c in children.values() for e in c.metadata.get('source_evidence', [c.content])),
            'reranked_pool': complete(keys(ordered)),
            'top_k': complete(keys(top)),
            'context': bool(context_metrics(legacy.text, record['references'])['complete_reference_coverage']),
            'citations': complete(record['predicted_evidence']),
        }
        variants = {}
        for k in (1, 2, 5, 10, 20, 30):
            ids = [] if retrieval['gate']['abstain'] else [c['chunk_id'] for c in ordered[:k]]
            packed = SemanticTokenBudgeter(budget, counter).pack(items(ids), expand=False)
            variants[f'focal_{k}'] = {**context_metrics(packed.text, record['references']),
                                     'tokens': packed.token_count, 'omitted_units': len(packed.omitted_ids)}
        variants['parent_baseline'] = {**context_metrics(legacy.text, record['references']),
                                       'tokens': legacy.token_count, 'omitted_units': len(legacy.omitted_ids)}
        if ref_sets:
            counts['eligible'] += 1
            counts.update({stage: int(value) for stage, value in flags.items()})
            for left, right in [('reranked_pool', 'top_k'), ('top_k', 'context'), ('context', 'citations')]:
                losses[f'{left}->{right}/lost'] += int(flags[left] and not flags[right])
                losses[f'{left}->{right}/recovered'] += int(not flags[left] and flags[right])
            if flags['context']:
                label = 'complete_context'
            else:
                label = next((stage for stage in ('source', 'index', 'reranked_pool', 'top_k') if not flags[stage]), 'packing')
            bottlenecks[label] += 1
        else:
            label = 'no_nonempty_reference'
        rows.append({'question_id': qid, 'paper_id': pid, 'flags': flags, 'failure': label,
                     'record_sha256': record['record_sha256'], 'variants': variants})
        if len(rows) % 100 == 0:
            print(f'Validated and replayed {len(rows)}/{len(records)} questions', flush=True)
    metrics = {}
    for variant in rows[0]['variants']:
        metrics[variant] = {}
        for key in rows[0]['variants'][variant]:
            values = [r['variants'][variant][key] for r in rows if r['variants'][variant][key] is not None]
            metrics[variant][key] = {'n': len(values), 'mean': sum(values)/len(values) if values else None}
    report = {'condition': 'frozen_retrieval_post_selection_replay_not_new_model_benchmark',
        'source_run_id': digest(manifest), 'dataset_sha256': manifest['dataset_sha256'],
        'frozen_source_sha256': manifest['source_sha256'],
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'questions': len(rows), 'papers': len(cache), 'context_budget': budget,
        'tokenizer': manifest['tokenizer'], 'tokenizer_is_proxy': True,
        'baseline_contexts_reproduced': len(rows), 'complete_reference_counts': dict(counts),
        'transitions': dict(losses), 'first_bottleneck_for_incomplete_context': dict(bottlenecks),
        'variants': metrics,
        'pool_vs_parent': paired_ci(rows, 'parent_baseline', 'focal_30'),
        'note': 'Fixed reranked candidates and maximum token budget; actual token usage differs. Coverage is annotation matching, not answer correctness.'}
    (args.output / 'diagnosis.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (args.output / 'questions.jsonl').open('w', encoding='utf-8') as out:
        for row in rows:
            out.write(json.dumps(row) + '\n')
    print(json.dumps({key: report[key] for key in ('questions', 'complete_reference_counts', 'transitions',
                     'first_bottleneck_for_incomplete_context')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=ROOT/'data/benchmarks/qasper/qasper-dev-v0.3.json')
    parser.add_argument('--source-archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
