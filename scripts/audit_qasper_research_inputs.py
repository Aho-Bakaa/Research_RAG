"""Offline dev-input and historical-run audit; no inference or test-set access."""
import argparse
from collections import Counter, defaultdict
import html
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bl_pipeline.rag.qasper_adapter import qasper_elements
from bl_pipeline.rag.structured_chunker import StructurePreservingChunker
from bl_pipeline.rag.stage_wise_benchmark import references, ranking_metrics, context_metrics, summarize


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalize_evidence(text):
    return re.sub(r'\s+', ' ', html.unescape(unicodedata.normalize('NFKC', text))).strip().casefold()


def audit_dataset(path, tokenizer_path=None):
    raw = path.read_bytes()
    data = json.loads(raw)
    counts = Counter()
    counts['papers'] = len(data)
    answerability = Counter()
    element_types = Counter()
    missing_examples = []
    lengths = []
    tok = None
    if tokenizer_path:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        tok.model_max_length = 10**12
    for pid, paper in data.items():
        elements = qasper_elements(pid, paper)
        element_types.update(e.element_type for e in elements)
        chunks = StructurePreservingChunker().chunk_elements(elements, paper_id=pid)
        children = [c for c in chunks if c.element_type != 'parent']
        counts['children'] += len(children)
        source_sections = defaultdict(set)
        for el in elements:
            for evidence in el.metadata['source_evidence']:
                source_sections[evidence].add(el.section_path)
        represented = {e for c in children for e in c.metadata.get('source_evidence', [])}
        normalized_source = {normalize_evidence(e) for e in source_sections}
        if tok:
            lengths.extend(len(tok.encode(f'Section: {c.section_path}\n{c.content}', add_special_tokens=True))
                           for c in children)
        for qa in paper['qas']:
            counts['questions'] += 1
            refs = references(qa)
            kinds = {r['type'] for r in refs}
            answerability['all_unanswerable' if kinds == {'none'} else
                          'mixed' if 'none' in kinds else 'all_answerable'] += 1
            sets = [set(r['evidence']) for r in refs if r['evidence']]
            if not sets:
                counts['questions_without_nonempty_evidence'] += 1
                continue
            counts['questions_with_nonempty_evidence'] += 1
            gold = set.union(*sets)
            has_float = lambda s: any(e.startswith('FLOAT SELECTED') for e in s)
            counts['any_reference_uses_float'] += any(has_float(s) for s in sets)
            counts['every_nonempty_reference_uses_float'] += all(has_float(s) for s in sets)
            counts['at_least_one_complete_text_only_reference'] += any(not has_float(s) for s in sets)
            counts['every_nonempty_reference_has_multiple_evidence_units'] += all(len(s) > 1 for s in sets)
            counts['some_reference_has_multiple_evidence_units'] += any(len(s) > 1 for s in sets)
            counts['some_complete_reference_present_in_input'] += any(s <= source_sections.keys() for s in sets)
            counts['some_complete_reference_present_after_unicode_html_whitespace_normalization'] += any(
                all(e in source_sections or normalize_evidence(e) in normalized_source for e in s)
                for s in sets)
            counts['some_complete_reference_attributed_to_children'] += any(s <= represented for s in sets)
            counts['gold_evidence_units_per_question_union'] += len(gold)
            counts['gold_evidence_units_union_exactly_present'] += len(gold & source_sections.keys())
            counts['gold_evidence_units_union_present_after_normalization'] += sum(
                e in source_sections or normalize_evidence(e) in normalized_source for e in gold)
            counts['missing_input_evidence_units_per_question_union'] += len(gold - source_sections.keys())
            if gold - source_sections.keys() and len(missing_examples) < 10:
                missing_examples.append({'paper_id': pid, 'question_id': qa['question_id'],
                                         'missing_units': len(gold - source_sections.keys())})
    result = {'dataset_sha256': hashlib.sha256(raw).hexdigest(), 'counts': dict(counts),
              'answerability': dict(answerability), 'adapter_element_types': dict(element_types),
              'missing_input_examples': missing_examples,
              'note': 'Annotation-based availability, not proof of semantic sufficiency. Float captions are not image/table contents.'}
    if lengths:
        ordered = sorted(lengths)
        result['encoder_lengths'] = {'tokenizer_local_path': str(tokenizer_path),
            'includes_section_prefix_and_special_tokens': True, 'children': len(lengths),
            'over_512': sum(n > 512 for n in lengths), 'max': max(lengths),
            'p50': ordered[len(ordered)//2], 'p95': ordered[int(.95*(len(ordered)-1))]}
    return result


def audit_records(directory):
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    run_id = digest(manifest)
    records = []
    checksums = {}
    for file in sorted((directory/'records').glob('*.json')):
        raw = file.read_bytes()
        record = json.loads(raw)
        checksum = record.pop('record_sha256', None)
        if checksum != digest(record) or record['run_id'] != run_id:
            raise ValueError(f'Invalid record: {file.name}')
        records.append(record)
        checksums[file.name] = hashlib.sha256(raw).hexdigest()
    if len({r['question_id'] for r in records}) != len(records):
        raise ValueError('Duplicate question records')
    transitions = Counter()
    for r in records:
        top = ranking_metrics(r['retrieval']['rankings']['reranked'], r['references'], 5)
        if top is None: continue
        final = context_metrics(r['retrieval']['context'], r['references'])
        before = bool(top['complete_reference_coverage'])
        after = bool(final['complete_reference_coverage'])
        transitions[f'top5_{before}_context_{after}'] += 1
    return {'directory': str(directory), 'run_id': run_id, 'manifest': manifest,
            'record_count': len(records), 'paper_count': len({r['paper_id'] for r in records}),
            'record_file_hashes': checksums,
            'is_complete_question_set': {r['question_id'] for r in records} == set(manifest['question_ids']),
            'top5_to_final_complete_reference_transitions': dict(transitions),
            'summary': summarize(records, set(manifest['generation_ids'])),
            'interpretation': 'Historical partial run only. Expansion transitions are observational, not a matched-budget causal ablation.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT/'data/benchmarks/qasper/qasper-dev-v0.3.json')
    parser.add_argument('--records', type=Path)
    parser.add_argument('--tokenizer-local', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {'dataset': audit_dataset(args.dataset, args.tokenizer_local)}
    if args.records: result['historical_run'] = audit_records(args.records)
    result['audit_script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result['dataset'], indent=2))
    if args.records:
        print(json.dumps(result['historical_run']['top5_to_final_complete_reference_transitions'], indent=2))
