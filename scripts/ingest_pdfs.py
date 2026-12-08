"""Parse a folder of PDFs into certified typed elements (the ingestion entry point of the RAG).

    python scripts/ingest_pdfs.py --pdf_dir data/corpus_50 --out outputs/parsed
    python scripts/ingest_pdfs.py --pdf_dir papers --out parsed --vision gemini --max_vision_calls 200

Per paper it writes ``<out>/<paper>.elements.json`` ({"elements": [...], "report": {...}}), which
``run_rag.py --documents`` and ``ScientificRAG.index_elements`` read directly, and crops of figures, equations and
tables under ``<out>/images/<paper>/``. ``<out>/ingest_summary.json`` lists every paper's certification result.
A paper is skipped only when its PDF bytes, its settings (OCR mode, vision provider/model/budget, strict, and a hash of
the parser source files) are unchanged AND the stored result is usable: a withheld paper (``--strict`` and not
certified) or one whose vision calls failed is parsed again on the next run. ``--strict`` withholds elements of papers
that fail certification (their report is still written) and exits 1. A parse error removes the stale
``.elements.json``. ``ingest_summary.json`` is merged with earlier runs, not overwritten. Crop paths inside the
elements are stored relative to ``--out`` (resolve them with ``bl_pipeline.rag.parsers.vision.resolve_image_path``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def code_version(root: Path = ROOT) -> str:
    """Short hash of the parser source files, so editing the parser invalidates stored parses."""
    files = sorted((root / 'bl_pipeline' / 'rag' / 'parsers').glob('*.py'))
    files += [root / 'bl_pipeline' / 'rag' / 'schema.py', root / 'math_reconstruct.py']
    digest = hashlib.sha256()
    for path in files:
        if path.exists():
            digest.update(path.name.encode('utf-8') + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()[:12]


def write_json_atomic(path: Path, payload: Any, **dump_kwargs: Any) -> None:
    """Write to a temp file in the same folder, then replace, so a crash never leaves a half-written file."""
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, default=str, **dump_kwargs), encoding='utf-8')
    os.replace(tmp, path)


def relativize_image_paths(node: Any, base: Path) -> Any:
    """Rewrite every ``image_crop_path`` under ``base`` to a posix path relative to it (relocatable output)."""
    if isinstance(node, dict):
        for key, value in list(node.items()):
            if key == 'image_crop_path' and isinstance(value, str) and value:
                try:
                    node[key] = Path(value).resolve().relative_to(base.resolve()).as_posix()
                except ValueError:
                    pass
            else:
                relativize_image_paths(value, base)
    elif isinstance(node, list):
        for item in node:
            relativize_image_paths(item, base)
    return node


def usable_existing(existing: dict, digest: str, settings: dict) -> bool:
    """A stored parse may be reused only for the same PDF and settings, and only if it is a complete result."""
    if existing.get('source_sha256') != digest or existing.get('settings') != settings:
        return False
    if existing.get('status') == 'withheld' or not existing.get('elements'):
        return False                                    # withheld or empty: parse again (and --strict fails again)
    errors = (existing.get('report') or {}).get('vision_errors') or []
    if any(error != 'budget_exhausted' for error in errors):
        return False                                    # vision failed (bad key, provider typo): retry; the cache keeps what worked
    # 'budget_exhausted' is the --max_vision_calls cap doing its job: reparsing would spend the cap again.
    return True


def slim_report(report: dict) -> dict:
    """The per-element audit rows are large; keep the document-level result and the flagged items."""
    return {k: v for k, v in report.items() if k != 'element_results'}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pdf_dir', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--papers', nargs='*', help='file stems to parse (default: every PDF in --pdf_dir)')
    ap.add_argument('--ocr', choices=['auto', 'never', 'always'], default='auto')
    ap.add_argument('--vision', default='disabled', help="'disabled', 'gemini', 'openai', 'groq' or 'openrouter'")
    ap.add_argument('--vision_model')
    ap.add_argument('--max_vision_calls', type=int, help='per paper')
    ap.add_argument('--vision_rpm', type=int, default=10)
    ap.add_argument('--no_vision_equations', action='store_true')
    ap.add_argument('--no_repair', action='store_true')
    ap.add_argument('--strict', action='store_true')
    ap.add_argument('--force', action='store_true', help='re-parse even if the output is up to date')
    args = ap.parse_args(argv)

    from bl_pipeline.rag.parsers.router import RouterConfig, ScientificDocumentRouter
    from bl_pipeline.rag.parsers.vision import VisionBackend

    pdfs = sorted(args.pdf_dir.glob('*.pdf'))
    if args.papers:
        wanted = set(args.papers)
        pdfs = [p for p in pdfs if p.stem in wanted]
        missing = wanted - {p.stem for p in pdfs}
        if missing:
            ap.error(f'not found in {args.pdf_dir}: {sorted(missing)}')
    if not pdfs:
        ap.error('no PDFs found')
    args.out.mkdir(parents=True, exist_ok=True)

    vision = VisionBackend(args.vision, args.vision_model, cache_dir=args.out / 'vision_cache', rpm=args.vision_rpm)
    settings = {'ocr': args.ocr, 'vision': args.vision, 'vision_model': vision.model_name,
                'vision_equations': not args.no_vision_equations, 'repair': not args.no_repair,
                'max_vision_calls': args.max_vision_calls, 'strict': bool(args.strict),
                'code_version': code_version()}
    router = ScientificDocumentRouter(vision_backend=vision, config=RouterConfig(
        ocr_mode=args.ocr, max_vision_calls=args.max_vision_calls,
        vision_equations=not args.no_vision_equations, auto_repair=not args.no_repair))
    summary_path = args.out / 'ingest_summary.json'
    try:
        previous = {row['paper_id']: row for row in json.loads(summary_path.read_text(encoding='utf-8'))}
    except (OSError, ValueError, KeyError, TypeError):
        previous = {}
    rows: dict[str, dict] = dict(previous)
    failed = 0
    for pdf in pdfs:
        paper_id = pdf.stem
        target = args.out / f'{paper_id}.elements.json'
        digest = file_sha256(pdf)
        if target.exists() and not args.force:
            try:
                existing = json.loads(target.read_text(encoding='utf-8'))
                if usable_existing(existing, digest, settings):
                    print(f'{paper_id}: up to date', flush=True)
                    row = dict(rows.get(paper_id) or {'paper_id': paper_id, 'certified': existing['report'].get('certified')})
                    row['last_run'] = 'skipped'
                    rows[paper_id] = row
                    continue
            except (json.JSONDecodeError, KeyError, TypeError):
                pass
        router.config.images_dir = args.out / 'images' / paper_id   # converters are reused across papers
        started = time.time()
        try:
            elements, report = router.parse_pdf(pdf, paper_id=paper_id)
        except Exception as exc:  # one bad PDF must not stop the corpus
            print(f'{paper_id}: FAILED {type(exc).__name__}: {exc}', flush=True)
            target.unlink(missing_ok=True)                     # never leave a stale parse behind a failed one
            rows[paper_id] = {'paper_id': paper_id, 'status': 'error', 'error': f'{type(exc).__name__}: {exc}'[:300]}
            failed += 1
            continue
        counts: dict[str, int] = {}
        for el in elements:
            if not el.suppressed:
                counts[el.element_type] = counts.get(el.element_type, 0) + 1
        certified = bool(report['certified'])
        withheld = args.strict and not certified
        payload = {'paper_id': paper_id, 'source': pdf.name, 'source_sha256': digest, 'settings': settings,
                   'status': 'withheld' if withheld else 'ok', 'paths_relative_to': 'out_dir',
                   'report': slim_report(report), 'counts': counts,
                   'elements': [] if withheld else [relativize_image_paths(e.to_dict(), args.out) for e in elements]}
        write_json_atomic(target, payload)
        row = {'paper_id': paper_id, 'status': 'withheld' if withheld else 'ok', 'certified': certified,
               'pass_rate_pct': report['quality_pass_rate_pct'], 'reading_order': report['reading_order_score'],
               'reading_order_violation_rate': report.get('reading_order_violation_rate'),
               'text_coverage': report.get('text_coverage'),
               'failures': report['certification_failures'], 'counts': counts, 'ocr_pages': report['ocr_pages'],
               'repairs': report['repairs'], 'vision_calls': report['vision_calls'],
               'vision_cache_hits': report.get('vision_cache_hits'), 'vision_errors': report.get('vision_errors'),
               'last_run': 'parsed', 'seconds': round(time.time() - started, 1)}
        rows[paper_id] = row
        failed += int(withheld)
        print(f'{paper_id}: {"certified" if certified else "NOT certified"} pass={row["pass_rate_pct"]}% '
              f'order={row["reading_order"]} {counts} ({row["seconds"]}s)', flush=True)
    write_json_atomic(summary_path, [rows[k] for k in sorted(rows)], indent=1)
    print(f'Wrote {summary_path}')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
