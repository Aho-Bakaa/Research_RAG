"""Domain packs: everything domain-specific, as data rather than code.

A domain pack is a YAML file that tells the otherwise domain-agnostic RAG
system and benchmark tooling about one research field:

* ``symbols``         optional path to a canonical-symbol dictionary used by
                      :class:`SymbolNormalizer` (aliases such as FSTI -> Tu).
* ``scope_terms``     vocabulary that marks text as belonging to the domain.
* ``gap_rules``       opt-in evidence-completeness checks for the retrieval
                      quality gate. A rule fires when the query matches all of
                      its ``query_patterns`` and the delivered context matches
                      none of its ``evidence_pattern``.
* ``question_types``  the benchmark question taxonomy with target shares.

Packs are resolved by built-in name (``packs/<name>.yaml``) or by file path,
so a researcher adds a new field by writing one YAML file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import yaml

PACK_DIR = Path(__file__).resolve().parent / 'packs'
ANSWER_KINDS = ('extractive', 'numeric', 'equation', 'boolean', 'free_form', 'unanswerable')
MODALITIES = ('text', 'equation', 'table', 'figure', 'mixed')


@dataclass(frozen=True)
class GapRule:
    rule_id: str
    query_patterns: tuple[re.Pattern, ...]
    evidence_pattern: re.Pattern
    gap: str
    rewrite: str = ''

    def needed(self, query: str) -> bool:
        return all(p.search(query or '') for p in self.query_patterns)

    def satisfied(self, text: str) -> bool:
        return bool(self.evidence_pattern.search(text or ''))


@dataclass(frozen=True)
class QuestionType:
    type_id: str
    description: str
    answer_kind: str
    modality: str
    target_share: float
    min_evidence_spans: int = 1
    min_papers: int = 1
    generation_hint: str = ''


@dataclass(frozen=True)
class DomainPack:
    name: str
    description: str = ''
    source: str = ''
    symbols_path: Path | None = None
    scope_terms: tuple[str, ...] = ()
    gap_rules: tuple[GapRule, ...] = ()
    question_types: tuple[QuestionType, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def symbol_normalizer(self):
        if self.symbols_path is None:
            return None
        return _normalizer(str(self.symbols_path))

    def question_type(self, type_id: str) -> QuestionType:
        for qt in self.question_types:
            if qt.type_id == type_id:
                return qt
        raise KeyError(f'Unknown question type {type_id!r} in domain pack {self.name!r}')

    def scope_hits(self, text: str) -> int:
        low = (text or '').lower()
        return sum(1 for term in self.scope_terms if term in low)


@lru_cache(maxsize=8)
def _normalizer(path: str):
    from bl_pipeline.rag.symbol_normalization.normalizer import SymbolNormalizer
    return SymbolNormalizer(path)


def _compile(pattern: str, where: str) -> re.Pattern:
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        raise ValueError(f'Invalid regular expression in {where}: {exc}') from exc


def _resolve_path(spec: str) -> Path:
    candidate = Path(spec)
    if candidate.suffix in ('.yaml', '.yml'):
        if not candidate.exists():
            raise FileNotFoundError(f'Domain pack file not found: {spec}')
        return candidate.resolve()
    builtin = PACK_DIR / f'{spec}.yaml'
    if not builtin.exists():
        available = sorted(p.stem for p in PACK_DIR.glob('*.yaml'))
        raise ValueError(f'Unknown domain pack {spec!r}; built-in packs: {available}')
    return builtin


def parse_pack(data: dict[str, Any], base_dir: Path, source: str = '') -> DomainPack:
    if not isinstance(data, dict) or not data.get('name'):
        raise ValueError('A domain pack needs a top-level mapping with a name')
    name = str(data['name'])
    symbols = data.get('symbols')
    symbols_path = None
    if symbols:
        symbols_path = (base_dir / symbols).resolve()
        if not symbols_path.exists():
            raise FileNotFoundError(f'Symbol dictionary for pack {name!r} not found: {symbols_path}')

    rules = []
    for i, raw in enumerate(data.get('gap_rules') or []):
        where = f'{name}.gap_rules[{i}]'
        patterns = raw.get('query_patterns') or []
        if not patterns or not raw.get('evidence_pattern') or not raw.get('gap'):
            raise ValueError(f'{where} needs query_patterns, evidence_pattern and gap')
        rules.append(GapRule(
            rule_id=str(raw.get('id', f'rule_{i}')),
            query_patterns=tuple(_compile(p, where) for p in patterns),
            evidence_pattern=_compile(raw['evidence_pattern'], where),
            gap=str(raw['gap']),
            rewrite=str(raw.get('rewrite', '')),
        ))

    types = []
    for i, raw in enumerate(data.get('question_types') or []):
        where = f'{name}.question_types[{i}]'
        kind, modality = raw.get('answer_kind'), raw.get('modality', 'text')
        if kind not in ANSWER_KINDS:
            raise ValueError(f'{where}: answer_kind must be one of {ANSWER_KINDS}')
        if modality not in MODALITIES:
            raise ValueError(f'{where}: modality must be one of {MODALITIES}')
        share = float(raw.get('target_share', 0))
        if share < 0:
            raise ValueError(f'{where}: target_share must be non-negative')
        types.append(QuestionType(
            type_id=str(raw['id']), description=str(raw.get('description', '')),
            answer_kind=kind, modality=modality, target_share=share,
            min_evidence_spans=int(raw.get('min_evidence_spans', 1)),
            min_papers=int(raw.get('min_papers', 1)),
            generation_hint=str(raw.get('generation_hint', '')),
        ))
    ids = [t.type_id for t in types]
    if len(ids) != len(set(ids)):
        raise ValueError(f'Duplicate question type ids in pack {name!r}')
    total = sum(t.target_share for t in types)
    if types and abs(total - 1.0) > 1e-6:
        raise ValueError(f'Question type target shares in pack {name!r} sum to {total}, not 1')

    known = {'name', 'description', 'symbols', 'scope_terms', 'gap_rules', 'question_types'}
    return DomainPack(
        name=name,
        description=str(data.get('description', '')),
        source=source,
        symbols_path=symbols_path,
        scope_terms=tuple(str(t).lower() for t in data.get('scope_terms') or []),
        gap_rules=tuple(rules),
        question_types=tuple(types),
        extra={k: v for k, v in data.items() if k not in known},
    )


@lru_cache(maxsize=16)
def _load_cached(path: str) -> DomainPack:
    p = Path(path)
    return parse_pack(yaml.safe_load(p.read_text(encoding='utf-8')) or {}, p.parent, str(p))


def load_domain_pack(spec: str | DomainPack) -> DomainPack:
    """Load a pack by built-in name (e.g. ``generic``) or by YAML file path."""
    if isinstance(spec, DomainPack):
        return spec
    return _load_cached(str(_resolve_path(str(spec))))


def available_packs() -> list[str]:
    return sorted(p.stem for p in PACK_DIR.glob('*.yaml'))
