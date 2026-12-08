"""Whole-unit context packing with an enforced serialized token budget."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable


@dataclass
class RetrievedFocalItem:
    item_id: str
    paper_id: str
    element_type: str
    content: str
    score: float = 0.0
    section_path: str = ''
    page: int = 1
    equation_ref: str | None = None
    table_ref: str | None = None
    parent_section_text: str = ''
    cross_reference_texts: list[str] = field(default_factory=list)
    sibling_texts: list[str] = field(default_factory=list)
    dependency_texts: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PackedContext:
    text: str
    token_count: int
    included_ids: list[str]
    omitted_ids: list[str]
    included_expansions: dict[str, list[str]] = field(default_factory=dict)
    omitted_expansions: list[str] = field(default_factory=list)
    bundle_decisions: list[dict[str, Any]] = field(default_factory=list)
    # Label printed in the context -> item_id. With 'short' labels the reader cites S1, S2, ...
    handles: dict[str, str] = field(default_factory=dict)


SOURCE_LABEL_STYLES = ('uuid', 'short')


def source_handles(items: list[RetrievedFocalItem], style: str = 'uuid') -> dict[str, str]:
    """Label -> item_id, in context order. 'uuid' labels are the item ids themselves."""
    if style == 'short':
        return {f'S{i}': item.item_id for i, item in enumerate(items, 1)}
    return {item.item_id: item.item_id for item in items}


class SemanticTokenBudgeter:
    def __init__(self, total_token_budget: int = 2048, token_counter: Callable[[str], int] | None = None,
                 source_labels: str = 'uuid'):
        if total_token_budget <= 0:
            raise ValueError('Budget must be positive')
        if token_counter is None:
            raise ValueError('An explicit reader tokenizer/counter is required')
        if source_labels not in SOURCE_LABEL_STYLES:
            raise ValueError(f'Unsupported source_labels: {source_labels!r}')
        self.total_budget = total_token_budget
        self.count_tokens = token_counter
        self.source_labels = source_labels
        self.last_result: PackedContext | None = None

    @staticmethod
    def _render(items: list[RetrievedFocalItem], extras: dict[str, list[str]], source_labels: str = 'uuid') -> str:
        """'uuid' headers carry the full item id (benchmark default, kept for reproducibility).
        'short' headers are '[S1] paper, p. 7, section' and cost far fewer tokens."""
        blocks = []
        for i, item in enumerate(items, 1):
            if source_labels == 'short':
                header = f'[S{i}] {item.paper_id}, p. {item.page or "?"}' + (
                    f', {item.section_path}' if item.section_path else '')
            else:
                header = f'[Source {item.item_id}; paper={item.paper_id}; page={item.page or "unknown"}; section={item.section_path}]'
            content = (item.content or '').strip()
            blocks.append(header + '\n' + content + ''.join('\n\n' + x for x in extras.get(item.item_id, [])))
        return '\n\n---\n\n'.join(blocks)

    def pack(
        self,
        focal_items: list[RetrievedFocalItem] | None,
        query: str = '',
        expand: bool = True,
    ) -> PackedContext:
        accepted: list[RetrievedFocalItem] = []
        omitted: list[str] = []
        extras: dict[str, list[str]] = {}
        omitted_expansions: list[str] = []
        items = focal_items or []
        seen_full_sources: set[tuple[str, str]] = set()

        # 1. Admit primary focal evidence before spending any budget on expansion.
        for item in items:
            # Reconstruct whole source paragraph if item was sub-segmented for a 512-token encoder
            full_source = (item.metadata or {}).get('full_source_text')
            raw_content = full_source if (isinstance(full_source, str) and full_source.strip()) else (item.content or '')
            content = raw_content.strip()
            if not content or any(x.item_id == item.item_id for x in accepted):
                continue
            if (item.paper_id, content) in seen_full_sources:
                continue

            candidate_item = item
            if content != (item.content or '').strip():
                candidate_item = RetrievedFocalItem(
                    item_id=item.item_id,
                    paper_id=item.paper_id,
                    element_type=item.element_type,
                    content=content,
                    score=item.score,
                    section_path=item.section_path,
                    page=item.page,
                    equation_ref=item.equation_ref,
                    table_ref=item.table_ref,
                    parent_section_text=item.parent_section_text,
                    cross_reference_texts=list(item.cross_reference_texts or []),
                    sibling_texts=list(item.sibling_texts or []),
                    dependency_texts=list(item.dependency_texts or []),
                    metadata=dict(item.metadata or {}),
                )

            if self.count_tokens(self._render(accepted + [candidate_item], extras, self.source_labels)) <= self.total_budget:
                accepted.append(candidate_item)
                seen_full_sources.add((item.paper_id, content))
            else:
                omitted.append(item.item_id)

        # 2. Admit dependency / cross-reference / sibling / parent expansions if enabled.
        if expand:
            used_texts = {(x.paper_id, (x.content or '').strip()) for x in accepted}
            for item in accepted:
                parent_parts = (
                    (item.parent_section_text or '').split('\n\n')
                    if isinstance(item.parent_section_text, str)
                    else list(item.parent_section_text or [])
                )
                expansions = (
                    list(item.dependency_texts or [])
                    + list(item.cross_reference_texts or [])
                    + list(item.sibling_texts or [])
                    + parent_parts
                )
                for text in expansions:
                    if text is None:
                        continue
                    if not isinstance(text, str):
                        raise TypeError('Context expansions must be strings or None')
                    text = text.strip()
                    if not text or (item.paper_id, text) in used_texts or any(
                            x.paper_id == item.paper_id and text in (x.content or '') for x in accepted):
                        continue
                    trial = {k: list(v) for k, v in extras.items()}
                    trial.setdefault(item.item_id, []).append(text)
                    if self.count_tokens(self._render(accepted, trial, self.source_labels)) <= self.total_budget:
                        extras = trial
                        used_texts.add((item.paper_id, text))
                    else:
                        omitted_expansions.append(text[:120])

        text = self._render(accepted, extras, self.source_labels)
        result = PackedContext(
            text=text,
            token_count=self.count_tokens(text),
            included_ids=[x.item_id for x in accepted],
            omitted_ids=omitted,
            included_expansions=extras,
            omitted_expansions=omitted_expansions,
            handles=source_handles(accepted, self.source_labels),
        )
        if result.token_count > self.total_budget:
            raise AssertionError('Context budget exceeded')
        self.last_result = result
        return result

    def format_calibrated_context(self, focal_items: list[RetrievedFocalItem], query: str = '') -> str:
        return self.pack(focal_items, query).text

    def pack_bundles(self, bundles: list[list[RetrievedFocalItem]]) -> PackedContext:
        """Admit every focal passage first, then each dependency closure atomically.

        A closure can therefore never push out a retrieved passage (bundle[0]).
        Shared units cost once. A rejected closure contributes no new units.
        ``admitted`` in a decision refers to the whole bundle, ``focal_included``
        to the passage alone. Each dependency keeps its own paper, section and
        source identifier, and is placed right after the passage that needs it.
        """
        def unit(item):
            text = ((item.metadata or {}).get('full_source_text') or item.content or '').strip()
            return replace(item, content=text), (item.paper_id, text)

        def cost_of(groups):
            return self.count_tokens(self._render([x for g in groups for x in g], {}, self.source_labels))

        bundles = [b for b in bundles if b]
        groups: list[list[RetrievedFocalItem]] = [[] for _ in bundles]
        seen, omitted, decisions = set(), [], []
        for index, bundle in enumerate(bundles):
            focal, key = unit(bundle[0])
            if not key[1] or key in seen:
                continue
            trial = [[*g, focal] if i == index else g for i, g in enumerate(groups)]
            if cost_of(trial) <= self.total_budget:
                groups = trial
                seen.add(key)
            else:
                omitted.append(focal.item_id)

        for index, bundle in enumerate(bundles):
            included = unit(bundle[0])[1] in seen
            additions, added = [], set()
            for item in bundle[1:]:
                member, key = unit(item)
                if key[1] and key not in seen and key not in added:
                    additions.append(member)
                    added.add(key)
            trial = [[*g, *additions] if i == index else g for i, g in enumerate(groups)]
            cost = cost_of(trial)
            fits = included and cost <= self.total_budget
            if fits:
                groups, seen = trial, seen | added
            decisions.append({'focal_id': bundle[0].item_id, 'admitted': fits, 'focal_included': included,
                              'unit_ids': [x.item_id for x in bundle], 'trial_tokens': cost,
                              'reason': 'admitted' if fits else 'bundle_exceeds_remaining_budget'})
        accepted = [x for g in groups for x in g]
        text = self._render(accepted, {}, self.source_labels)
        result = PackedContext(text, self.count_tokens(text), [x.item_id for x in accepted],
                               omitted, bundle_decisions=decisions,
                               handles=source_handles(accepted, self.source_labels))
        assert result.token_count <= self.total_budget
        self.last_result = result
        return result
