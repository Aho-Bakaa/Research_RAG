"""Lossless text windows validated against the exact serialized encoder input."""
from dataclasses import replace
import uuid


def split_to_fit(text, fits):
    """Preserve every character; prefer whitespace boundaries, split long words too.

    Every emitted window is checked directly. Token counts need not be additive
    or strictly monotonic; binary search only proposes a conservative boundary.
    """
    if not fits(''):
        raise ValueError('Encoder prefix/query exceeds its token budget')
    if fits(text):
        return [text]
    parts = []
    remaining = text
    while remaining:
        if fits(remaining):
            parts.append(remaining)
            break
        lo, hi = 0, len(remaining)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits(remaining[:mid]):
                lo = mid
            else:
                hi = mid - 1
        if not lo:
            raise ValueError('Encoder budget cannot fit one character after prefix/query')
        boundary = max(remaining.rfind(' ', 0, lo), remaining.rfind('\n', 0, lo))
        end = boundary + 1 if boundary >= lo // 2 else lo
        part = remaining[:end]
        if not part or not fits(part):
            part, end = remaining[:lo], lo
        if not fits(part):
            raise AssertionError('Encoder window validation failed')
        parts.append(part)
        remaining = remaining[end:]
    assert ''.join(parts) == text
    return parts


def segment_chunks(chunks, counter, limit):
    """Apply the encoder limit to every modality, retaining whole source text."""
    result = []
    for chunk in chunks:
        if chunk.element_type == 'parent':
            result.append(replace(chunk, metadata=dict(chunk.metadata or {})))
            continue
        prefix = f'Section: {chunk.section_path}\n'
        parts = split_to_fit(chunk.content, lambda text: counter(prefix + text) <= limit)
        for i, part in enumerate(parts):
            metadata = dict(chunk.metadata or {})
            if len(parts) > 1:
                metadata.setdefault('full_source_text', chunk.content)
                metadata.setdefault('source_evidence', [chunk.content])
                metadata.update(segment_index=i, segment_count=len(parts))
            cid = chunk.chunk_id if len(parts) == 1 else str(uuid.uuid5(
                uuid.NAMESPACE_URL, f'{chunk.chunk_id}:encoder-window:{i}'))
            result.append(replace(chunk, chunk_id=cid, content=part, metadata=metadata))
    return result
