"""Page-level matching of figure/table boxes to their printed captions.

The layout model links captions item by item, which fails on real pages: the caption sits inside the box (scans,
side captions), the link goes to the float above, the caption is never labelled, or a legend separates the two. Here
all floats and all caption-looking text of one page are matched together, one caption to one float, so one wrong link
cannot cascade. Boxes are [x0, y0, x1, y1] with a top-left origin.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from bl_pipeline.rag.parsers.scientific_normalizer import normalize_caption

MAX_GAP_PT = 150.0      # farthest a caption may sit from its float
_WRONG_SIDE = 25.0      # penalty: figure captions usually sit below the figure, table captions above the table
_REWARD = 400.0         # per match, so that more matched floats beat shorter distances
_LABEL_CHARS = 80       # a text block this short may be a legend or axis label
_BODY_CHARS = 150       # a text block this long is body text: no caption link crosses it

_NUMBER = r'(?:[A-Z]\.?\s?)?\d+(?:\.\d+)*[a-z]?'
_LABEL = {'figure': re.compile(rf'^\s*fig(?:ure)?\.?\s*(?P<num>{_NUMBER})(?!\w)(?P<rest>.*)$', re.I | re.S),
          'table': re.compile(rf'^\s*table\.?\s*(?P<num>{_NUMBER}|[IVX]+)(?!\w)(?P<rest>.*)$', re.I | re.S)}
_PROSE_VERB = re.compile(r'^\s*(?:shows?|presents?|illustrates?|compares?|depicts?|displays?|gives?|reports?|lists?|'
                         r'summari[sz]es?|is|are|was|were|and|also)\b', re.I)


@dataclass
class Caption:
    number: str
    text: str
    box: list[float]
    from_layer: bool = False


def caption_number(text: str, kind: str, strict: bool = True) -> str | None:
    """The figure/table number when ``text`` is a caption of that kind. ``strict`` (for raw text blocks) also demands
    punctuation or a capitalised title after the number, so a sentence like "Figure 8 shows ..." is not one."""
    match = _LABEL[kind].match(text or '')
    if not match:
        return None
    rest = match.group('rest')
    if strict:
        stripped = rest.lstrip()
        punctuated = stripped[:1] in ('.', ':', '|', '–', '—', '-')
        titled = bool(rest[:1].isspace() and stripped[:1] and (stripped[0].isupper() or stripped[0] == '('))
        if not (punctuated or titled) or _PROSE_VERB.match(stripped):
            return None
    return re.sub(r'\s+', '', match.group('num')).lower()


def _near(a: Sequence[float], b: Sequence[float], slack: float = 20.0) -> bool:
    return a[0] <= b[2] + slack and b[0] <= a[2] + slack and a[1] <= b[3] + slack and b[1] <= a[3] + slack


def page_captions(blocks: Sequence[tuple[list[float], str]], model: Sequence[tuple[list[float], str]],
                  kind: str) -> list[Caption]:
    """Caption candidates of one page: the layout model's captions plus text-layer blocks that read as captions.
    Where both show the same caption the model's text is kept (the router has already re-read it from the glyph layer)
    and the block, when it holds just that caption, supplies the box."""
    found = []
    for box, text in model:
        number = caption_number(text, kind, strict=False)
        if number:
            found.append(Caption(number, text, list(box)))
    for box, raw in blocks:
        text = normalize_caption(raw)
        number = caption_number(text, kind)
        if not number or len(text) > 1200:
            continue
        same = next((c for c in found if c.number == number and _near(c.box, box)), None)
        if same is None:
            found.append(Caption(number, text, list(box), from_layer=True))
        elif len(same.text) * 0.9 <= len(text) <= len(same.text) * 1.15:
            same.box, same.from_layer = list(box), True
    return found


def nested_boxes(boxes: Sequence[Sequence[float]], share: float = 0.85) -> set[int]:
    """Indices of boxes that lie (almost) wholly inside a larger one: a panel reported again as its own figure."""
    def area(b):
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    out = set()
    for i, inner in enumerate(boxes):
        for j, outer in enumerate(boxes):
            if i == j or j in out or not area(inner) or (area(outer), -j) < (area(inner), -i):
                continue
            common = area([max(inner[0], outer[0]), max(inner[1], outer[1]),
                           min(inner[2], outer[2]), min(inner[3], outer[3])])
            if common >= share * area(inner):
                out.add(i)
                break
    return out


def _between(box: Sequence[float], caption: Sequence[float]) -> list[float] | None:
    """The empty strip between a float and a caption below or above it (None when they touch or overlap)."""
    x0, x1 = max(box[0], caption[0]), min(box[2], caption[2])
    if x1 <= x0:
        return None
    if caption[1] > box[3]:
        return [x0, box[3], x1, caption[1]]
    if box[1] > caption[3]:
        return [x0, caption[3], x1, box[1]]
    return None


def _inside(inner: Sequence[float], strip: Sequence[float]) -> bool:
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return strip[0] <= cx <= strip[2] and strip[1] < cy < strip[3]


def match_cost(box: Sequence[float], caption: Sequence[float], kind: str) -> float | None:
    """How well a caption box fits a float box (lower is better), from geometry alone; None when it cannot be its
    caption. A caption in the middle of a box is refused: that box holds two floats and has to be cut."""
    width, height = box[2] - box[0], box[3] - box[1]
    cx, cy = (caption[0] + caption[2]) / 2, (caption[1] + caption[3]) / 2
    if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
        narrow = caption[2] - caption[0] <= 0.45 * width
        if narrow and (caption[0] - box[0] <= 10 or box[2] - caption[2] <= 10):
            return 1.0                                           # side caption inside the box
        at_bottom = box[3] - caption[3] <= max(30.0, 0.15 * height) and caption[1] >= box[1] + 0.5 * height
        at_top = caption[1] - box[1] <= max(20.0, 0.1 * height) and caption[3] <= box[1] + 0.5 * height
        if kind == 'figure':
            return 0.0 if at_bottom else 5.0 if at_top else None
        return 0.0 if at_top else 1.0 if at_bottom else None
    if min(box[2], caption[2]) - max(box[0], caption[0]) > 0:
        below = cy > (box[1] + box[3]) / 2
        gap = max(0.0, caption[1] - box[3] if below else box[1] - caption[3])
        if gap > MAX_GAP_PT:
            return None
        return gap + (0.0 if below == (kind == 'figure') else _WRONG_SIDE)
    overlap = min(box[3], caption[3]) - max(box[1], caption[1])
    side_gap = max(caption[0] - box[2], box[0] - caption[2])
    if overlap > 0.5 * (caption[3] - caption[1]) and 0 <= side_gap <= 40:
        return side_gap + 10.0                                   # caption beside the float
    return None


def _legend_bridge(box: Sequence[float], caption: Sequence[float],
                   blocks: Sequence[tuple[list[float], str]]) -> list[float] | None:
    """A legend or axis labels left outside the figure box can push its caption out of reach. When only short text
    blocks, each close to the next, fill the space down to the caption, return the box extended over them."""
    if caption[1] <= box[3] or min(box[2], caption[2]) - max(box[0], caption[0]) <= 0:
        return None
    strip = [min(box[0], caption[0]) - 20, box[3], max(box[2], caption[2]) + 20, caption[1]]
    labels = []
    for other, text in blocks:
        if not _inside(other, strip) or _inside(other, [box[0], box[1], box[2], box[3]]):
            continue
        if len(text.strip()) >= _LABEL_CHARS:
            return None
        labels.append(other)
    if not labels:
        return None
    cursor = box[3]
    for label in sorted(labels, key=lambda b: b[1]):
        if label[1] - cursor > 45:
            return None
        cursor = max(cursor, label[3])
    if caption[1] - cursor > 45:
        return None
    return [min([box[0]] + [b[0] for b in labels]), box[1], max([box[2]] + [b[2] for b in labels]), caption[1] - 2]


def assign(boxes: Sequence[Sequence[float]], captions: Sequence[Caption], kind: str,
           blocks: Sequence[tuple[list[float], str]] = ()) -> dict[int, tuple[int, list[float]]]:
    """One-to-one matching of floats to captions (a number is used once): {float index: (caption index, float box)}.
    The box is the float's own, or extended over a legend for figures. The matching maximises the number of captioned
    floats first and closeness second."""
    body = [b for b, text in blocks if len(text.strip()) >= _BODY_CHARS and caption_number(text, kind) is None]
    options: list[list[tuple[float, int, list[float]]]] = []
    for i, box in enumerate(boxes):
        fits = []
        for j, caption in enumerate(captions):
            cost, fitted = match_cost(box, caption.box, kind), list(box)
            strip = _between(box, caption.box)
            if cost is not None and strip and (
                    any(_inside(b, strip) for k, b in enumerate(boxes) if k != i)
                    or any(_inside(b, strip) for b in body)):
                cost = None                                      # something else lies between the two
            if kind == 'figure' and (cost is None or cost > 40):
                bridged = _legend_bridge(box, caption.box, blocks)
                if bridged and not any(_inside(b, bridged) for k, b in enumerate(boxes) if k != i):
                    cost, fitted = 20.0, bridged
            if cost is not None:
                fits.append((cost, j, fitted))
        options.append(sorted(fits, key=lambda f: f[0])[:6])

    bit = {number: 1 << k for k, number in enumerate(dict.fromkeys(c.number for c in captions))}
    best: dict[int, tuple[float, dict[int, tuple[int, list[float]]]]] = {0: (0.0, {})}
    for i, fits in enumerate(options):
        following = dict(best)                                   # leaving float i without a caption
        for used, (score, chosen) in best.items():
            for cost, j, fitted in fits:
                mask = bit[captions[j].number]
                if used & mask:
                    continue
                total = score + _REWARD - cost
                if total > following.get(used | mask, (float('-inf'), {}))[0]:
                    following[used | mask] = (total, {**chosen, i: (j, fitted)})
        # pages hold few floats; the cap only bounds a pathological page
        best = dict(sorted(following.items(), key=lambda kv: -kv[1][0])[:2000])
    return max(best.values(), key=lambda v: v[0])[1]


def ruled_region(caption: Sequence[float], rules: Sequence[Sequence[float]], stop_y: float) -> list[float] | None:
    """The block of text framed by horizontal rules directly under a table caption: from the first rule below the
    caption to the last rule of the same extent above ``stop_y`` (the next caption or heading)."""
    under = sorted((r for r in rules if r[1] >= caption[3] - 2 and r[1] <= stop_y
                    and min(r[2], caption[2]) - max(r[0], caption[0]) > 0), key=lambda r: r[1])
    if not under or under[0][1] - caption[3] > 20:
        return None
    first = under[0]
    frame = [r for r in under if abs(r[0] - first[0]) <= 10 and abs(r[2] - first[2]) <= 10]
    if len(frame) < 2 or frame[-1][1] - first[1] < 12:
        return None
    return [first[0], first[1], first[2], frame[-1][1]]
