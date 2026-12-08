"""formula_reconciler.py — Multi-candidate equation reconciliation engine.

Reconciles candidate representations from native PDF glyphs, neural visual crops,
and optional VLM fallbacks. Evaluates:
- Syntax validity (balanced delimiters, operator completeness)
- Symbol preservation (Greek symbols, subscripts, variables)
- Equation tag preservation (separating Eq. (1) from formula body)
- Cross-modal agreement across visual and digital representations
Yields certified LaTeX with multidimensional confidence vectors.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

from bl_pipeline.rag.parsers.quality_gates import LaTeXSyntaxGate
from bl_pipeline.rag.parsers.scientific_normalizer import normalize_scientific_text
from bl_pipeline.rag.schema import ConfidenceVector

# Equation numbering pattern: (1), (3.6), Eq. (5)
_EQ_TAG_RX = re.compile(
    r"(?:\(\s*([0-9]+(?:\.[0-9]+)*[a-z]?)\s*\)|Eq\.\s*\(?\s*([0-9]+(?:\.[0-9]+)*[a-z]?)\s*\)?)\s*$"
)

# Known aerospace boundary layer variables for consistency audit
_CANONICAL_VARIABLES = {
    "re", "re_theta", "re_thetat", "re_v", "re_x", "re_m",
    "tu", "gamma", "theta", "omega", "nu", "rho", "tau", "lambda_x",
    "cf", "cp", "u_inf", "h_12", "delta", "delta_star"
}


# ---------------------------------------------------------------------------------------------------------------
# Symbol-level comparison and rebuild plausibility checks
# ---------------------------------------------------------------------------------------------------------------
_LATEX_SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ",
    "eta": "η", "theta": "θ", "vartheta": "θ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
    "xi": "ξ", "pi": "π", "rho": "ρ", "varrho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ",
    "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ",
    "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "partial": "∂", "nabla": "∇", "infty": "∞",
    "max": "max", "min": "min", "exp": "exp", "log": "log", "ln": "ln", "sin": "sin", "cos": "cos", "tan": "tan",
    "tanh": "tanh", "sinh": "sinh", "cosh": "cosh", "lim": "lim", "sup": "sup", "inf": "inf",
}
_PRIVATE_USE_RX = re.compile("[\ue000-\uf8ff]")
_ATOM_RX = re.compile(r"[^\W_]|[∂∇]")


def symbol_atoms(text: str) -> Counter:
    """Multiset of the alphanumeric/Greek symbols in an equation, ignoring layout and LaTeX structure, so LaTeX
    (``\\frac{\\partial u}{\\partial x}``) and glyph text (``∂u/∂x`` or its scrambled line order) compare."""
    from bl_pipeline.rag.parsers.scientific_normalizer import SYMBOL_PUA_TABLE
    text = (text or "").translate(SYMBOL_PUA_TABLE)
    text = re.sub(r"\\([A-Za-z]+)", lambda m: _LATEX_SYMBOLS.get(m.group(1), " "), text)
    text = text.replace("\\", " ")
    return Counter(_ATOM_RX.findall(text))


def symbol_overlap(a: str, b: str) -> float:
    """Multiset Jaccard of the symbol atoms of two equation texts (0..1; 1.0 when both are empty)."""
    ca, cb = symbol_atoms(a), symbol_atoms(b)
    union = sum((ca | cb).values())
    return sum((ca & cb).values()) / union if union else 1.0


def _balanced_group(text: str, start: int) -> int | None:
    """Index just past the ``{...}`` group that opens at ``text[start]``, or None when it never closes."""
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "\\":
            continue
        if ch == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def _frac_arguments(latex: str) -> tuple[list[str], bool]:
    """Numerator/denominator strings of every ``\\frac`` and whether any of them failed to parse."""
    args: list[str] = []
    broken = False
    for m in re.finditer(r"\\frac(?![A-Za-z])", latex):
        pos = m.end()
        for _ in range(2):
            while pos < len(latex) and latex[pos] == " ":
                pos += 1
            end = _balanced_group(latex, pos)
            if end is None:
                broken = True
                break
            args.append(latex[pos + 1:end - 1])
            pos = end
    return args, broken


def _count_unescaped(text: str, ch: str) -> int:
    return len(re.findall(r"(?<!\\)" + re.escape(ch), text))


_EQ_TAG_LINE_RX = re.compile(r"^[\(\[]\s*(?:[0-9]+(?:\.[0-9]+)*|[A-Z]\.?[0-9]+(?:\.[0-9]+)*)[a-z]?\s*[\)\]]$")


_FUNCTION_NAMES = frozenset("max min log ln exp sin cos tan sinh cosh tanh lim arg sup inf det sec csc cot".split())
_ZERO_WIDTH_COMMANDS = frozenset("frac left right text mathrm mathbf mathit mathcal operatorname quad qquad big Big".split())
_SCRIPT_GROUP_RX = re.compile(r"[_^](\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}|\\[A-Za-z]+|.)")


def _latex_units(latex: str) -> int:
    """Number of printed glyphs a LaTeX string stands for."""
    units = 0
    for command in re.findall(r"\\([A-Za-z]+)", latex):
        if command in _FUNCTION_NAMES:
            units += len(command)
        elif command not in _ZERO_WIDTH_COMMANDS:
            units += 1
    rest = re.sub(r"\\[A-Za-z]+|\\[,;:! ]", " ", latex).replace("\\", "")
    return units + len(re.sub(r"[\s{}_^&]", "", rest))


def glyph_conservation_flags(latex: str, glyphs: Sequence[tuple[str, str, float]], rule_count: int = 0,
                             tags: Sequence[str] = ()) -> list[str]:
    """Reasons a rebuild does not account for what is printed in the equation box.

    ``glyphs`` are the (character, font name, size) triples of the PDF text layer inside the box and ``rule_count``
    the number of horizontal rules drawn there. Catches what a syntax check cannot: dropped relation signs or
    letters, a fraction written on one line, subscripts flattened onto the baseline, unmapped big operators."""
    latex = normalize_scientific_text(latex or "")
    printed = [(c, font, size) for c, font, size in glyphs if c not in (" ", "\xa0")]
    if not printed:
        return []
    reasons: list[str] = []
    tag_chars = sum(len(t) + 2 for t in tags if f"({t})" not in latex.replace(" ", ""))
    if _latex_units(latex) < len(printed) - tag_chars:
        reasons.append("lost_glyphs")
    if rule_count > len(re.findall(r"\\(?:frac|sqrt|overline|bar|underline)(?![A-Za-z])", latex)):
        reasons.append("fraction_bar_unaccounted")
    extensible = [c for c, font, _ in printed if "CMEX" in font.upper()]
    if any(c.isascii() and c.isalpha() for c in extensible):
        reasons.append("big_operator_glyph")
    elif extensible and "\\frac" not in latex and "\\left" not in latex:
        reasons.append("extensible_delimiters")
    text_glyphs = [(c, size) for c, font, size in printed if "CMEX" not in font.upper()]
    body = max((size for c, size in text_glyphs if c.isalnum()), default=0.0)
    small = sum(1 for _, size in text_glyphs if size < 0.85 * body)
    scripted = sum(_latex_units(group) for group in _SCRIPT_GROUP_RX.findall(latex))
    if small > scripted:
        reasons.append("script_flattened")
    return reasons


def rebuild_suspicion(latex: str, layout_texts: Sequence[str] = (), raw_text: str = "") -> list[str]:
    """Reasons a rule-based LaTeX rebuild cannot be trusted ([] = looks clean).

    The reconstructor reads glyph fonts and geometry, so stacked structure (fractions, limits, accents) can come
    out scrambled while still being "syntactically valid". Checks: unmapped private-use glyphs, unbalanced
    structure, operators glued to delimiters, repeated partials, scrambled sums, digit runs that are really a
    stacked fraction, two equations in one box, and disagreement with the layout model's own text."""
    reasons: list[str] = []
    # judged as the reconciler will emit it: Symbol-font code points that the normaliser maps (U+F03D "=", U+F071
    # theta ...) are fine; private-use glyphs that survive normalisation (bracket pieces, unmapped symbols) are not
    latex = normalize_scientific_text(latex or "")
    layout_texts = [normalize_scientific_text(t) for t in layout_texts if t]
    if _PRIVATE_USE_RX.search(latex) or "\ufffd" in latex:
        reasons.append("private_use_glyphs")
    if re.search(r"[ˆ˜ˇ˙¨]|[A-Za-zΑ-ω][%~]", latex):
        reasons.append("unmapped_accent_residue")
    if _count_unescaped(latex, "{") != _count_unescaped(latex, "}"):
        reasons.append("unbalanced_braces")
    if _count_unescaped(latex, "(") != _count_unescaped(latex, ")") or \
            _count_unescaped(latex, "[") != _count_unescaped(latex, "]"):
        reasons.append("unbalanced_parentheses")
    if len(re.findall(r"\\left(?![A-Za-z])", latex)) != len(re.findall(r"\\right(?![A-Za-z])", latex)):
        reasons.append("unbalanced_left_right")
    args, broken = _frac_arguments(latex)
    if broken:
        reasons.append("unbalanced_frac")
    for arg in args:
        body = arg.strip()
        if re.match(r"[+=*/,]", body) or re.search(r"[+=*/,]\s*$", body):
            reasons.append("frac_argument_operator_edge")
            break
    for arg in args:
        if arg.count("(") != arg.count(")") or arg.count("[") != arg.count("]"):
            reasons.append("frac_argument_unbalanced_delimiters")
            break
    if re.search(r"(?:^|[=+,;(\[]|\s-)\s*[_^](?=[{A-Za-z0-9\\])", latex):
        reasons.append("script_without_base")
    if re.search(r"([_^])\{(?:[^{}]|\{[^{}]*\})*\}\s*\1", latex):
        reasons.append("double_script")
    if re.search(r"∂\s*∂|\\partial\s*\\partial(?!\s*[_^])", latex):
        reasons.append("repeated_partial")
    if re.search(r"(?<![\^_]\{)[+=*/]\s*[)\]}]|[(\[{]\s*[=*/]|\(\s*\)|\{\s*\}", latex):
        reasons.append("operator_next_to_delimiter")
    if re.search(r"[∑∏∫]", latex):
        reasons.append("scrambled_limits")
    masked = re.sub(r"\\[A-Za-z]+", " ", latex)
    masked = re.sub(r"[_^]\{[^{}]*\}|[_^][A-Za-z0-9]", " ", masked)
    masked = re.sub(r"\d[eE][+-]?\d", " ", masked)
    if re.search(r"[A-Za-zΑ-ωρ]\d", masked):
        reasons.append("bare_digit_after_letter")
    if re.search(r"\bRe(?=[α-ωΑ-Ω])|Re\\max", latex):
        reasons.append("reynolds_subscript_flattened")
    layout_stack = "\n".join(t for t in [raw_text, *layout_texts] if t)
    if layout_stack:
        for run in re.findall(r"(?<![\d.])\d{3,}(?![\d.])", latex):
            for k in range(1, len(run)):
                if re.search(rf"(?<!\d){run[:k]}\s*[/\n]\s*{run[k:]}(?!\d)", layout_stack):
                    reasons.append("digit_run_is_stacked_fraction")
                    break
            else:
                continue
            break
    tag_lines = {ln.strip() for ln in (raw_text or "").splitlines() if _EQ_TAG_LINE_RX.match(ln.strip())}
    tag_lines |= {m.group(0) for m in re.finditer(r"\(\s*[0-9]+(?:\.[0-9]+)*[a-z]?\s*\)\s*(?=\n|$)", raw_text or "")}
    if len({re.sub(r"\s+", "", t) for t in tag_lines}) >= 2:
        reasons.append("multiple_equation_tags")
    for text in layout_texts:
        if not text or not text.strip():
            continue
        if sum(symbol_atoms(text).values()) >= 4 and sum(symbol_atoms(latex).values()) >= 4 \
                and symbol_overlap(latex, text) < 0.5:
            reasons.append("disagrees_with_layout_text")
            break
    return reasons


@dataclass
class EquationCandidate:
    """A candidate formula representation from a specific extraction specialist."""
    source: str  # 'native_glyph', 'neural_model', 'vlm_fallback'
    raw_text: str
    latex_text: str
    syntax_valid: bool = True
    syntax_score: float = 1.0
    syntax_issues: list[str] = field(default_factory=list)
    has_tag: bool = False
    tag_id: str | None = None


@dataclass
class ReconciledEquation:
    """Certified equation output with consensus LaTeX, extracted tag, and confidence vector."""
    best_latex: str
    equation_ref: str | None
    confidence: ConfidenceVector
    candidates: list[EquationCandidate]
    is_certified: bool
    reconciliation_notes: list[str] = field(default_factory=list)
    best_source: str = ""


class FormulaReconciler:
    """Reconciles multi-candidate equation extractions and certifies fidelity."""

    AGREE_THRESHOLD = 0.8            # native vs neural symbol overlap that counts as "they agree"
    VISION_DISAGREE_BELOW = 0.5      # vision overlap with each agreeing candidate below this = disagreement

    def __init__(self):
        self.syntax_gate = LaTeXSyntaxGate()

    def parse_equation_tag(self, text: str) -> tuple[str, str | None]:
        """Separate equation tag (e.g. '(1)', 'Eq. (3.6)') from the formula body."""
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if not lines:
            return text, None

        # Check last line
        last_line = lines[-1]
        m = _EQ_TAG_RX.search(last_line)
        if m:
            tag_id = m.group(1) or m.group(2)
            formula_lines = lines[:-1]
            # If the last line only contained the tag, remove it
            tag_stripped = _EQ_TAG_RX.sub("", last_line).strip()
            if tag_stripped:
                formula_lines.append(tag_stripped)
            return "\n".join(formula_lines).strip(), tag_id

        # Check inline tag at end of text
        m_inline = _EQ_TAG_RX.search(text)
        if m_inline:
            tag_id = m_inline.group(1) or m_inline.group(2)
            cleaned = _EQ_TAG_RX.sub("", text).strip()
            return cleaned, tag_id

        return text, None

    def evaluate_candidate(self, raw_text: str, source: str) -> EquationCandidate:
        """Evaluate syntax validity, normalize symbols, and isolate tag for a candidate."""
        body, tag = self.parse_equation_tag(raw_text)
        normalized = normalize_scientific_text(body)

        # Audit with LaTeXSyntaxGate
        gate_res = self.syntax_gate.evaluate(normalized)

        return EquationCandidate(
            source=source,
            raw_text=raw_text,
            latex_text=normalized,
            syntax_valid=gate_res.passed,
            syntax_score=gate_res.score,
            syntax_issues=gate_res.issues,
            has_tag=(tag is not None),
            tag_id=tag,
        )

    def reconcile(
        self,
        native_text: str,
        neural_text: str | None = None,
        vlm_text: str | None = None,
        detection_confidence: float = 0.95,
        native_reliable: bool = True,
    ) -> ReconciledEquation:
        """Reconcile candidates from native glyphs, neural models, and VLM fallbacks."""
        candidates: list[EquationCandidate] = []
        notes: list[str] = []

        # 1. Evaluate Native Digital Glyph Candidate
        cand_native = self.evaluate_candidate(native_text, source="native_glyph")
        candidates.append(cand_native)

        # 2. Evaluate Neural / Visual Candidate if provided
        if neural_text and neural_text.strip():
            cand_neural = self.evaluate_candidate(neural_text, source="neural_model")
            candidates.append(cand_neural)

        # 3. Evaluate VLM Candidate if provided
        if vlm_text and vlm_text.strip():
            cand_vlm = self.evaluate_candidate(vlm_text, source="vlm_fallback")
            candidates.append(cand_vlm)

        # 4. Measure Cross-Modal Agreement
        # A vision transcription is compared with EVERY other candidate. When native and neural text agree with
        # each other and the vision LaTeX disagrees with both, it is a hallucination until proven otherwise: it
        # cannot override them while at least one of them passes the syntax gate.
        vlm_rejected = False
        if len(candidates) >= 2:
            s1 = candidates[0].latex_text.lower().replace(" ", "")
            s2 = candidates[1].latex_text.lower().replace(" ", "")
            seq_matcher = difflib.SequenceMatcher(None, s1, s2)
            cross_modal_agreement = round(seq_matcher.ratio(), 3)
            notes.append(f"Cross-modal agreement between {candidates[0].source} and {candidates[1].source}: {cross_modal_agreement:.3f}")
            others = [c for c in candidates if c.source != "vlm_fallback"]
            vision_cands = [c for c in candidates if c.source == "vlm_fallback"]
            if vision_cands and len(others) >= 2:
                others_agree = symbol_overlap(others[0].latex_text, others[1].latex_text)
                vision_vs = [symbol_overlap(vision_cands[0].latex_text, o.latex_text) for o in others]
                notes.append("Vision agreement with " + ", ".join(
                    f"{o.source}={v:.2f}" for o, v in zip(others, vision_vs)) + f"; native/neural agreement={others_agree:.2f}")
                others_usable = any(o.syntax_valid and len(o.latex_text.strip()) > 1 for o in others)
                if others_agree >= self.AGREE_THRESHOLD and max(vision_vs) < self.VISION_DISAGREE_BELOW and others_usable:
                    vlm_rejected = True
                    notes.append("Vision LaTeX disagrees with both agreeing candidates; ignored as a likely hallucination")
        else:
            # Single candidate available (e.g. pure digital mode)
            cross_modal_agreement = (1.0 if native_reliable else 0.70) if cand_native.syntax_valid and len(cand_native.latex_text) > 3 else 0.50

        # 5. Determine Equation Tag
        eq_ref = None
        for c in candidates:
            if c.tag_id:
                eq_ref = f"Eq. ({c.tag_id})"
                break

        # 6. Candidate Selection Logic
        # Prioritize candidate with highest syntax score + non-empty body
        valid_candidates = [c for c in candidates if c.syntax_valid and len(c.latex_text.strip()) > 1
                            and not (vlm_rejected and c.source == "vlm_fallback")]

        if valid_candidates:
            # Sort by syntax_score descending, preferring neural if agreement is high, or native if valid
            # A glyph reconstruction the font tables could fully map outranks other sources; raw glyph text of a
            # hard equation ranks last, so any syntactically valid vision or neural LaTeX replaces it.
            priority = {"native_glyph": 3 if native_reliable else 0, "vlm_fallback": 2, "neural_model": 1}
            best_cand = max(valid_candidates, key=lambda c: (priority.get(c.source, 0), c.syntax_score, len(c.latex_text)))
            best_latex = best_cand.latex_text
            best_source = best_cand.source
            extraction_conf = best_cand.syntax_score
            notes.append(f"Selected candidate from {best_cand.source} (syntax_score={best_cand.syntax_score})")
        else:
            # Fallback to normalized native candidate
            best_latex = cand_native.latex_text
            best_source = cand_native.source
            extraction_conf = max(0.40, cand_native.syntax_score)
            notes.append("No candidate fully passed syntax audit; using best-effort normalized native candidate")

        # 7. Structural Confidence (Delimiter matching, tag consistency)
        structural_conf = 1.0
        if cand_native.has_tag:
            structural_conf = min(1.0, structural_conf + 0.05)
        if any(issue.startswith("Mismatched") for issue in cand_native.syntax_issues):
            structural_conf -= 0.30
        structural_conf = round(max(0.20, min(1.0, structural_conf)), 3)

        # 8. Compute Confidence Vector
        conf_vector = ConfidenceVector(
            detection_confidence=round(detection_confidence, 3),
            extraction_confidence=round(extraction_conf, 3),
            structural_confidence=structural_conf,
            cross_modal_agreement=cross_modal_agreement,
        )
        overall_conf = conf_vector.compute_overall()

        is_certified = (overall_conf >= 0.75 and len(best_latex.strip()) > 1)

        return ReconciledEquation(
            best_latex=best_latex,
            equation_ref=eq_ref,
            confidence=conf_vector,
            candidates=candidates,
            is_certified=is_certified,
            reconciliation_notes=notes,
            best_source=best_source,
        )
