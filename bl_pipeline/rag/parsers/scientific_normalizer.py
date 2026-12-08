"""scientific_normalizer.py — Unicode, accent, and spaced text normalizer for scientific literature."""
from __future__ import annotations

import re
import unicodedata

# 1. Explicit Latin Ligature Replacements
LIGATURE_MAP: dict[str, str] = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬀ": "ff",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
}

# 2. Control Characters: strip non-printables while preserving \t (\x09), \n (\x0a), \r (\x0d)
CONTROL_CHARS_RX = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# 3. Known Aerodynamic Variables and Accented Tokens
AERO_VAR_RULES: list[tuple[re.Pattern, str]] = [
    # Accented Re_thetat: R˜ e t, R~ e t, R ˜ e t, R˜e_θt
    (re.compile(r"\bR\s*[\u02dc\u0303~∼]\s*e\s*[_]?\s*(?:θ|theta)?\s*t\b", re.IGNORECASE), "Re_thetat"),
    # General accented Reynolds number Re_tilde
    (re.compile(r"\bR\s*[\u02dc\u0303~∼]\s*e\b", re.IGNORECASE), "Re_tilde"),
    # Spaced Re_thetat and Re_theta
    (re.compile(r"\bR\s*e\s*_\s*(?:θ|theta)\s*t\b", re.IGNORECASE), "Re_thetat"),
    (re.compile(r"\bR\s*e\s*_\s*(?:θ|theta)\b", re.IGNORECASE), "Re_theta"),
    # Generic spaced Re subscripts: R e _ x -> Re_x, R e _ c -> Re_c
    (re.compile(r"\bR\s*e\s*_\s*([a-z0-9]+)\b", re.IGNORECASE), r"Re_\1"),
    # Spaced Re prefix
    (re.compile(r"\bR\s+e\s*_\s*", re.IGNORECASE), "Re_"),
    # Standalone spaced Re before math operator: R e = 500
    (re.compile(r"\bR\s+e\b(?=\s*[=<>+\-*/(])", re.IGNORECASE), "Re"),
    # Aerodynamic dimensionless groups
    (re.compile(r"\bT\s+u\b"), "Tu"),
    (re.compile(r"\bF\s*S\s*T\s*I\b", re.IGNORECASE), "FSTI"),
    (re.compile(r"\bC\s+f\b"), "Cf"),
    (re.compile(r"\bC\s+p\b"), "Cp"),
    (re.compile(r"\bC\s+l\b"), "Cl"),
    (re.compile(r"\bC\s+d\b"), "Cd"),
    (re.compile(r"\bM\s+a\b"), "Ma"),
    (re.compile(r"\bP\s+r\b"), "Pr"),
    # Turbulence & transition model variables
    (re.compile(r"\bk\s*-\s*ω(?!\w)", re.IGNORECASE), "k-ω"),
    (re.compile(r"\bk\s*-\s*omega\b", re.IGNORECASE), "k-omega"),
    (re.compile(r"\bk\s*-\s*ε(?!\w)", re.IGNORECASE), "k-ε"),
    (re.compile(r"\bk\s*-\s*epsilon\b", re.IGNORECASE), "k-epsilon"),
    (re.compile(r"\bγ\s*-\s*Re\b", re.IGNORECASE), "γ-Re"),
    (re.compile(r"\bgamma\s*-\s*Re\b", re.IGNORECASE), "gamma-Re"),
    (re.compile(r"\bτ\s*_\s*w\b"), "τ_w"),
    (re.compile(r"\btau\s*_\s*w\b", re.IGNORECASE), "tau_w"),
    # Free-stream asymptotic limits (using (?!\w) to support math symbol ∞)
    (re.compile(r"ν\s*_\s*∞(?!\w)"), "ν_∞"),
    (re.compile(r"\bnu\s*_\s*∞(?!\w)", re.IGNORECASE), "nu_∞"),
    (re.compile(r"[uU]\s*_\s*∞(?!\w)"), "U_∞"),
]

# Adobe Symbol-font text is exposed by many PDFs as private-use code points U+F020..U+F0FF (U+F071 is theta).
# Greek letters and common math symbols are mapped to Unicode; other printable ASCII positions fall back to ASCII.
_SYMBOL_GREEK = dict(zip("abcdefghijklmnopqrstuvwxyz", "αβχδεφγηιϕκλμνοπθρστυϖωξψζ"))
_SYMBOL_GREEK.update(zip("ABCDEFGHIKLMNOPQRSTUWXYZ", "ΑΒΧΔΕΦΓΗΙΚΛΜΝΟΠΘΡΣΤΥΩΞΨΖ"))
_SYMBOL_MATH = {0xA2: "′", 0xA3: "≤", 0xA5: "∞", 0xAE: "→", 0xB0: "°", 0xB1: "±", 0xB2: "″", 0xB3: "≥", 0xB4: "×",
                0xB5: "∝", 0xB6: "∂", 0xB7: "·", 0xB8: "÷", 0xB9: "≠", 0xBB: "≈", 0xD1: "∇", 0xD6: "√",
                0xD7: "⋅", 0xDE: "⇒", 0xE5: "∑", 0xF2: "∫"}
SYMBOL_PUA_TABLE = {0xF000 + ord(k): v for k, v in _SYMBOL_GREEK.items()}
SYMBOL_PUA_TABLE.update({0xF000 + code: ch for code, ch in _SYMBOL_MATH.items()})
SYMBOL_PUA_TABLE.update({0xF000 + c: chr(c) for c in range(0x20, 0x7F) if 0xF000 + c not in SYMBOL_PUA_TABLE})

# Pieces of tall brackets, braces and integrals that a PDF draws glyph by glyph: Adobe Symbol positions (U+F0E6..)
# and Adobe's private-use "parenlefttp"-style code points (U+F8E5..U+F8FE). They carry no letters, so for READABLE
# text the opening/closing top piece becomes the bracket and every extension/middle/bottom piece is dropped, which
# keeps brackets balanced: "⎛ x ⎜ ⎝" -> "( x". Equation checks run on the raw glyphs before this is applied.
_PIECE_OPEN = {0xE6: "(", 0xE9: "[", 0xEC: "{", 0xF6: ")", 0xF9: "]", 0xFC: "}", 0xF3: "∫"}
_PIECE_DROP = [0xE7, 0xE8, 0xEA, 0xEB, 0xED, 0xEE, 0xEF, 0xF4, 0xF5, 0xF7, 0xF8, 0xFA, 0xFB, 0xFD, 0xFE]
BRACKET_PIECE_TABLE: dict[int, str | None] = {0xF000 + c: ch for c, ch in _PIECE_OPEN.items()}
BRACKET_PIECE_TABLE.update({0xF000 + c: None for c in _PIECE_DROP})
_ADOBE_PIECES = {0xF8EB: "(", 0xF8EE: "[", 0xF8F1: "{", 0xF8F6: ")", 0xF8F9: "]", 0xF8FC: "}"}
BRACKET_PIECE_TABLE.update({cp: _ADOBE_PIECES.get(cp) for cp in range(0xF8E5, 0xF8FF)})
# Unicode bracket pieces (U+239B..U+23AD) that a correct ToUnicode map produces get the same treatment.
_UNICODE_PIECES = {0x239B: "(", 0x23A1: "[", 0x23A7: "{", 0x239E: ")", 0x23A4: "]", 0x23AB: "}", 0x2320: "∫"}
BRACKET_PIECE_TABLE.update({cp: _UNICODE_PIECES.get(cp) for cp in range(0x239B, 0x23AE)})
BRACKET_PIECE_TABLE.update({0x2321: None})

# 4. Spaced Single Characters in Words (>= 4 single letters separated by 1 space)
# e.g., 'f l u c t u a t i n g' -> 'fluctuating'
SPACED_WORD_RX = re.compile(r"\b([A-Za-z](?: [A-Za-z]){3,})\b")


_PRIVATE_USE_RX = re.compile("[" + chr(0xE000) + "-" + chr(0xF8FF) + "]")  # BMP private-use area


def strip_private_use(text: str) -> str:
    """Drop private-use code points that survived ``normalize_scientific_text`` (unmapped font glyphs leaked into
    prose such as captions). Equation text keeps them on purpose, so the equation checks can see them."""
    return _PRIVATE_USE_RX.sub("", text or "")


def readable_equation_text(text: str) -> str:
    """Searchable fallback text of an equation that has no trusted LaTeX: Symbol glyphs mapped, bracket pieces
    folded, control characters and unmapped private-use glyphs removed, one line. The raw glyph text is kept apart
    (``metadata['raw_text']``) for audit; this is only what gets indexed and shown."""
    text = (text or "").translate(SYMBOL_PUA_TABLE).translate(BRACKET_PIECE_TABLE)
    text = CONTROL_CHARS_RX.sub(" ", text.replace("\n", " "))
    return re.sub(r"\s+", " ", strip_private_use(text)).strip()


# OCR of small-caps caption labels: "FiguRE 2", "F'iGuRE 3", "F1GuRE 6", "FIG~JRE 6", "TaBLE 1", "FIG . 4"
_OCR_CAPTION_LABEL = [
    (re.compile(r"^\s*F\W{0,2}[I1L|!]\W{0,2}G\W{0,2}(?:U|IJ|LJ|J)\W{0,2}R\W{0,2}E\b\s*", re.IGNORECASE), "Figure "),
    (re.compile(r"^\s*T\W{0,2}A\W{0,2}B\W{0,2}L\W{0,2}E\b\s*", re.IGNORECASE), "Table "),
    (re.compile(r"^\s*FIG\s*\.\s*", re.IGNORECASE), "Fig. "),
]


def normalize_caption(text: str) -> str:
    """Caption text for chunks and vision prompts: Symbol glyphs mapped, leaked private-use glyphs removed, one line,
    and an OCR-mangled small-caps label ("F'iGuRE 3") restored so the figure/table number can be read."""
    text = re.sub(r"\s+", " ", strip_private_use(normalize_scientific_text(text or ""))).strip()
    for rx, label in _OCR_CAPTION_LABEL:
        if rx.match(text):
            return rx.sub(label, text, count=1)
    return text


def normalize_scientific_text(text: str) -> str:
    """Normalize extracted PDF scientific text: ligatures, accents, spaced kerning, and control chars."""
    if not text:
        return ""

    # Step 0: Symbol-font private-use code points to real Unicode
    text = text.translate(SYMBOL_PUA_TABLE).translate(BRACKET_PIECE_TABLE)

    # Step 1: Strip non-printable control characters
    text = CONTROL_CHARS_RX.sub("", text)

    # Step 2: Replace explicit ligatures
    for lig, rep in LIGATURE_MAP.items():
        if lig in text:
            text = text.replace(lig, rep)

    # Step 3: Unicode NFKC normalization (decomposes font variants, normalizes subscripts)
    text = unicodedata.normalize("NFKC", text)

    # Step 4: De-space known aerodynamic variables & mathematical accents
    for rx, rep in AERO_VAR_RULES:
        text = rx.sub(rep, text)

    # Step 5: De-space spaced single characters embedded within words (>= 4 letters)
    text = SPACED_WORD_RX.sub(lambda m: m.group(1).replace(" ", ""), text)

    # Step 6: Collapse multiple horizontal spaces while preserving newlines
    text = re.sub(r"[ \t]{2,}", " ", text)

    return text.strip()
