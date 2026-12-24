"""Text normalisation, formula pseudo-tokens, Bloom verb lexicon and readability features."""
from __future__ import annotations

import re

import numpy as np

_UNICODE_MAP = {"−": "-", "–": "-", "×": " * ", "÷": " / ", "π": " pi ", "Ω": " ohm ", "°": " deg ",
                "’": "'", "“": '"', "”": '"'}

WORD_RE = re.compile(r"[a-z][a-z'\-]*")
NUM_RE = re.compile(r"(?<![a-z])-?\d+(?:[.,/]\d+)*")


def normalize(text: str) -> str:
    """Lowercase and map maths/science unicode symbols to ASCII words."""
    if text is None:
        return ""
    t = str(text)
    for k, v in _UNICODE_MAP.items():
        t = t.replace(k, v)
    t = t.lower()
    return re.sub(r"\s+", " ", t).strip()


# --------------------------------------------------------------------------- formula features
_FORMULA_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("__equation__", re.compile(r"[a-z0-9)\]]\s*=\s*[a-z0-9(\-]")),
    ("__percent__", re.compile(r"\d\s*%|percent")),
    ("__power__", re.compile(r"\^\s*-?\d|squared|cubed")),
    ("__negative__", re.compile(r"(?:^|[\s(])-\d")),
    ("__fraction__", re.compile(r"\b\d+/\d+\b")),
    ("__pi__", re.compile(r"\bpi\b")),
    ("__money__", re.compile(r"\$\s*\d")),
    ("__sci10__", re.compile(r"\*\s*10\s*\^")),
    ("__coord__", re.compile(r"\(\s*-?\d+\s*,\s*-?\d+\s*\)")),
    ("__inequality__", re.compile(r"[<>≤≥]")),
    ("__unit_len__", re.compile(r"\d\s*(?:cm|mm|km|m)\b")),
    ("__unit_mass__", re.compile(r"\d\s*(?:kg|g)\b")),
    ("__unit_force__", re.compile(r"\d\s*n\b")),
    ("__unit_freq__", re.compile(r"\d\s*hz\b")),
    ("__unit_elec__", re.compile(r"\d\s*(?:v|ohm)\b")),
    ("__unit_temp__", re.compile(r"deg\s*c\b")),
    ("__unit_energy__", re.compile(r"\d\s*(?:kj|j|kwh)\b")),
    ("__unit_vol__", re.compile(r"\d\s*(?:ml|l|cm\^3)\b|liters")),
    ("__unit_ppm__", re.compile(r"\d\s*ppm\b")),
    ("__unit_pressure__", re.compile(r"\d\s*hpa\b")),
    ("__allele__", re.compile(r"\b[A-Z][a-z]\s*[×x*]\s*[A-Za-z]{2}\b")),
]


def formula_tokens(text: str) -> list[str]:
    """Return pseudo-tokens describing formula/notation features of a question."""
    raw = str(text or "")
    t = normalize(raw)
    out = []
    for name, pat in _FORMULA_PATTERNS:
        src = raw if name == "__allele__" else t
        if pat.search(src):
            out.append(name)
    return out


def augment(text: str) -> str:
    """Normalised text plus formula pseudo-tokens (used as input to TF-IDF)."""
    toks = formula_tokens(text)
    return normalize(text) + (" " + " ".join(toks) if toks else "")


def keyword_matrix(texts: list[str], keyword_lists: list[list[str]]) -> np.ndarray:
    """Count, per objective, how many of its keywords occur in each text (scaled 0-1)."""
    norm = [normalize(t) for t in texts]
    kws = [[normalize(k) for k in ks] for ks in keyword_lists]
    m = np.zeros((len(texts), len(kws)), dtype=float)
    for i, t in enumerate(norm):
        for j, ks in enumerate(kws):
            hits = sum(1 for k in ks if k and k in t)
            m[i, j] = hits / max(1, len(ks))
    return m


# --------------------------------------------------------------------------- Bloom lexicon
BLOOM_LEXICON: dict[str, list[str]] = {
    "Remember": ["define", "list", "name", "recall", "state", "identify the term", "label", "which term",
                 "fill in", "memorize", "what is meant", "write down"],
    "Understand": ["explain", "describe", "summarize", "paraphrase", "interpret", "give an example",
                   "illustrate", "classify", "why is it true", "in your own words", "discuss"],
    "Apply": ["calculate", "compute", "solve", "find", "use", "evaluate the expression", "predict",
              "simplify", "factor", "write an equation", "determine", "how many", "how much", "estimate",
              "convert", "plot", "draw", "graph", "write"],
    "Analyze": ["compare", "contrast", "differentiate", "analyze", "examine", "organize", "break",
                "pattern", "distinguish", "relationship", "where the reasoning", "categorize"],
    "Evaluate": ["justify", "critique", "judge", "assess", "defend", "argue", "do you agree", "decide whether",
                 "evaluate", "support your", "valid", "appraise"],
    "Create": ["design", "create", "construct", "compose", "develop", "plan", "invent", "produce", "original",
               "your own", "devise", "formulate", "propose"],
}

BLOOM_ORDER = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]


def bloom_lexicon_scores(text: str) -> tuple[np.ndarray, str | None]:
    """Score each Bloom level by lexicon matches; earlier matches weigh more.

    Returns (probability-like vector over BLOOM_ORDER, first matched verb or None).
    """
    t = " " + normalize(text) + " "
    scores = np.zeros(len(BLOOM_ORDER))
    first: tuple[int, str] | None = None
    for li, level in enumerate(BLOOM_ORDER):
        for verb in BLOOM_LEXICON[level]:
            for m in re.finditer(r"(?<![a-z])" + re.escape(verb) + r"(?![a-z])", t):
                pos = m.start() / max(1, len(t))
                w = 1.0 + 2.0 * (1.0 - pos) + 0.5 * (len(verb.split()) - 1)
                scores[li] += w
                if first is None or m.start() < first[0]:
                    first = (m.start(), verb)
    total = scores.sum()
    if total == 0:
        return np.full(len(BLOOM_ORDER), 1.0 / len(BLOOM_ORDER)), None
    smoothed = (scores + 0.1) / (total + 0.1 * len(BLOOM_ORDER))
    return smoothed, (first[1] if first else None)


# --------------------------------------------------------------------------- readability / steps
def count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and n > 1 and not w.endswith("le"):
        n -= 1
    return max(1, n)


STEP_CUES = ["then", "and find", "and write", "and state", "and graph", "and predict", "and explain",
             "show your work", "justify", "and check", "total", "after", "each", "per"]

DIFFICULTY_FEATURES = ["n_words", "n_sentences", "avg_word_len", "pct_long_words", "fk_grade", "n_numbers",
                       "n_operators", "n_formula_tokens", "step_cues", "est_steps", "lexicon_bloom_index"]


def readability_features(text: str) -> dict[str, float]:
    raw = str(text or "")
    t = normalize(raw)
    words = WORD_RE.findall(t)
    n_words = max(1, len(words))
    sentences = max(1, len(re.findall(r"[.?!]+", raw)))
    syll = sum(count_syllables(w) for w in words)
    fk = 0.39 * (n_words / sentences) + 11.8 * (syll / n_words) - 15.59
    nums = NUM_RE.findall(t)
    ops = len(re.findall(r"[+*/=^<>]|(?<=\s)-(?=\s)", t))
    cues = sum(t.count(c) for c in STEP_CUES)
    lex, _ = bloom_lexicon_scores(raw)
    est_steps = min(8, len(nums) // 2 + ops // 2 + cues)
    return {
        "n_words": float(n_words),
        "n_sentences": float(sentences),
        "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "pct_long_words": float(sum(len(w) >= 7 for w in words) / n_words),
        "fk_grade": float(fk),
        "n_numbers": float(len(nums)),
        "n_operators": float(ops),
        "n_formula_tokens": float(len(formula_tokens(raw))),
        "step_cues": float(cues),
        "est_steps": float(est_steps),
        "lexicon_bloom_index": float(np.dot(lex, np.arange(len(BLOOM_ORDER)))),
    }
