import numpy as np
import pytest

from qtagger.text import (BLOOM_ORDER, DIFFICULTY_FEATURES, augment, bloom_lexicon_scores, count_syllables,
                          formula_tokens, keyword_matrix, normalize, readability_features)


def test_normalize_maps_unicode_symbols():
    assert normalize("3 × 4 − 2 ÷ π") == "3 * 4 - 2 / pi"


def test_normalize_handles_none():
    assert normalize(None) == ""


def test_normalize_collapses_whitespace_and_lowercases():
    assert normalize("  Find   THE Slope ") == "find the slope"


FORMULA_CASES = [
    ("Solve x + 4 = 10.", "__equation__"),
    ("It is 20% off.", "__percent__"),
    ("Evaluate 3^2.", "__power__"),
    ("Compute 3/4 ÷ 1/2.", "__fraction__"),
    ("Use π ≈ 3.14.", "__pi__"),
    ("It costs $12.", "__money__"),
    ("Write 3 × 10^4.", "__sci10__"),
    ("The line through (1, 2) and (3, 4).", "__coord__"),
    ("A force of 20 N acts.", "__unit_force__"),
    ("A wave of 5 Hz.", "__unit_freq__"),
    ("A 9 V battery and 3 Ω resistor.", "__unit_elec__"),
    ("A cross of Tt × tt.", "__allele__"),
    ("Pressure 1010 hPa.", "__unit_pressure__"),
]


def test_formula_tokens_detect_notation():
    missed = [(t, tok) for t, tok in FORMULA_CASES if tok not in formula_tokens(t)]
    assert missed == []


def test_formula_tokens_empty_for_plain_prose():
    assert formula_tokens("Explain why the sky looks blue.") == []


def test_augment_appends_tokens():
    a = augment("Solve x + 4 = 10.")
    assert a.startswith("solve x + 4 = 10.") and "__equation__" in a


def test_keyword_matrix_shape_and_hits():
    m = keyword_matrix(["the slope and y-intercept", "a punnett square"], [["slope", "y-intercept"], ["punnett square"]])
    assert m.shape == (2, 2)
    assert m[0, 0] == 1.0 and m[0, 1] == 0.0 and m[1, 1] == 1.0


LEXICON_CASES = [
    ("Define the term 'isotope'.", "Remember"),
    ("Explain in your own words why ice floats.", "Understand"),
    ("Calculate the area of the triangle.", "Apply"),
    ("Compare mitosis and meiosis.", "Analyze"),
    ("Justify whether the claim is valid.", "Evaluate"),
    ("Design an experiment to test plant growth.", "Create"),
]


def test_lexicon_top_level():
    for text, level in LEXICON_CASES:
        p, verb = bloom_lexicon_scores(text)
        assert BLOOM_ORDER[int(np.argmax(p))] == level, text
        assert verb is not None


def test_lexicon_uniform_without_verbs():
    p, verb = bloom_lexicon_scores("The quick brown fox.")
    assert verb is None
    assert np.allclose(p, 1 / 6)


def test_lexicon_is_distribution():
    p, _ = bloom_lexicon_scores("Compare and justify, then design a plan.")
    assert abs(p.sum() - 1) < 1e-9 and (p > 0).all()


def test_lexicon_word_boundaries():
    # 'named' should not count as the verb 'name'; 'listen' not 'list'
    _, verb = bloom_lexicon_scores("Listen to the sound that was named.")
    assert verb is None


def test_count_syllables():
    assert count_syllables("cat") == 1
    assert count_syllables("probability") >= 4
    assert count_syllables("") == 0


def test_readability_feature_keys():
    f = readability_features("Find the slope of the line through (1, 2) and (3, 8).")
    assert list(f) == DIFFICULTY_FEATURES


def test_longer_multistep_question_has_more_steps():
    short = readability_features("Define density.")
    long = readability_features("A jacket costs $80. It is 20% off, then 8% tax is added. Find the total and show your work.")
    assert long["est_steps"] > short["est_steps"]
    assert long["n_numbers"] > short["n_numbers"]
