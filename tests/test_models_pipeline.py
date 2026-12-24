import numpy as np
import pandas as pd
import pytest

from qtagger.models import BloomTagger, DifficultyEstimator, ObjectiveTagger
from qtagger.pipeline import QuestionTagger, ReviewPolicy, queue_summary, review_queue
from qtagger.text import BLOOM_ORDER


# ----------------------------------------------------------------- objective model
def test_objective_proba_rows_sum_to_one(tagger, train_test):
    _, test = train_test
    p = tagger.objective_model.predict_proba(test["text"].tolist()[:20])
    assert p.shape == (20, 40)
    assert np.allclose(p.sum(axis=1), 1.0)


def test_retrieval_and_classifier_are_distributions(tagger):
    texts = ["Find the slope of the line through (1, 2) and (3, 8)."]
    for p in (tagger.objective_model.retrieval_proba(texts), tagger.objective_model.classifier_proba(texts)):
        assert np.allclose(p.sum(axis=1), 1.0) and (p >= 0).all()


def test_top_k_sorted_and_sized(tagger):
    top = tagger.objective_model.top_k(["Use F = ma to find the acceleration of a 4 kg cart pushed with 20 N."], k=5)[0]
    assert len(top) == 5
    scores = [s for _, s in top]
    assert scores == sorted(scores, reverse=True)


def test_top_k_clamped(tagger):
    assert len(tagger.objective_model.top_k(["density"], k=999)[0]) == 40
    assert len(tagger.objective_model.top_k(["density"], k=0)[0]) == 1


OBJECTIVE_CASES = [
    ("A right triangle has legs 6 cm and 8 cm. Find the hypotenuse.", "M8.G.1"),
    ("A 12 V battery is connected to a 4 Ω resistor. Use Ohm's law to find the current.", "S9.PS.2"),
    ("Find the kinetic energy of a 3 kg ball moving at 4 m/s.", "S8.PS.2"),
    ("Use a Punnett square for a cross of Bb × bb.", "S8.LS.1"),
    ("Find the greatest common factor of 24 and 36.", "M6.NS.2"),
    ("A block has a mass of 60 g and a volume of 20 cm^3. Find its density.", "S9.PS.3"),
]


def test_objective_obvious_items(tagger):
    preds = [t[0][0] for t in tagger.objective_model.top_k([t for t, _ in OBJECTIVE_CASES], k=1)]
    assert preds == [c for _, c in OBJECTIVE_CASES]


def test_retrieval_works_zero_shot_on_objective_text(tagger, framework):
    # Retrieval should recognise each objective's own description
    descs = [o.description for o in framework.objectives]
    p = tagger.objective_model.retrieval_proba(descs)
    hits = np.mean([framework.codes[i] == framework.codes[j] for j, i in enumerate(p.argmax(axis=1))])
    assert hits >= 0.9


def test_objective_unfitted_raises(framework):
    with pytest.raises(RuntimeError):
        ObjectiveTagger(framework).predict_proba(["x"])


def test_objective_rejects_unknown_labels(framework):
    with pytest.raises(ValueError):
        ObjectiveTagger(framework).fit(["a question", "b question"], ["M6.NS.1", "Z9.ZZ.9"])


def test_alpha_one_equals_classifier(tagger):
    om = tagger.objective_model
    texts = ["Solve 3x + 5 = 20."]
    old = om.alpha
    try:
        om.alpha = 1.0
        assert np.allclose(om.predict_proba(texts), om.classifier_proba(texts))
    finally:
        om.alpha = old


# ----------------------------------------------------------------- Bloom model
def test_bloom_predict_returns_valid_levels(tagger, train_test):
    _, test = train_test
    preds = tagger.bloom_model.predict(test["text"].tolist()[:30])
    assert set(preds) <= set(BLOOM_ORDER)


def test_bloom_proba_shape(tagger):
    p = tagger.bloom_model.predict_proba(["Define slope.", "Design a poster about cells."])
    assert p.shape == (2, 6) and np.allclose(p.sum(axis=1), 1.0)


BLOOM_CASES = [
    ("Define the term 'reciprocal'.", "Remember"),
    ("Design your own word problem that uses percent change, then write a solution.", "Create"),
    ("A classmate claims that heavier objects fall faster. Do you agree? Justify your answer.", "Evaluate"),
    ("Compare kinetic energy and potential energy. How are they different?", "Analyze"),
]


def test_bloom_obvious_items(tagger):
    assert tagger.bloom_model.predict([t for t, _ in BLOOM_CASES]) == [lv for _, lv in BLOOM_CASES]


def test_bloom_rejects_unknown_level():
    with pytest.raises(ValueError):
        BloomTagger().fit(["a", "b"], ["Remember", "Synthesize"])


def test_bloom_unfitted_raises():
    with pytest.raises(RuntimeError):
        BloomTagger().predict_proba(["x"])


# ----------------------------------------------------------------- difficulty
def test_difficulty_score_in_unit_interval(tagger, train_test):
    _, test = train_test
    s = tagger.difficulty_model.score(test["text"].tolist())
    assert (s >= 0).all() and (s <= 1).all()


def test_difficulty_orders_simple_vs_complex(tagger):
    simple = "Define the term 'ratio'."
    complex_ = ("Tickets cost $4 for children and $9 for adults. 40 tickets earned $260. Write and solve a "
                "system of equations using substitution, then justify which method is more efficient.")
    s = tagger.difficulty_model.score([simple, complex_])
    assert s[1] > s[0]


def test_difficulty_feature_matrix_shape():
    X = DifficultyEstimator.features(["a b c", "Solve 2x = 4."])
    assert X.shape == (2, 11)


def test_difficulty_rejects_bad_labels():
    with pytest.raises(ValueError):
        DifficultyEstimator().fit(["a", "b"], ["easy", "impossible"])


# ----------------------------------------------------------------- pipeline
def test_tag_returns_complete_result(tagger):
    r = tagger.tag(["Find the circumference of a circle with radius 5 cm."], k=3)[0]
    assert r.objective == "M7.G.1"
    assert len(r.objective_top_k) == 3
    assert 0 <= r.objective_confidence <= 1 and 0 <= r.bloom_confidence <= 1
    assert r.difficulty in {"easy", "medium", "hard"}


def test_tag_empty_list(tagger):
    assert tagger.tag([]) == []


def test_tag_preserves_ids(tagger):
    res = tagger.tag(["Define density.", "Define slope."], ids=["a", "b"])
    assert [r.question_id for r in res] == ["a", "b"]


def test_to_dict_is_json_friendly(tagger):
    import json
    d = tagger.tag(["Define density."])[0].to_dict()
    json.dumps(d)
    assert set(d["objective_top_k"][0]) == {"code", "score"}


def test_unfitted_pipeline_raises(framework):
    with pytest.raises(RuntimeError):
        QuestionTagger(framework).tag(["x"])


def test_fit_requires_columns(framework):
    with pytest.raises(ValueError, match="missing"):
        QuestionTagger(framework).fit(pd.DataFrame({"text": ["a"]}))


def test_off_topic_question_goes_to_review(tagger):
    r = tagger.tag(["Why does a metal spoon feel colder than a wooden spoon at the same temperature?"])[0]
    assert r.needs_review and r.review_reasons


def test_clear_in_distribution_question_auto_accepted(tagger):
    r = tagger.tag(["Use a Punnett square for a cross of Tt × Tt to find the probability of a short offspring."])[0]
    assert not r.needs_review


def test_review_policy_reasons():
    pol = ReviewPolicy()
    assert pol.reasons(0.9, 0.5, 0.9, False) == []
    assert set(pol.reasons(0.1, 0.01, 0.2, True)) == {"low_objective_confidence", "ambiguous_objective",
                                                      "low_bloom_confidence", "retrieval_classifier_disagree"}


def test_strict_policy_queues_more(framework, train_test, tagger):
    _, test = train_test
    lenient = QuestionTagger(framework, policy=ReviewPolicy(0.0, 0.0, 0.0, False))
    lenient.objective_model, lenient.bloom_model, lenient.difficulty_model = (
        tagger.objective_model, tagger.bloom_model, tagger.difficulty_model)
    lenient.fitted = True
    a = lenient.tag_frame(test)["needs_review"].mean()
    b = tagger.tag_frame(test)["needs_review"].mean()
    assert a == 0 and b > a


def test_tag_frame_includes_truth_columns(tagger, train_test):
    _, test = train_test
    out = tagger.tag_frame(test.head(10))
    for c in ["pred_objective", "pred_bloom", "pred_difficulty", "true_objective", "true_bloom", "needs_review"]:
        assert c in out.columns
    assert len(out) == 10


def test_review_queue_sorted_by_confidence(tagger, train_test):
    _, test = train_test
    q = review_queue(tagger.tag_frame(test))
    assert q["needs_review"].all()
    assert q["objective_confidence"].is_monotonic_increasing


def test_queue_summary_counts(tagger, train_test):
    _, test = train_test
    tagged = tagger.tag_frame(test)
    s = queue_summary(tagged)
    assert s["n_items"] == len(test) and s["n_review"] == int(tagged["needs_review"].sum())
    assert "nan" not in s["reasons"]


def test_queue_summary_empty():
    s = queue_summary(pd.DataFrame({"needs_review": [], "review_reasons": []}))
    assert s["n_items"] == 0 and s["review_rate"] == 0.0


def test_save_load_roundtrip(tagger, tmp_path):
    p = tagger.save(tmp_path / "m.pkl")
    loaded = QuestionTagger.load(p)
    t = ["Solve 4x + 3 = 27."]
    assert loaded.tag(t)[0].to_dict() == tagger.tag(t)[0].to_dict()


def test_load_rejects_other_pickles(tmp_path):
    import pickle
    p = tmp_path / "x.pkl"
    p.write_bytes(pickle.dumps({"a": 1}))
    with pytest.raises(TypeError):
        QuestionTagger.load(p)
