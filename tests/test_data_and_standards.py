import json

import pandas as pd
import pytest

from qtagger.framework_spec import OBJECTIVES
from qtagger.generate import BLOOM_LEVELS, DIFFICULTY_LEVELS, generate_questions, standards_records, write_data
from qtagger.standards import Framework, Objective, normalize_legacy_tag, validate


# ----------------------------------------------------------------- framework
def test_framework_has_40_objectives(framework):
    assert len(framework) == 40


def test_codes_unique(framework):
    assert len(set(framework.codes)) == len(framework.codes)


def test_grades_and_subjects_covered(framework):
    assert {o.grade for o in framework.objectives} == {6, 7, 8, 9}
    assert {o.subject for o in framework.objectives} == {"Math", "Science"}


def test_every_objective_has_keywords_and_description(framework):
    for o in framework.objectives:
        assert len(o.keywords) >= 3
        assert len(o.description.split()) >= 8


def test_document_contains_title_and_keywords(framework):
    o = framework.get("M7.RP.2")
    assert o.title in o.document and "discount" in o.document


def test_contains_and_get(framework):
    assert "M8.G.1" in framework
    assert "X1.Y.1" not in framework
    with pytest.raises(KeyError):
        framework.get("X1.Y.1")


def test_validate_rejects_duplicate_codes():
    o = Objective("M6.NS.1", 6, "Math", "d", "t", "desc words here", ("a",))
    with pytest.raises(ValueError, match="duplicate"):
        validate([o, o])


def test_validate_rejects_bad_code_format():
    with pytest.raises(ValueError, match="bad code"):
        validate([Objective("Math6-1", 6, "Math", "d", "t", "desc", ("a",))])


def test_validate_rejects_grade_mismatch():
    with pytest.raises(ValueError, match="grade"):
        validate([Objective("M6.NS.1", 7, "Math", "d", "t", "desc", ("a",))])


def test_validate_rejects_subject_mismatch():
    with pytest.raises(ValueError, match="subject"):
        validate([Objective("S6.PS.1", 6, "Math", "d", "t", "desc", ("a",))])


def test_validate_rejects_missing_keywords():
    with pytest.raises(ValueError, match="missing"):
        validate([Objective("S6.PS.1", 6, "Science", "d", "t", "desc", ())])


def test_standards_json_matches_spec(framework):
    assert framework.codes == [o["code"] for o in OBJECTIVES]


def test_standards_records_have_no_generation_hints():
    rec = standards_records()[0]
    assert "apply" not in rec and "claims" not in rec and "keywords" in rec


def test_normalize_legacy_tag_valid_variants(framework):
    for tag in ("M7.RP.2", "m7.rp.2", " m7.RP.2 "):
        assert normalize_legacy_tag(tag, framework) == "M7.RP.2"


def test_normalize_legacy_tag_unmappable(framework):
    for tag in ("RP.2", "Gr7 percent", "", None, "nan"):
        assert normalize_legacy_tag(tag, framework) is None


# ----------------------------------------------------------------- generated bank
def test_bank_size_at_least_400(bank):
    assert len(bank) >= 400


def test_bank_columns(bank):
    for c in ["question_id", "text", "subject", "grade", "objective", "bloom", "difficulty", "legacy_tag", "label_noise"]:
        assert c in bank.columns


def test_bank_ids_and_texts_unique(bank):
    assert bank["question_id"].is_unique
    assert bank["text"].is_unique


def test_bank_labels_valid(bank, framework):
    assert set(bank["objective"]) <= set(framework.codes)
    assert set(bank["bloom"]) <= set(BLOOM_LEVELS)
    assert set(bank["difficulty"]) <= set(DIFFICULTY_LEVELS)


def test_every_objective_represented(bank, framework):
    assert set(bank["objective"]) == set(framework.codes)


def test_all_bloom_levels_represented(bank):
    assert set(bank["bloom"]) == set(BLOOM_LEVELS)


def test_difficulty_roughly_balanced(bank):
    share = bank["difficulty"].value_counts(normalize=True)
    assert share.min() > 0.25


def test_label_noise_is_small(bank):
    assert 0 < bank["label_noise"].mean() < 0.1


def test_legacy_tags_are_messy(bank):
    blank = bank["legacy_tag"].isna().mean()
    assert 0.2 < blank < 0.5


def test_generator_is_deterministic():
    a = generate_questions(seed=11, n_target=200)
    b = generate_questions(seed=11, n_target=200)
    pd.testing.assert_frame_equal(a, b)


def test_generator_seed_changes_output():
    a = generate_questions(seed=11, n_target=200)
    b = generate_questions(seed=12, n_target=200)
    assert not a["text"].equals(b["text"])


def test_committed_bank_matches_generator(bank):
    regenerated = generate_questions()
    assert regenerated["text"].tolist() == bank["text"].tolist()


def test_write_data_creates_files(tmp_path):
    s, q = write_data(tmp_path, seed=3, n_target=120)
    data = json.loads(s.read_text())
    assert len(data["objectives"]) == 40
    assert "not copied" in data["note"]
    assert len(pd.read_csv(q)) > 50
    Framework.load(s)  # validates
