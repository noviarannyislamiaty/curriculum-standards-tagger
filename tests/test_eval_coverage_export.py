import json

import pandas as pd
import pytest
from openpyxl import load_workbook

from qtagger.coverage import coverage_gaps, coverage_matrix, coverage_summary, plot_coverage_heatmap
from qtagger.evaluate import evaluate, legacy_tag_quality, plot_confusion, run_evaluation, split, top_k_accuracy
from qtagger.export import SHEETS, export_csv, export_excel
from qtagger.pipeline import review_queue
from qtagger.text import BLOOM_ORDER

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


# ----------------------------------------------------------------- split / metrics
def test_split_is_disjoint_and_stratified(train_test, bank):
    train, test = train_test
    assert set(train["question_id"]).isdisjoint(test["question_id"])
    assert len(train) + len(test) == len(bank)
    assert set(test["objective"]) == set(bank["objective"])


def test_split_deterministic(bank):
    a, _ = split(bank, seed=7)
    b, _ = split(bank, seed=7)
    assert a["question_id"].tolist() == b["question_id"].tolist()


def test_top_k_accuracy_basic():
    assert top_k_accuracy(["a", "b"], [["a", "x"], ["x", "b"]], 1) == 0.5
    assert top_k_accuracy(["a", "b"], [["a", "x"], ["x", "b"]], 2) == 1.0
    assert top_k_accuracy([], [], 1) == 0.0


@pytest.fixture(scope="module")
def eval_result(tagger, train_test):
    _, test = train_test
    return evaluate(tagger, test)


def test_metrics_in_range(eval_result):
    res, _, _ = eval_result
    for group in ("objective", "bloom", "difficulty"):
        for v in res[group].values():
            assert 0.0 <= v <= 1.0


def test_top3_at_least_top1(eval_result):
    o = eval_result[0]["objective"]
    assert o["top3_hybrid"] >= o["top1_hybrid"]
    assert o["top3_retrieval_only"] >= o["top1_retrieval_only"]


def test_objective_accuracy_regression_floor(eval_result):
    # Synthetic templated data: guard against regressions, not a real-world claim
    assert eval_result[0]["objective"]["top1_hybrid"] >= 0.85


def test_hybrid_beats_retrieval_only(eval_result):
    o = eval_result[0]["objective"]
    assert o["top1_hybrid"] >= o["top1_retrieval_only"]


def test_bloom_hybrid_beats_lexicon_only(eval_result):
    b = eval_result[0]["bloom"]
    assert b["macro_f1_hybrid"] > b["macro_f1_lexicon_only"]


def test_bloom_not_suspiciously_perfect(eval_result):
    # label noise is injected, so a perfect score would indicate leakage
    assert eval_result[0]["bloom"]["macro_f1_hybrid"] < 0.99


def test_difficulty_beats_majority_baseline(eval_result):
    d = eval_result[0]["difficulty"]
    assert d["accuracy"] > d["majority_baseline"] + 0.1


def test_auto_accepted_more_accurate_than_queue(eval_result):
    q = eval_result[0]["review_queue"]
    assert q["objective_acc_auto_accepted"] >= q["objective_acc_in_queue"]


def test_legacy_tag_quality(bank, framework):
    q = legacy_tag_quality(bank, framework)
    assert q["n"] == len(bank)
    assert q["correct_rate"] <= q["valid_code_rate"] <= 1
    assert q["missing_rate"] > 0.2


def test_plot_confusion_writes_png(tmp_path):
    p = plot_confusion(["Apply", "Create"], ["Apply", "Apply"], BLOOM_ORDER, tmp_path / "cm.png", "t")
    assert p.read_bytes()[:8] == PNG_MAGIC


def test_run_evaluation_writes_artifacts(bank, framework, tmp_path):
    res = run_evaluation(bank, framework, tmp_path, seed=7)
    for f in ["bloom_confusion_matrix.png", "objective_confusion_matrix.png", "metrics.json", "test_predictions.csv"]:
        assert (tmp_path / f).exists()
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["objective"]["top1_hybrid"] == res["objective"]["top1_hybrid"]
    assert res["n_train"] + res["n_test"] == len(bank)


# ----------------------------------------------------------------- coverage
def test_coverage_matrix_full_grid(bank, framework):
    m = coverage_matrix(bank, framework)
    assert m.shape == (40, 6)
    assert list(m.columns) == BLOOM_ORDER
    assert m.values.sum() == len(bank)


def test_coverage_matrix_shows_missing_objectives_as_zero(bank, framework):
    m = coverage_matrix(bank[bank["objective"] != "M6.NS.1"], framework)
    assert m.loc["M6.NS.1"].sum() == 0


def test_coverage_gaps_threshold():
    m = pd.DataFrame([[0, 5], [2, 1]], index=["A", "B"], columns=["Apply", "Create"])
    g = coverage_gaps(m, min_items=2)
    assert set(zip(g["objective"], g["bloom"])) == {("A", "Apply"), ("B", "Create")}
    assert g["needed"].sum() == 3


def test_coverage_summary(bank, framework):
    m = coverage_matrix(bank, framework)
    s = coverage_summary(m, 2)
    assert s["cells"] == 240
    assert 0 < s["gap_cells"] < 240
    assert s["empty_cells"] <= s["gap_cells"]


def test_coverage_heatmap_png(bank, framework, tmp_path):
    p = plot_coverage_heatmap(coverage_matrix(bank, framework), tmp_path / "h.png")
    assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000


# ----------------------------------------------------------------- export
def test_export_csv_roundtrip(tagger, train_test, tmp_path):
    _, test = train_test
    tagged = tagger.tag_frame(test.head(15))
    p = export_csv(tagged, tmp_path / "sub" / "t.csv")
    assert len(pd.read_csv(p)) == 15


def test_export_excel_sheets(tagger, train_test, framework, tmp_path):
    _, test = train_test
    tagged = tagger.tag_frame(test)
    m = coverage_matrix(tagged, framework, "pred_objective", "pred_bloom")
    p = export_excel(tmp_path / "r.xlsx", tagged, review_queue(tagged), m, coverage_gaps(m), framework)
    wb = load_workbook(p)
    assert tuple(wb.sheetnames) == SHEETS
    assert wb["Tags"].max_row == len(tagged) + 1
    assert wb["Standards"].max_row == 41
    assert wb["Tags"]["A1"].font.bold
