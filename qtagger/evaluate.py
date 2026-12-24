"""Held-out evaluation: top-1/top-3 objective accuracy, Bloom macro-F1, difficulty, review queue."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from .pipeline import QuestionTagger, ReviewPolicy  # noqa: E402
from .standards import Framework, normalize_legacy_tag  # noqa: E402
from .text import BLOOM_ORDER  # noqa: E402


def split(df: pd.DataFrame, test_size: float = 0.25, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr, te = train_test_split(df, test_size=test_size, random_state=seed, stratify=df["objective"])
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def top_k_accuracy(true: list[str], ranked: list[list[str]], k: int) -> float:
    if not true:
        return 0.0
    return float(np.mean([t in r[:k] for t, r in zip(true, ranked)]))


def evaluate(tagger: QuestionTagger, test: pd.DataFrame) -> tuple[dict, pd.DataFrame, list[str]]:
    texts = test["text"].astype(str).tolist()
    y_obj = test["objective"].tolist()
    y_bloom = test["bloom"].tolist()
    y_diff = test["difficulty"].tolist()
    om = tagger.objective_model
    codes = om.codes

    def ranked(p):
        return [[codes[j] for j in np.argsort(-row)] for row in p]

    r_h, r_c, r_r = ranked(om.predict_proba(texts)), ranked(om.classifier_proba(texts)), ranked(om.retrieval_proba(texts))
    bm = tagger.bloom_model
    b_h = bm.predict(texts)
    b_lex = [bm.levels[i] for i in bm.lexicon_proba(texts).argmax(axis=1)]
    b_clf = [bm.levels[i] for i in bm.classifier_proba(texts).argmax(axis=1)]
    d_pred = tagger.difficulty_model.predict(texts)
    order = {"easy": 0, "medium": 1, "hard": 2}

    tagged = tagger.tag_frame(test)
    correct = (tagged["pred_objective"] == tagged["true_objective"]) & (tagged["pred_bloom"] == tagged["true_bloom"])
    auto = ~tagged["needs_review"]
    obj_ok = tagged["pred_objective"] == tagged["true_objective"]

    res = {
        "n_test": len(test),
        "objective": {
            "top1_hybrid": top_k_accuracy(y_obj, r_h, 1), "top3_hybrid": top_k_accuracy(y_obj, r_h, 3),
            "top1_classifier_only": top_k_accuracy(y_obj, r_c, 1), "top3_classifier_only": top_k_accuracy(y_obj, r_c, 3),
            "top1_retrieval_only": top_k_accuracy(y_obj, r_r, 1), "top3_retrieval_only": top_k_accuracy(y_obj, r_r, 3),
        },
        "bloom": {
            "macro_f1_hybrid": float(f1_score(y_bloom, b_h, average="macro", labels=BLOOM_ORDER, zero_division=0)),
            "accuracy_hybrid": float(accuracy_score(y_bloom, b_h)),
            "macro_f1_lexicon_only": float(f1_score(y_bloom, b_lex, average="macro", labels=BLOOM_ORDER, zero_division=0)),
            "macro_f1_classifier_only": float(f1_score(y_bloom, b_clf, average="macro", labels=BLOOM_ORDER, zero_division=0)),
        },
        "difficulty": {
            "accuracy": float(accuracy_score(y_diff, d_pred)),
            "within_one_level": float(np.mean([abs(order[a] - order[b]) <= 1 for a, b in zip(y_diff, d_pred)])),
            "majority_baseline": float(pd.Series(y_diff).value_counts(normalize=True).max()),
        },
        "review_queue": {
            "review_rate": float(tagged["needs_review"].mean()),
            "objective_acc_auto_accepted": float(obj_ok[auto].mean()) if auto.any() else None,
            "objective_acc_in_queue": float(obj_ok[~auto].mean()) if (~auto).any() else None,
            "both_tags_correct_auto_accepted": float(correct[auto].mean()) if auto.any() else None,
        },
    }
    return res, tagged, b_h


def legacy_tag_quality(df: pd.DataFrame, framework: Framework) -> dict:
    mapped = [normalize_legacy_tag(t, framework) for t in df["legacy_tag"].fillna("")]
    n = len(df)
    missing = sum(1 for t in df["legacy_tag"].fillna("") if not str(t).strip())
    valid = sum(m is not None for m in mapped)
    correct = sum(m == o for m, o in zip(mapped, df["objective"]))
    return {"n": n, "missing": missing, "missing_rate": missing / n, "valid_code_rate": valid / n,
            "correct_rate": correct / n}


def plot_confusion(y_true: list[str], y_pred: list[str], labels: list[str], path: str | Path,
                   title: str, normalize: bool = True, fontsize: int = 8) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = cm.astype(float)
    if normalize:
        rs = disp.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1
        disp = disp / rs
    size = max(5.5, 0.22 * len(labels) + 3)
    fig, ax = plt.subplots(figsize=(size, size * 0.9), dpi=130)
    im = ax.imshow(disp, cmap="Blues", vmin=0, vmax=1 if normalize else disp.max())
    if len(labels) <= 12:
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j]:
                    ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=fontsize,
                            color="white" if disp[i, j] > 0.6 else "#1f1f1f")
    ax.set_xticks(range(len(labels)), labels, rotation=45 if len(labels) <= 12 else 90, ha="right" if len(labels) <= 12 else "center", fontsize=fontsize)
    ax.set_yticks(range(len(labels)), labels, fontsize=fontsize)
    ax.set_xlabel("predicted", fontsize=9)
    ax.set_ylabel("true", fontsize=9)
    ax.set_title(title, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("share of true row" if normalize else "count", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def run_evaluation(df: pd.DataFrame, framework: Framework, out_dir: str | Path, seed: int = 7,
                   policy: ReviewPolicy | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test = split(df, seed=seed)
    tagger = QuestionTagger(framework, policy=policy).fit(train)
    res, tagged, b_pred = evaluate(tagger, test)
    res["n_train"] = len(train)
    res["legacy_tags"] = legacy_tag_quality(df, framework)
    plot_confusion(test["bloom"].tolist(), b_pred, BLOOM_ORDER, out_dir / "bloom_confusion_matrix.png",
                   "Bloom level confusion matrix (held-out test set)")
    plot_confusion(test["objective"].tolist(), tagged["pred_objective"].tolist(), framework.codes,
                   out_dir / "objective_confusion_matrix.png",
                   "Objective confusion matrix, top-1 (held-out, row-normalised)", fontsize=6)
    tagged.to_csv(out_dir / "test_predictions.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
