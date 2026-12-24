"""End-to-end QuestionTagger with confidence scores and a human-review queue."""
from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .models import BloomTagger, DifficultyEstimator, ObjectiveTagger
from .standards import Framework
from .text import bloom_lexicon_scores


@dataclass
class ReviewPolicy:
    """Rules that send an item to the human-review queue."""
    min_objective_confidence: float = 0.45
    min_objective_margin: float = 0.10
    min_bloom_confidence: float = 0.55
    flag_retrieval_disagreement: bool = True

    def reasons(self, obj_conf: float, obj_margin: float, bloom_conf: float, disagree: bool) -> list[str]:
        r = []
        if obj_conf < self.min_objective_confidence:
            r.append("low_objective_confidence")
        if obj_margin < self.min_objective_margin:
            r.append("ambiguous_objective")
        if bloom_conf < self.min_bloom_confidence:
            r.append("low_bloom_confidence")
        if self.flag_retrieval_disagreement and disagree:
            r.append("retrieval_classifier_disagree")
        return r


@dataclass
class TagResult:
    text: str
    objective: str
    objective_confidence: float
    objective_top_k: list[tuple[str, float]]
    bloom: str
    bloom_confidence: float
    bloom_verb: str | None
    difficulty: str
    difficulty_score: float
    needs_review: bool
    review_reasons: list[str] = field(default_factory=list)
    question_id: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["objective_top_k"] = [{"code": c, "score": round(s, 4)} for c, s in self.objective_top_k]
        return d


class QuestionTagger:
    def __init__(self, framework: Framework, policy: ReviewPolicy | None = None, top_k: int = 3):
        self.framework = framework
        self.policy = policy or ReviewPolicy()
        self.top_k_default = top_k
        self.objective_model = ObjectiveTagger(framework)
        self.bloom_model = BloomTagger()
        self.difficulty_model = DifficultyEstimator()
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "QuestionTagger":
        required = {"text", "objective", "bloom", "difficulty"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"training frame missing columns: {sorted(missing)}")
        texts = df["text"].astype(str).tolist()
        self.objective_model.fit(texts, df["objective"].tolist())
        self.bloom_model.fit(texts, df["bloom"].tolist())
        self.difficulty_model.fit(texts, df["difficulty"].tolist())
        self.fitted = True
        return self

    def tag(self, texts: list[str], k: int | None = None, ids: list[str] | None = None) -> list[TagResult]:
        if not self.fitted:
            raise RuntimeError("QuestionTagger is not fitted")
        texts = [str(t) for t in texts]
        if not texts:
            return []
        k = k or self.top_k_default
        om = self.objective_model
        p_obj = om.predict_proba(texts)
        p_clf_top = om.classifier_proba(texts).argmax(axis=1)
        p_ret_top = om.retrieval_proba(texts).argmax(axis=1)
        topk = om.top_k(texts, k=max(k, 2), proba=p_obj)
        p_bloom = self.bloom_model.predict_proba(texts)
        p_diff = self.difficulty_model.predict_proba(texts)
        d_score = 0.5 * p_diff[:, 1] + p_diff[:, 2]
        out = []
        for i, t in enumerate(texts):
            top = topk[i]
            conf, margin = top[0][1], top[0][1] - top[1][1]
            bi = int(p_bloom[i].argmax())
            bconf = float(p_bloom[i, bi])
            disagree = bool(p_clf_top[i] != p_ret_top[i])
            reasons = self.policy.reasons(conf, margin, bconf, disagree)
            out.append(TagResult(
                text=t, objective=top[0][0], objective_confidence=round(conf, 4), objective_top_k=top[:k],
                bloom=self.bloom_model.levels[bi], bloom_confidence=round(bconf, 4),
                bloom_verb=bloom_lexicon_scores(t)[1],
                difficulty=DifficultyEstimator.LEVELS[int(p_diff[i].argmax())],
                difficulty_score=round(float(d_score[i]), 4),
                needs_review=bool(reasons), review_reasons=reasons,
                question_id=ids[i] if ids is not None else None,
            ))
        return out

    def tag_frame(self, df: pd.DataFrame, k: int | None = None) -> pd.DataFrame:
        ids = df["question_id"].astype(str).tolist() if "question_id" in df.columns else None
        res = self.tag(df["text"].astype(str).tolist(), k=k, ids=ids)
        rows = []
        for r in res:
            row = {"question_id": r.question_id, "text": r.text, "pred_objective": r.objective,
                   "objective_confidence": r.objective_confidence,
                   "top_k": "; ".join(f"{c} ({s:.2f})" for c, s in r.objective_top_k),
                   "pred_bloom": r.bloom, "bloom_confidence": r.bloom_confidence, "bloom_verb": r.bloom_verb or "",
                   "pred_difficulty": r.difficulty, "difficulty_score": r.difficulty_score,
                   "needs_review": r.needs_review, "review_reasons": ", ".join(r.review_reasons)}
            rows.append(row)
        out = pd.DataFrame(rows)
        for col in ("objective", "bloom", "difficulty"):
            if col in df.columns:
                out["true_" + col] = df[col].values
        return out

    # -- persistence
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @staticmethod
    def load(path: str | Path) -> "QuestionTagger":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, QuestionTagger):
            raise TypeError("file does not contain a QuestionTagger")
        return obj


def review_queue(tagged: pd.DataFrame) -> pd.DataFrame:
    """Items needing human review, least confident first."""
    q = tagged[tagged["needs_review"]].copy()
    return q.sort_values(["objective_confidence", "bloom_confidence"]).reset_index(drop=True)


def queue_summary(tagged: pd.DataFrame) -> dict:
    n = len(tagged)
    nq = int(tagged["needs_review"].sum()) if n else 0
    reasons: dict[str, int] = {}
    for s in tagged.get("review_reasons", pd.Series(dtype=str)).fillna(""):
        for r in filter(None, [x.strip() for x in str(s).split(",")]):
            reasons[r] = reasons.get(r, 0) + 1
    return {"n_items": n, "n_review": nq, "review_rate": (nq / n) if n else 0.0, "reasons": reasons}


def confidence_array(results: list[TagResult]) -> np.ndarray:
    return np.array([r.objective_confidence for r in results])
