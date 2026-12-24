"""The three predictors: objective (hybrid retrieval + classifier), Bloom level, difficulty."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .standards import Framework
from .text import (BLOOM_ORDER, DIFFICULTY_FEATURES, augment, bloom_lexicon_scores, keyword_matrix,
                   readability_features)


def _softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = x / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _rownorm(p: np.ndarray) -> np.ndarray:
    s = p.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return p / s


class ObjectiveTagger:
    """Hybrid: alpha * one-vs-rest linear SVM + (1 - alpha) * retrieval.

    The SVM's one-vs-rest margins are turned into a distribution with a
    temperature softmax (these are confidence scores, NOT calibrated probabilities).

    Retrieval = cosine(question TF-IDF, objective document TF-IDF) + keyword hits,
    softmaxed into a distribution over all objectives. Retrieval works zero-shot,
    so objectives with no training items can still be suggested.
    """

    def __init__(self, framework: Framework, alpha: float = 0.7, keyword_weight: float = 1.5,
                 retrieval_temperature: float = 0.08, C: float = 1.0, svm_temperature: float = 0.25):
        self.framework = framework
        self.alpha = alpha
        self.keyword_weight = keyword_weight
        self.retrieval_temperature = retrieval_temperature
        self.C = C
        self.svm_temperature = svm_temperature
        self.codes = framework.codes
        self._kw = [list(o.keywords) for o in framework.objectives]
        self.fitted = False

    # -- features
    def _features(self, texts: list[str]):
        aug = [augment(t) for t in texts]
        w = self.word_vec.transform(aug)
        c = self.char_vec.transform(aug)
        k = sparse.csr_matrix(keyword_matrix(texts, self._kw) * self.keyword_weight)
        return sparse.hstack([w, 0.6 * c, k]).tocsr()

    def fit(self, texts: list[str], labels: list[str]) -> "ObjectiveTagger":
        unknown = set(labels) - set(self.codes)
        if unknown:
            raise ValueError(f"labels not in framework: {sorted(unknown)}")
        docs = [augment(o.document) for o in self.framework.objectives]
        aug = [augment(t) for t in texts]
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                        token_pattern=r"(?u)\b[\w^]+\b").fit(aug + docs)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                        min_df=2).fit(aug)
        self.doc_matrix = self.word_vec.transform(docs)
        X = self._features(texts)
        self.clf = LinearSVC(C=self.C)  # one-vs-rest by construction
        self.clf.fit(X, labels)
        self.fitted = True
        return self

    # -- scoring
    def retrieval_proba(self, texts: list[str]) -> np.ndarray:
        q = self.word_vec.transform([augment(t) for t in texts])
        cos = (q @ self.doc_matrix.T).toarray()
        kw = keyword_matrix(texts, self._kw)
        return _softmax(cos + 0.5 * kw, self.retrieval_temperature)

    def classifier_proba(self, texts: list[str]) -> np.ndarray:
        dec = self.clf.decision_function(self._features(texts))
        if dec.ndim == 1:  # binary edge case
            dec = np.column_stack([-dec, dec])
        full = np.full((len(texts), len(self.codes)), -10.0)
        for j, cls in enumerate(self.clf.classes_):
            full[:, self.codes.index(cls)] = dec[:, j]
        return _softmax(full, self.svm_temperature)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("ObjectiveTagger is not fitted")
        return self.alpha * self.classifier_proba(texts) + (1 - self.alpha) * self.retrieval_proba(texts)

    def top_k(self, texts: list[str], k: int = 3, proba: np.ndarray | None = None) -> list[list[tuple[str, float]]]:
        p = self.predict_proba(texts) if proba is None else proba
        k = max(1, min(k, len(self.codes)))
        idx = np.argsort(-p, axis=1)[:, :k]
        return [[(self.codes[j], float(p[i, j])) for j in row] for i, row in enumerate(idx)]


class BloomTagger:
    """beta * logistic regression (TF-IDF + lexicon features) + (1 - beta) * verb lexicon."""

    def __init__(self, beta: float = 0.75, C: float = 10.0):
        self.beta = beta
        self.C = C
        self.levels = list(BLOOM_ORDER)
        self.fitted = False

    def _lex(self, texts: list[str]) -> np.ndarray:
        return np.vstack([bloom_lexicon_scores(t)[0] for t in texts])

    def _features(self, texts: list[str]):
        w = self.vec.transform([augment(t) for t in texts])
        return sparse.hstack([w, sparse.csr_matrix(self._lex(texts) * 2.0)]).tocsr()

    def fit(self, texts: list[str], labels: list[str]) -> "BloomTagger":
        bad = set(labels) - set(self.levels)
        if bad:
            raise ValueError(f"unknown Bloom levels: {sorted(bad)}")
        self.vec = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=1).fit([augment(t) for t in texts])
        self.clf = LogisticRegression(alpha=1.0 / self.C, max_iter=3000).fit(self._features(texts), labels)
        self.fitted = True
        return self

    def lexicon_proba(self, texts: list[str]) -> np.ndarray:
        return self._lex(texts)

    def classifier_proba(self, texts: list[str]) -> np.ndarray:
        raw = self.clf.predict_proba(self._features(texts))
        out = np.zeros((len(texts), len(self.levels)))
        for j, cls in enumerate(self.clf.classes_):
            out[:, self.levels.index(cls)] = raw[:, j]
        return out

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("BloomTagger is not fitted")
        return self.beta * self.classifier_proba(texts) + (1 - self.beta) * self.lexicon_proba(texts)

    def predict(self, texts: list[str]) -> list[str]:
        p = self.predict_proba(texts)
        return [self.levels[i] for i in p.argmax(axis=1)]


class DifficultyEstimator:
    """Multinomial logistic regression on readability / step-count features.

    Also returns a continuous score in [0, 1]: 0.5 * P(medium) + 1.0 * P(hard).
    """

    LEVELS = ["easy", "medium", "hard"]

    def __init__(self, C: float = 1.0):
        self.C = C
        self.fitted = False

    @staticmethod
    def features(texts: list[str]) -> np.ndarray:
        rows = [readability_features(t) for t in texts]
        return np.array([[r[f] for f in DIFFICULTY_FEATURES] for r in rows], dtype=float)

    def fit(self, texts: list[str], labels: list[str]) -> "DifficultyEstimator":
        bad = set(labels) - set(self.LEVELS)
        if bad:
            raise ValueError(f"unknown difficulty labels: {sorted(bad)}")
        self.model = make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0 / self.C, max_iter=3000))
        self.model.fit(self.features(texts), labels)
        self.fitted = True
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("DifficultyEstimator is not fitted")
        raw = self.model.predict_proba(self.features(texts))
        classes = list(self.model.classes_)
        return np.column_stack([raw[:, classes.index(l)] if l in classes else np.zeros(len(texts))
                                for l in self.LEVELS])

    def predict(self, texts: list[str]) -> list[str]:
        return [self.LEVELS[i] for i in self.predict_proba(texts).argmax(axis=1)]

    def score(self, texts: list[str]) -> np.ndarray:
        p = self.predict_proba(texts)
        return 0.5 * p[:, 1] + 1.0 * p[:, 2]
