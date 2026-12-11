"""Representasi fitur, seleksi fitur, dan reduksi dimensi.

- build_tfidf      : TfidfVectorizer default proyek (unigram + bigram, min_df 3, max_df 0,9, sublinear tf).
- SafeSelectKBest  : SelectKBest(chi2) yang memotong k ke jumlah fitur saat fit. Di dalam cross-validation,
                     fold kecil bisa punya fitur lebih sedikit dari k (misal k = 5000), dan SelectKBest biasa gagal.
- make_lsa         : TruncatedSVD + normalisasi L2 (LSA) untuk klastering dan similarity.
- split_bq1        : split stratified 80:20 yang dilakukan sebelum langkah apa pun yang belajar dari data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectorMixin, chi2
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from src import config

TFIDF_DEFAULT = {"ngram_range": (1, 2), "min_df": 3, "max_df": 0.9, "sublinear_tf": True}


def build_tfidf(**overrides) -> TfidfVectorizer:
    return TfidfVectorizer(**{**TFIDF_DEFAULT, **overrides})


class SafeSelectKBest(SelectorMixin, BaseEstimator):
    def __init__(self, k: int | str = "all", score_func=chi2):
        self.k = k
        self.score_func = score_func

    def fit(self, X, y):
        hasil = self.score_func(X, y)
        skor = hasil[0] if isinstance(hasil, tuple) else hasil
        self.scores_ = np.nan_to_num(np.asarray(skor, dtype=float), nan=0.0)
        self.n_features_in_ = X.shape[1]
        self.k_ = self.n_features_in_ if self.k == "all" else min(int(self.k), self.n_features_in_)
        return self

    def _get_support_mask(self):
        mask = np.zeros(self.n_features_in_, dtype=bool)
        if self.k_ > 0:
            mask[np.argsort(self.scores_, kind="stable")[::-1][: self.k_]] = True
        return mask


def make_lsa(n_components: int = 100, random_state: int = config.RANDOM_STATE) -> Pipeline:
    return Pipeline([("svd", TruncatedSVD(n_components=n_components, random_state=random_state)),
                     ("norm", Normalizer(copy=False))])


def svd_variance_table(X, components=(50, 75, 100), random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    n = min(max(components), min(X.shape) - 1)
    svd = TruncatedSVD(n_components=n, random_state=random_state).fit(X)
    kum = np.cumsum(svd.explained_variance_ratio_)
    return pd.DataFrame({"komponen": list(components),
                         "explained_variance_kumulatif": [float(kum[min(c, n) - 1]) for c in components]})


def split_bq1(df: pd.DataFrame) -> pd.Series:
    """'train' / 'test' per baris, stratified pada is_it, 80:20, random_state 42."""
    _, idx_test = train_test_split(df.index, test_size=config.TEST_SIZE, stratify=df[config.TARGET_COLUMN],
                                   random_state=config.RANDOM_STATE)
    return pd.Series(np.where(df.index.isin(idx_test), "test", "train"), index=df.index, name="split_bq1")
