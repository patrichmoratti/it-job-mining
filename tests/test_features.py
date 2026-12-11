import numpy as np
import pandas as pd
from scipy import sparse

from src.features import SafeSelectKBest, build_tfidf, make_lsa, split_bq1, svd_variance_table


def test_safe_selectkbest_clips_k():
    X = np.abs(np.random.default_rng(0).random((20, 7)))
    y = np.array([0, 1] * 10)
    assert SafeSelectKBest(k=5000).fit(X, y).transform(X).shape[1] == 7
    assert SafeSelectKBest(k=3).fit(X, y).transform(X).shape[1] == 3
    assert SafeSelectKBest(k="all").fit(X, y).transform(X).shape[1] == 7


def test_safe_selectkbest_picks_informative_feature():
    rng = np.random.default_rng(1)
    y = np.array([0, 1] * 30)
    X = np.c_[rng.random((60, 4)), y * 5.0]
    sel = SafeSelectKBest(k=1).fit(sparse.csr_matrix(X), y)
    assert sel.get_support().tolist() == [False, False, False, False, True]


def test_build_tfidf_defaults_and_override():
    v = build_tfidf()
    assert (v.ngram_range, v.min_df, v.max_df, v.sublinear_tf) == ((1, 2), 3, 0.9, True)
    assert build_tfidf(min_df=1).min_df == 1


def test_lsa_rows_unit_norm():
    Z = make_lsa(5).fit_transform(np.random.default_rng(0).random((30, 40)))
    assert Z.shape == (30, 5) and np.allclose(np.linalg.norm(Z, axis=1), 1)


def test_svd_variance_table_monotonic():
    t = svd_variance_table(np.random.default_rng(0).random((40, 30)), components=(5, 10, 20))
    assert t.komponen.tolist() == [5, 10, 20] and t.explained_variance_kumulatif.is_monotonic_increasing


def test_split_stratified_reproducible():
    df = pd.DataFrame({"is_it": [1] * 20 + [0] * 80})
    s1, s2 = split_bq1(df), split_bq1(df)
    assert s1.equals(s2) and (s1 == "test").sum() == 20 and df.is_it[s1 == "test"].sum() == 4
    assert set(s1.unique()) == {"train", "test"} and s1.index.equals(df.index)
