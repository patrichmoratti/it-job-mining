import pytest

from src.modeling.similarity import (build_index, precision_at_k, precision_by_label, query_text, random_baseline,
                                     top_k_similar)

TEXTS = ["python sql data"] * 3 + ["penjualan target pelanggan"] * 3
DOCS = [t + f" x{i}" for i, t in enumerate(TEXTS)]
LABELS = ["IT"] * 3 + ["S"] * 3


@pytest.mark.parametrize("method", ["tfidf", "lsa"])
def test_top_k_excludes_self_sorted(method):
    idx = build_index(DOCS, method, n_components=2, min_df=1)
    r = top_k_similar(idx, 0, k=2)
    assert 0 not in [i for i, _ in r] and r[0][1] >= r[1][1] and len(r) == 2


def test_precision_perfect_on_separable():
    idx = build_index(DOCS, "tfidf", min_df=1)
    assert precision_at_k(idx, LABELS, sample_size=6, k=2) == 1.0


def test_precision_sample_size_larger_than_data():
    idx = build_index(DOCS, "tfidf", min_df=1)
    assert precision_at_k(idx, LABELS, sample_size=200, k=2) == 1.0


def test_random_baseline():
    assert random_baseline(["a"] * 3 + ["b"]) == pytest.approx(0.75 ** 2 + 0.25 ** 2)


def test_query_text_accepts_html():
    idx = build_index(DOCS, "tfidf", min_df=1)
    assert query_text(idx, "<p>Python &amp; SQL</p>", k=1)[0][0] in {0, 1, 2}


def test_precision_by_label():
    t = precision_by_label(build_index(DOCS, "tfidf", min_df=1), LABELS, k=2)
    assert set(t.columns) >= {"label", "n", "p_at_k"} and (t.p_at_k == 1.0).all()


def test_precision_explicit_queries_and_split():
    from src.modeling.similarity import split_queries
    idx = build_index(DOCS, "tfidf", min_df=1)
    assert precision_at_k(idx, LABELS, k=2, queries=[0, 3]) == 1.0
    resmi, tuning = split_queries(6, n_resmi=2, n_tuning=3, random_state=42)
    assert len(resmi) == 2 and len(tuning) == 3 and not set(resmi) & set(tuning)


@pytest.mark.parametrize("teks", ["", "   ", "<p>&nbsp;</p>", "yang dan di"])
def test_query_text_empty_returns_nothing(teks):
    idx = build_index(DOCS, "tfidf", min_df=1)
    assert query_text(idx, teks, k=3) == []
