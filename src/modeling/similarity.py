"""BQ5: pencarian lowongan serupa (top-5) dengan cosine similarity.

Hasil pencarian dievaluasi secara
kuantitatif dengan Precision@5 (relevan = `function` sama) dan baseline acak (jumlah kuadrat proporsi kelas).

Indeks dibangun dari teks bersih (`text_clean`). Kueri boleh berupa teks mentah, termasuk HTML,
karena `query_text` menjalankan pra-proses yang sama.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from src import config
from src.features import build_tfidf, make_lsa
from src.preprocessing import preprocess


def build_index(texts, method: str = "tfidf", n_components: int = 100, **tfidf_overrides) -> dict:
    if method not in ("tfidf", "lsa"):
        raise ValueError(f"method tidak dikenal: {method}")
    tfidf = build_tfidf(**tfidf_overrides)
    X = tfidf.fit_transform(list(texts))
    lsa = None
    if method == "lsa":
        lsa = make_lsa(min(n_components, X.shape[1] - 1))
        M = lsa.fit_transform(X)
    else:
        M = normalize(X)
    return {"method": method, "tfidf": tfidf, "lsa": lsa, "matrix": M}


def _vektor(index: dict, bersih: list[str]):
    X = index["tfidf"].transform(bersih)
    return index["lsa"].transform(X) if index["lsa"] is not None else normalize(X)


def _skor(index: dict, v) -> np.ndarray:
    s = index["matrix"] @ v.T
    s = s.toarray() if hasattr(s, "toarray") else np.asarray(s)
    return s.ravel()


def _top(skor: np.ndarray, k: int, kecuali: int | None = None) -> list[tuple[int, float]]:
    skor = skor.astype(float).copy()
    if kecuali is not None:
        skor[kecuali] = -np.inf
    urut = np.argsort(-skor, kind="stable")[:k]
    return [(int(i), float(skor[i])) for i in urut]


def top_k_similar(index: dict, i: int, k: int = 5) -> list[tuple[int, float]]:
    M = index["matrix"]
    return _top(_skor(index, M[i:i + 1]), k, kecuali=i)


def query_text(index: dict, text: str, k: int = 5, stem: bool = False) -> list[tuple[int, float]]:
    """Teks kosong, HTML kosong, atau hanya stopword tidak punya isi untuk dicocokkan: kembalikan []."""
    bersih = preprocess(text, stem=stem)
    if not bersih:
        return []
    skor = _skor(index, _vektor(index, [bersih]))
    if not np.any(skor > 0):
        return []
    return _top(skor, k)


def _presisi_satu(index: dict, labels: np.ndarray, i: int, k: int) -> float:
    return float(np.mean([labels[j] == labels[i] for j, _ in top_k_similar(index, i, k)]))


def split_queries(n: int, n_resmi: int = 200, n_tuning: int = 200,
                  random_state: int = config.RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    """Kueri resmi = sampel yang sama dengan `precision_at_k(random_state=42)`; kueri tuning = sampel lain yang
    tidak beririsan, untuk memilih representasi tanpa menyentuh kueri resmi."""
    resmi = np.random.default_rng(random_state).choice(n, min(n_resmi, n), replace=False)
    sisa = np.setdiff1d(np.arange(n), resmi)
    tuning = np.random.default_rng(random_state + 1).choice(sisa, min(n_tuning, len(sisa)), replace=False)
    return resmi, tuning


def precision_at_k(index: dict, labels, sample_size: int = 200, k: int = 5,
                   random_state: int = config.RANDOM_STATE, queries=None) -> float:
    labels = np.asarray(labels)
    n = len(labels)
    kueri = queries if queries is not None else np.random.default_rng(random_state).choice(n, min(sample_size, n), replace=False)
    return float(np.mean([_presisi_satu(index, labels, int(i), k) for i in kueri]))


def random_baseline(labels) -> float:
    p = pd.Series(labels).value_counts(normalize=True)
    return float((p ** 2).sum())


def precision_by_label(index: dict, labels, k: int = 5) -> pd.DataFrame:
    labels = np.asarray(labels)
    nilai = pd.DataFrame({"label": labels, "p": [_presisi_satu(index, labels, i, k) for i in range(len(labels))]})
    out = nilai.groupby("label").agg(n=("p", "size"), p_at_k=("p", "mean")).reset_index()
    return out.sort_values("p_at_k", ascending=False).reset_index(drop=True)
