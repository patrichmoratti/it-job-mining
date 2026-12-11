"""BQ2: klastering lowongan IT and Software berdasarkan kebutuhan skill-nya.

Dua representasi dibandingkan:
    A. LSA   : TF-IDF teks -> TruncatedSVD -> normalisasi L2 (pendekatan umum untuk teks).
    B. Skill : one-hot skill dari kamus -> normalisasi L2 (langsung bisa ditafsirkan sebagai peran).

K dipilih dengan empat bukti sekaligus, bukan dari silhouette saja (pada data teks silhouette wajar sangat rendah):
elbow (inertia), silhouette, stabilitas antar seed (ARI pada subsampel 80%), dan ukuran klaster minimal.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

from src import config
from src.features import build_tfidf, make_lsa


def represent_lsa(texts, n_components: int = 100, **tfidf_overrides) -> tuple[np.ndarray, dict]:
    tfidf = build_tfidf(**tfidf_overrides)
    lsa = make_lsa(n_components)
    Z = lsa.fit_transform(tfidf.fit_transform(texts))
    return Z, {"tfidf": tfidf, "lsa": lsa}


def represent_skills(df: pd.DataFrame, drop: frozenset = frozenset(),
                     skill_col: str = "skills") -> tuple[np.ndarray, pd.Index, list[str]]:
    """One-hot skill (tanpa skill di `drop`) yang dinormalisasi L2. Baris tanpa skill tersisa dikeluarkan."""
    daftar = df[skill_col].map(lambda s: [x for x in s if x not in drop])
    kolom = sorted({s for skill in daftar for s in skill})
    pos = {s: i for i, s in enumerate(kolom)}
    M = np.zeros((len(df), len(kolom)))
    for r, skill in enumerate(daftar):
        for s in skill:
            M[r, pos[s]] = 1
    ada = M.sum(axis=1) > 0
    return normalize(M[ada]), df.index[ada], kolom


def _kmeans(k: int, seed: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=seed)


def stability_ari(X, k: int, seeds=(0, 1, 2, 3, 4), sample_frac: float = 0.8) -> float:
    """Rata-rata ARI berpasangan antar 5 seed; tiap seed memakai subsampel 80% yang berbeda.

    ARI dihitung pada titik yang ada di kedua subsampel. Dengan n_init=10 saja, seed berbeda hampir selalu
    memberi hasil sama, sehingga subsampel diperlukan agar uji stabilitas bermakna.
    """
    n = X.shape[0]
    label = {}
    for s in seeds:
        idx = np.sort(np.random.default_rng(s).choice(n, int(n * sample_frac), replace=False))
        label[s] = pd.Series(_kmeans(k, s).fit_predict(X[idx]), index=idx)
    nilai = []
    for a, b in combinations(seeds, 2):
        sama = label[a].index.intersection(label[b].index)
        nilai.append(adjusted_rand_score(label[a][sama], label[b][sama]))
    return float(np.mean(nilai))


def evaluate_k_range(X, k_values=range(2, 11), seeds=(0, 1, 2, 3, 4)) -> pd.DataFrame:
    rows = []
    for k in k_values:
        km = _kmeans(k, config.RANDOM_STATE).fit(X)
        ukuran = np.bincount(km.labels_, minlength=k) / X.shape[0]
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_),
                     "min_share": ukuran.min(), "ari": stability_ari(X, k, seeds)})
    return pd.DataFrame(rows)


def choose_k(table: pd.DataFrame, min_share: float = 0.05, min_ari: float = 0.70) -> tuple[int, str]:
    lolos = table[(table.min_share >= min_share) & (table.ari >= min_ari)]
    if len(lolos):
        terbaik = lolos.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0]
        return int(terbaik.k), (f"silhouette tertinggi ({terbaik.silhouette:.3f}) di antara {len(lolos)} K yang "
                                f"memenuhi klaster >= {min_share:.0%} dan ARI >= {min_ari}")
    terbaik = table.sort_values(["ari", "k"], ascending=[False, True]).iloc[0]
    return int(terbaik.k), "tidak ada K yang memenuhi semua syarat; dipilih ARI tertinggi"


def distinctive_skills(onehot: pd.DataFrame, labels, min_prev: float = 0.20, min_ratio: float = 1.5,
                       top: int = 10) -> dict[int, list[tuple[str, float, float]]]:
    """Skill pembeda: prevalensi di klaster >= min_prev DAN >= min_ratio kali prevalensi di klaster lain."""
    labels = np.asarray(labels)
    hasil = {}
    for c in np.unique(labels):
        di = onehot[labels == c].mean()
        luar = onehot[labels != c].mean()
        rasio = di / luar.clip(lower=1e-3)
        ok = (di >= min_prev) & (rasio >= min_ratio)
        urut = rasio[ok].sort_values(ascending=False).head(top)
        hasil[int(c)] = [(s, float(di[s]), float(urut[s])) for s in urut.index]
    return hasil


def top_terms_lsa(kmeans: KMeans, artefak: dict, n: int = 10) -> dict[int, list[str]]:
    """Centroid di ruang LSA diproyeksikan balik ke ruang TF-IDF lewat komponen SVD."""
    svd = artefak["lsa"].named_steps["svd"]
    nama = artefak["tfidf"].get_feature_names_out()
    balik = kmeans.cluster_centers_ @ svd.components_
    return {int(c): list(nama[np.argsort(balik[c])[::-1][:n]]) for c in range(balik.shape[0])}


def cluster_profile(df: pd.DataFrame, labels) -> pd.DataFrame:
    d = df.assign(klaster=np.asarray(labels))
    p = d.groupby("klaster").agg(
        n=("klaster", "size"),
        pct_fresh=("is_open_to_fresh_grads", lambda s: s.mean() * 100),
        edu_dominan=("education_label", lambda s: s.mode().iloc[0] if len(s.mode()) else None),
        pct_wfh_hybrid=("skema_kerja", lambda s: s.isin(["WFH", "Hybrid"]).mean() * 100),
    )
    p.insert(1, "persen", p.n / len(d) * 100)
    return p
