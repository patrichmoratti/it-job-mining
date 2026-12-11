import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

from src.modeling.cluster import (choose_k, cluster_profile, distinctive_skills, evaluate_k_range, represent_lsa,
                                  represent_skills, stability_ari, top_terms_lsa)


def test_choose_k_respects_constraints():
    t = pd.DataFrame({"k": [2, 3, 4], "silhouette": [.10, .30, .25], "min_share": [.4, .03, .10], "ari": [.9, .9, .8]})
    assert choose_k(t)[0] == 4


def test_choose_k_tie_prefers_smaller():
    t = pd.DataFrame({"k": [3, 5], "silhouette": [.2, .2], "min_share": [.1, .1], "ari": [.9, .9]})
    assert choose_k(t)[0] == 3


def test_choose_k_fallback():
    t = pd.DataFrame({"k": [2, 3], "silhouette": [.1, .2], "min_share": [.01, .01], "ari": [.5, .6]})
    k, alasan = choose_k(t)
    assert k == 3 and "tidak ada" in alasan


def test_stability_high_on_separated_blobs():
    X, _ = make_blobs(300, centers=3, random_state=0)
    assert stability_ari(X, 3) > 0.95


def test_evaluate_k_range_columns():
    X, _ = make_blobs(120, centers=3, cluster_std=0.5, random_state=0)
    t = evaluate_k_range(X, k_values=[2, 3], seeds=(0, 1))
    assert t.columns.tolist() == ["k", "inertia", "silhouette", "min_share", "ari"] and t.loc[t.k == 3, "silhouette"].item() > 0.5


def test_represent_skills_drops_empty_and_filters():
    df = pd.DataFrame({"skills": [["python"], [], ["sql", "python", "komunikasi"], ["komunikasi"]]})
    X, idx, kolom = represent_skills(df, drop=frozenset({"komunikasi"}))
    assert list(idx) == [0, 2] and kolom == ["python", "sql"] and np.allclose(np.linalg.norm(X, axis=1), 1)


def test_distinctive_skills():
    oh = pd.DataFrame({"python": [1, 1, 0, 0], "excel": [0, 0, 1, 1], "komunikasi": [1, 1, 1, 1]})
    d = distinctive_skills(oh, np.array([0, 0, 1, 1]), top=3)
    assert [s for s, _, _ in d[0]] == ["python"] and [s for s, _, _ in d[1]] == ["excel"]


def test_represent_lsa_and_top_terms():
    texts = ["python sql data api"] * 6 + ["penjualan target pelanggan toko"] * 6
    Z, art = represent_lsa(texts, n_components=2, min_df=1)
    km = KMeans(2, n_init=10, random_state=0).fit(Z)
    terms = top_terms_lsa(km, art, n=2)
    semua = {t for v in terms.values() for t in v}
    assert {"python", "penjualan"} & semua and Z.shape == (12, 2)


def test_cluster_profile():
    df = pd.DataFrame({"is_open_to_fresh_grads": [True, False, True], "education_label": ["S1", "S1", "D3"],
                       "skema_kerja": ["WFH", "Onsite", "Hybrid"]})
    p = cluster_profile(df, np.array([0, 0, 1]))
    assert p.loc[0, "n"] == 2 and p.loc[0, "pct_fresh"] == 50 and p.loc[1, "edu_dominan"] == "D3" and p.loc[1, "pct_wfh_hybrid"] == 100
