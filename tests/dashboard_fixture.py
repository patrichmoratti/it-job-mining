"""Membangun artefak dashboard kecil (60 lowongan sintetis) memakai modul src asli.

Dipakai tes dashboard agar tidak bergantung pada data crawling atau model berukuran penuh.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src import config
from src.cleaning import flatten_jobs
from src.modeling.associate import encode, mine_rules
from src.modeling.classify import build_bundle, build_pipeline
from src.modeling.cluster import cluster_profile, distinctive_skills, represent_skills
from src.modeling.similarity import build_index
from src.preprocessing import preprocess
from src.skills import extract_skills, load_dictionary, skill_text, to_transactions

IT_TEKS = ["Mengembangkan backend API dengan Python, Django, SQL dan PostgreSQL. Menguasai Git, Docker dan CI/CD.",
           "Membangun frontend React dan JavaScript, HTML, CSS. Paham REST API, Git, dan agile scrum.",
           "Mengelola jaringan komputer, Linux server, IT support, troubleshooting hardware dan cyber security."]
NON_TEKS = ["Mencapai target penjualan, menjaga hubungan dengan pelanggan, negosiasi, presentasi produk ke toko.",
            "Mengajar siswa sekolah dasar, menyusun materi belajar, komunikasi baik dengan orang tua siswa."]


def _raw_job(i: int, it: bool) -> dict:
    teks = (IT_TEKS if it else NON_TEKS)[i % (3 if it else 2)]
    return {
        "id": 1000 + i, "name": f"{'Developer' if it else 'Sales'} {i}", "slug": f"job-{i}",
        "description": f"<p>{teks} Lowongan nomor {i} untuk tim kami.</p>",
        "qualifications": "<ul><li>Pendidikan minimal S1, pengalaman 1 tahun, komunikasi baik, kerja tim.</li></ul>",
        "function": "IT and Software" if it else "Sales and Marketing", "tenure": "Full time",
        "education_level": 550, "work_experience": 200, "company_name": f"PT Contoh {i % 4}",
        "company": {"code": f"pt-contoh-{i % 4}"}, "company_info": {"description": "Perusahaan contoh."},
        "google_location": {"address_components": {"city": ["South Jakarta", "Central Jakarta", "Bandung", "Surabaya"][i % 4],
                                                   "region": "Jawa", "country": "Indonesia"}},
        "base_salary": None, "maximum_salary": None, "salary_shown": False, "salary_interval": None,
        "is_hybrid": i % 5 == 0, "is_work_from_home": i % 7 == 0, "is_open_to_fresh_grads": i % 3 == 0,
        "job_sds_skills": [], "activation_date": "2026-11-20T01:00:00+00:00",
    }


def build_tiny_artifacts(root: Path) -> dict[str, str]:
    dirs = {k: root / k for k in ("models", "processed", "interim", "metrics")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    raw = pd.DataFrame([_raw_job(i, it=i < 30) for i in range(60)])
    raw["first_seen"] = raw["last_seen"] = pd.Timestamp("2026-11-30")
    raw["n_snapshot"] = 1
    raw.to_parquet(dirs["interim"] / "jobs_merged.parquet", index=False)

    jobs = flatten_jobs(raw, pd.read_csv(config.CODES_PATH))
    jobs["text_raw"] = jobs.apply(skill_text, axis=1)
    jobs["text_clean"] = jobs.text_raw.map(preprocess)
    pola = load_dictionary()
    jobs["skills"] = [sorted(extract_skills(t, pola)) for t in jobs.text_raw]
    jobs["n_skills"] = jobs.skills.map(len)
    jobs["n_words"] = jobs.text_raw.str.split().str.len()
    jobs["split_bq1"] = np.where(jobs.index % 5 == 0, "test", "train")
    jobs.drop(columns=["description_html", "qualifications_html"]).to_parquet(dirs["processed"] / "jobs_clean.parquet", index=False)

    model = build_pipeline("lr", k="all").fit(jobs.text_clean, jobs.is_it)
    joblib.dump(build_bundle(model, model, 0.5, False, {"model": "Logistic Regression"}), dirs["models"] / "clf_it.joblib")

    it = jobs[jobs.is_it == 1].reset_index(drop=True)
    X, idx, kolom = represent_skills(it)
    km = KMeans(3, n_init=10, random_state=0).fit(X)
    nama = {0: "Analis Bisnis, QA & Manajemen Proyek", 1: "Software Developer", 2: "Infrastruktur, Jaringan & Keamanan"}
    sub = it.loc[idx].reset_index(drop=True)
    oh = pd.DataFrame([[int(s in skill) for s in kolom] for skill in sub.skills], columns=kolom)
    pembeda = distinctive_skills(oh, km.labels_, min_prev=0.1, min_ratio=1.1)
    profil = cluster_profile(sub, km.labels_).rename(index=nama)
    profil["rata2_skill_teknis"] = [oh[km.labels_ == c].sum(axis=1).mean() for c in sorted(nama)]
    joblib.dump({"k": 3, "model": km, "kolom_skill": kolom, "skill_non_teknis": [], "nama": nama,
                 "skill_pembeda": pembeda, "profil": profil}, dirs["models"] / "cluster_it.joblib")
    it["cluster"] = -1
    it.loc[idx, "cluster"] = km.labels_
    it["cluster_name"] = it.cluster.map(nama).fillna("Tanpa skill teknis")
    it["x2d"], it["y2d"] = np.linspace(0, 1, len(it)), np.linspace(1, 0, len(it))
    it[["id", "cluster", "cluster_name", "x2d", "y2d"]].to_parquet(dirs["processed"] / "it_clusters.parquet", index=False)

    for nama_rules, d in (("all", jobs), ("it", it)):
        tx, _ = to_transactions(d)
        mine_rules(encode(tx), 0.1, 0.5, min_lift=1.0).to_parquet(dirs["processed"] / f"rules_{nama_rules}.parquet", index=False)

    idx_sim = build_index(jobs.text_clean, "tfidf", min_df=1)
    joblib.dump({"index": idx_sim, "metode": "TF-IDF unigram", "ids": jobs.id.tolist(), "p_at_5": 0.7},
                dirs["models"] / "similarity.joblib")

    metrik = {
        "bq1": {"f1_it_test": 0.9, "precision_it": 0.95, "recall_it": 0.85, "pr_auc": 0.95, "threshold": 0.5,
                "model": "Logistic Regression", "n_uji": 12},
        "bq2": {"k": 3, "ari": 0.7, "silhouette": 0.1, "min_share": 0.3},
        "bq3": {"n_rules_all": 5, "n_rules_it": 5, "lift_max_it": 3.0, "min_support_it": 0.1, "min_confidence": 0.5},
        "bq4": {"n_lowongan": 60, "n_it": 30, "persen_it": 50.0},
        "bq5": {"p_at_5": 0.7, "p_at_5_it": 0.9, "baseline_acak": 0.5, "metode": "TF-IDF unigram"},
    }
    for k, v in metrik.items():
        (dirs["metrics"] / f"{k}.json").write_text(json.dumps(v), encoding="utf-8")
    return {k: str(v) for k, v in dirs.items()}
