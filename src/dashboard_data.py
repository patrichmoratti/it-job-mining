"""Lapisan data untuk dashboard Streamlit (app/streamlit_app.py).

Dashboard hanya MEMUAT artefak yang sudah disimpan notebook; tidak ada pelatihan ulang saat dashboard dipakai.
Lokasi artefak bisa ditimpa lewat env (dibaca saat fungsi dipanggil, bukan saat import) sehingga
tes AppTest dapat mengarahkan dashboard ke artefak kecil:

    JMM_MODELS_DIR, JMM_PROCESSED_DIR, JMM_INTERIM_DIR, JMM_METRICS_DIR
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.cleaning import flatten_jobs
from src.modeling.similarity import query_text, top_k_similar


class MissingArtifactError(FileNotFoundError):
    """Artefak yang dibutuhkan dashboard belum dibuat."""


# (kunci, folder, nama berkas, notebook pembuat) — diperiksa berurutan
ARTEFAK = [
    ("clf", "models", "clf_it.joblib", "05a_modeling_klasifikasi"),
    ("cluster", "models", "cluster_it.joblib", "05b_modeling_klastering"),
    ("sim", "models", "similarity.joblib", "05d_modeling_similarity"),
    ("jobs", "processed", "jobs_clean.parquet", "04_data_preparation"),
    ("clusters", "processed", "it_clusters.parquet", "05b_modeling_klastering"),
    ("rules_all", "processed", "rules_all.parquet", "05c_modeling_asosiasi"),
    ("rules_it", "processed", "rules_it.parquet", "05c_modeling_asosiasi"),
    ("market", "interim", "jobs_merged.parquet", "02_data_collection"),
]
METRIK = ("bq1", "bq2", "bq3", "bq4", "bq5")


def resolve_dirs() -> dict[str, str]:
    return {
        "models": os.getenv("JMM_MODELS_DIR", str(config.ROOT_DIR / "models")),
        "processed": os.getenv("JMM_PROCESSED_DIR", str(config.DATA_DIR / "processed")),
        "interim": os.getenv("JMM_INTERIM_DIR", str(config.INTERIM_DIR)),
        "metrics": os.getenv("JMM_METRICS_DIR", str(config.METRICS_DIR)),
    }


def load_artifacts(models_dir: str | None = None, processed_dir: str | None = None,
                   interim_dir: str | None = None, metrics_dir: str | None = None) -> dict:
    d = resolve_dirs()
    folder = {"models": Path(models_dir or d["models"]), "processed": Path(processed_dir or d["processed"]),
              "interim": Path(interim_dir or d["interim"]), "metrics": Path(metrics_dir or d["metrics"])}
    art: dict = {}
    for kunci, f, nama, notebook in ARTEFAK:
        path = folder[f] / nama
        if not path.exists():
            raise MissingArtifactError(f"Berkas {f}/{nama} belum ada. Jalankan notebooks/{notebook}.ipynb terlebih dahulu.")
        art[kunci] = joblib.load(path) if nama.endswith(".joblib") else pd.read_parquet(path)
    art["metrics"] = {}
    for m in METRIK:
        path = folder["metrics"] / f"{m}.json"
        if not path.exists():
            raise MissingArtifactError(f"Berkas metrics/{m}.json belum ada. Jalankan notebook 03 dan 05a sampai 05d.")
        art["metrics"][m] = json.loads(path.read_text(encoding="utf-8"))
    art["market"] = flatten_jobs(art["market"], pd.read_csv(config.CODES_PATH))
    art["jobs"] = art["jobs"].reset_index(drop=True)
    return art


def filter_rules(rules: pd.DataFrame, skill: str | None) -> pd.DataFrame:
    """Rule yang memuat `skill` di anteseden atau konsekuen; None = semua rule."""
    if not skill:
        return rules
    mask = rules.antecedents.map(lambda a: skill in list(a)) | rules.consequents.map(lambda c: skill in list(c))
    return rules[mask.to_numpy(dtype=bool)]


def market_tables(market: pd.DataFrame, min_n: int = 20) -> dict:
    """Tabel ringkasan pasar kerja (BQ4) untuk halaman Ringkasan."""
    n = len(market)
    fungsi = market.function.value_counts()
    kota = market.groupby("kota_grup").agg(n=("id", "size"), it=("is_it", "sum"))
    kota["persen_it"] = kota.it / kota.n * 100
    kota = kota.sort_values("n", ascending=False).head(10)
    besar = fungsi[fungsi >= min(min_n, fungsi.max())].index
    sub = market[market.function.isin(besar)]
    fresh = (sub.groupby("function").is_open_to_fresh_grads.mean() * 100).sort_values(ascending=False).rename("persen")
    skema = pd.crosstab(sub.function, sub.skema_kerja, normalize="index").mul(100)
    skema = skema.reindex(columns=["Onsite", "Hybrid", "WFH"], fill_value=0.0).sort_values("Onsite")
    it = market[market.is_it == 1]
    ringkas = {
        "n_lowongan": n, "n_it": int(market.is_it.sum()), "persen_it": market.is_it.mean() * 100,
        "n_perusahaan": int(market.company_name.nunique()), "n_kota": int(market.kota_grup.nunique()),
        "persen_fresh": market.is_open_to_fresh_grads.mean() * 100,
        "persen_fresh_it": it.is_open_to_fresh_grads.mean() * 100 if len(it) else 0.0,
        "persen_fleksibel_it": it.skema_kerja.isin(["Hybrid", "WFH"]).mean() * 100 if len(it) else 0.0,
        "persen_it_jakarta": (it.kota_grup == "DKI Jakarta").mean() * 100 if len(it) else 0.0,
        "perusahaan_teratas": market.company_name.value_counts().index[0] if n else "",
        "persen_perusahaan_teratas": market.company_name.value_counts().iloc[0] / n * 100 if n else 0.0,
        "tanggal_data": str(pd.to_datetime(market.last_seen).max().date()) if n else "",
    }
    return {"fungsi": fungsi, "kota": kota, "fresh": fresh, "skema": skema, "ringkas": ringkas}


SENIOR = ("Associate/Supervisor", "Mid-Senior/Manager", "Direktur/Eksekutif")


def it_vs_pasar(market: pd.DataFrame) -> dict:
    """Persentase lowongan IT vs semua lowongan untuk beberapa ciri: {ciri: (persen_it, persen_pasar)}."""
    it = market[market.is_it == 1]

    def pasangan(f) -> tuple[float, float]:
        return (float(f(it).mean() * 100) if len(it) else 0.0, float(f(market).mean() * 100) if len(market) else 0.0)

    return {
        "jakarta": pasangan(lambda d: d.kota_grup == "DKI Jakarta"),
        "fleksibel": pasangan(lambda d: d.skema_kerja.isin(["Hybrid", "WFH"])),
        "fresh": pasangan(lambda d: d.is_open_to_fresh_grads.astype(bool)),
        "senior": pasangan(lambda d: d.experience_label.isin(SENIOR)),
        "s1_it": float((it.education_label == "S1").mean() * 100) if len(it) else 0.0,
    }


def role_examples(jobs: pd.DataFrame, clusters: pd.DataFrame, role: str, n: int = 6) -> pd.DataFrame:
    ids = clusters.loc[clusters.cluster_name == role, "id"]
    sub = jobs[jobs.id.isin(ids)]
    kolom = ["id", "name", "company_name", "education_label", "experience_label", "kota_grup", "skema_kerja"]
    return sub.sample(min(n, len(sub)), random_state=config.RANDOM_STATE)[kolom] if len(sub) else sub[kolom]


def similar_jobs(art: dict, job_id: int | None = None, text: str | None = None, k: int = 5) -> pd.DataFrame:
    """5 lowongan termirip untuk lowongan yang ada (job_id) atau teks bebas."""
    jobs, sim = art["jobs"], art["sim"]
    posisi = {int(i): p for p, i in enumerate(sim["ids"])}
    if job_id is not None:
        hasil = top_k_similar(sim["index"], posisi[int(job_id)], k)
    else:
        hasil = query_text(sim["index"], text or "", k)
    kolom = ["id", "name", "company_name", "function", "kota_grup", "skema_kerja"]
    if not hasil:
        return pd.DataFrame(columns=kolom + ["skor"])
    baris = jobs.set_index("id").loc[[int(sim["ids"][i]) for i, _ in hasil]].reset_index()
    baris["skor"] = np.array([s for _, s in hasil])
    return baris[kolom + ["skor"]].reset_index(drop=True)
