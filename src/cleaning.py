"""Tahap 3 CRISP-DM (Data Preparation), bagian tabel: JSON mentah -> tabel datar yang bersih.

- `flatten_jobs`  : meratakan lokasi, gaji, kode pendidikan/jenjang (via kalibrr_codes.csv), label `is_it`.
- `dedupe_jobs`   : membuang id ganda lalu repost (teks identik, id berbeda), menyimpan snapshot terbaru.
- `filter_short`  : membuang lowongan yang teksnya terlalu pendek untuk dianalisis.
- `missing_report`: laporan nilai kosong (string kosong dan list kosong ikut dihitung kosong).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from src import config
from src.preprocessing import strip_html

ARAH_EN = {"South": "Selatan", "North": "Utara", "West": "Barat", "East": "Timur", "Central": "Pusat"}


def kota_grup(city) -> str:
    """Satukan penulisan kota: Indonesia/Inggris, awalan/akhiran 'Kota'/'Kabupaten', dan 5 kota administratif Jakarta.

    Kalibrr mencampur "South Jakarta" dan "Jakarta Selatan", "South Tangerang" dan "Tangerang Selatan", juga
    "Kota Bandung", "Bandung Kota", "Bandung Regency", dan "Bandung Kabupaten". Kota dan kabupaten bernama sama
    digabung menjadi satu wilayah (nama dasar), karena sebagian besar data hanya menulis nama dasarnya ("Bandung")
    tanpa menyebut kota atau kabupaten.
    """
    if not isinstance(city, str) or not city.strip():
        return "Tidak diketahui"
    nama = re.sub(r"^(kota|kabupaten|kab\.)\s+", "", city.strip(), flags=re.I)
    nama = re.sub(r"\s+(regency|city|kota|kabupaten)$", "", nama, flags=re.I)
    kata = nama.split()
    if kata and kata[0] in ARAH_EN and len(kata) > 1:
        nama = " ".join(kata[1:] + [ARAH_EN[kata[0]]])
    if "jakarta" in nama.lower() or nama.lower() in {"kepulauan seribu", "thousand islands"}:
        return "DKI Jakarta"
    return nama

FLAT_COLUMNS = [
    "id", "name", "function", "is_it", "tenure", "education_code", "education_label", "education_rank",
    "experience_code", "experience_label", "experience_rank", "company_name", "company_code", "company_info_text",
    "city", "province", "kota_grup", "skema_kerja", "is_open_to_fresh_grads", "salary_min", "salary_max",
    "salary_interval", "salary_shown", "sds_skills", "description_html", "qualifications_html",
    "activation_date", "first_seen", "last_seen",
]


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _sds_names(x) -> list[str]:
    if not isinstance(x, (list, np.ndarray)):
        return []
    return [n for n in (_get(s, "sds_skill", "name") for s in x) if n]


def _kode(codes: pd.DataFrame, jenis: str) -> dict:
    sub = codes[codes.jenis == jenis]
    return {int(k): (lab, float(r)) for k, lab, r in zip(sub.kode, sub.label_id, sub.urutan)}


def _label(series: pd.Series, peta: dict) -> tuple[list, list]:
    labels, ranks = [], []
    for v in series:
        lab, rank = peta.get(int(v), ("Lainnya", np.nan)) if pd.notna(v) else ("Lainnya", np.nan)
        labels.append(lab)
        ranks.append(rank)
    return labels, ranks


def _skema(wfh, hybrid) -> str:
    if bool(wfh):
        return "WFH"
    if bool(hybrid):
        return "Hybrid"
    return "Onsite"


def flatten_jobs(raw: pd.DataFrame, codes: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame({"id": raw["id"].astype("int64"), "name": raw["name"], "function": raw["function"]})
    df["is_it"] = (raw["function"] == config.IT_FUNCTION_VALUE).astype("int8")
    df["tenure"] = raw.get("tenure")
    df["education_code"] = raw.get("education_level")
    df["education_label"], df["education_rank"] = _label(raw["education_level"], _kode(codes, "education"))
    df["experience_code"] = raw.get("work_experience")
    df["experience_label"], df["experience_rank"] = _label(raw["work_experience"], _kode(codes, "experience"))
    df["company_name"] = raw.get("company_name")
    df["company_code"] = [_get(c, "code") for c in raw.get("company", pd.Series([None] * len(raw)))]
    df["company_info_text"] = [strip_html(_get(c, "description")) for c in raw.get("company_info", pd.Series([None] * len(raw)))]
    loc = raw.get("google_location", pd.Series([None] * len(raw)))
    df["city"] = [_get(g, "address_components", "city") for g in loc]
    df["province"] = [_get(g, "address_components", "region") for g in loc]
    df["kota_grup"] = [kota_grup(c) for c in df["city"]]
    df["skema_kerja"] = [_skema(w, h) for w, h in zip(raw.get("is_work_from_home"), raw.get("is_hybrid"))]
    df["is_open_to_fresh_grads"] = raw.get("is_open_to_fresh_grads").fillna(False).astype(bool)
    df["salary_min"] = pd.to_numeric(raw.get("base_salary"), errors="coerce")
    df["salary_max"] = pd.to_numeric(raw.get("maximum_salary"), errors="coerce")
    df["salary_interval"] = raw.get("salary_interval")
    df["salary_shown"] = raw.get("salary_shown")
    sds = raw["job_sds_skills"] if "job_sds_skills" in raw else pd.Series([None] * len(raw))
    df["sds_skills"] = [_sds_names(x) for x in sds]
    df["description_html"] = raw["description"].fillna("")
    df["qualifications_html"] = raw["qualifications"].fillna("")
    df["activation_date"] = pd.to_datetime(raw.get("activation_date"), utc=True, errors="coerce")
    df["first_seen"] = raw.get("first_seen")
    df["last_seen"] = raw.get("last_seen")
    return df[FLAT_COLUMNS].reset_index(drop=True)


def _norm_teks(s: pd.Series) -> pd.Series:
    return s.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def dedupe_jobs(df: pd.DataFrame, text_col: str) -> tuple[pd.DataFrame, dict]:
    """Buang id ganda lalu teks identik (repost), menyimpan baris dengan `last_seen` terbaru."""
    n_awal = len(df)
    urut = df.sort_values("last_seen", kind="stable")
    tanpa_id = urut.drop_duplicates("id", keep="last")
    kunci = _norm_teks(tanpa_id[text_col])
    hasil = tanpa_id[~kunci.duplicated(keep="last")]
    hasil = hasil.sort_index()
    laporan = {"n_awal": n_awal, "id_ganda": n_awal - len(tanpa_id), "teks_ganda": len(tanpa_id) - len(hasil),
               "n_akhir": len(hasil)}
    return hasil.reset_index(drop=True), laporan


def dedupe_near(df: pd.DataFrame, text_col: str, threshold: float = 0.95) -> tuple[pd.DataFrame, int]:
    """Buang repost yang hampir identik (misal hanya beda nama kota): cosine TF-IDF >= threshold.

    Kemiripan diukur di ruang fitur yang sama dengan model (`features.build_tfidf`: unigram + bigram,
    min_df 3). Nama kota yang hanya muncul sekali tidak masuk ruang fitur itu, sehingga lowongan templat
    yang hanya beda kota memang identik bagi model dan harus dibuang agar tidak bocor lintas split.

    Serakah: lowongan diurutkan dari `last_seen` terbaru; sebuah lowongan dipertahankan bila kemiripannya
    dengan semua lowongan yang sudah dipertahankan < threshold.
    """
    from src.features import build_tfidf

    if len(df) < 2:
        return df.reset_index(drop=True), 0
    urut = df.sort_values("last_seen", ascending=False, kind="stable")
    try:
        X = build_tfidf(min_df=min(3, len(df))).fit_transform(urut[text_col].fillna(""))
    except ValueError:      # tidak ada kata yang dipakai bersama: tidak ada yang mirip
        return df.reset_index(drop=True), 0
    S = (X @ X.T).toarray()
    simpan: list[int] = []
    for i in range(len(urut)):
        if not simpan or S[i, simpan].max() < threshold:
            simpan.append(i)
    hasil = urut.iloc[simpan].sort_index()
    return hasil.reset_index(drop=True), len(df) - len(hasil)


def filter_short(df: pd.DataFrame, text_col: str, min_words: int = config.MIN_WORDS) -> tuple[pd.DataFrame, int]:
    n_kata = df[text_col].fillna("").str.split().str.len()
    keep = n_kata >= min_words
    return df[keep].reset_index(drop=True), int((~keep).sum())


def _kosong(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    if isinstance(v, str):
        return not v.strip()
    if isinstance(v, (list, tuple, np.ndarray)):
        return len(v) == 0
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = [(c, int(df[c].map(_kosong).sum())) for c in df.columns]
    rep = pd.DataFrame(rows, columns=["kolom", "n_kosong"])
    rep["persen"] = rep.n_kosong / max(len(df), 1) * 100
    return rep.sort_values("n_kosong", ascending=False).reset_index(drop=True)
