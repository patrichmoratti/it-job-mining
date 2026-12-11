import numpy as np
import pytest
import pandas as pd

from src.cleaning import dedupe_jobs, dedupe_near, filter_short, flatten_jobs, missing_report

CODES = pd.DataFrame({
    "jenis": ["education", "education", "experience"],
    "kode": [200, 550, 200],
    "label_en": ["Graduated from high school", "Bachelor's degree graduate", "Entry level or junior, apprentice"],
    "label_id": ["SMA/SMK", "S1", "Entry/Junior"],
    "urutan": [1, 4, 2],
})
CODES_RANK_SMA = 1


def rawjob(i, function="Sales and Marketing", city="Bekasi", wfh=False, hybrid=False, sds=(), edu=550, exp=200):
    j = {"id": i, "name": f"job {i}", "slug": f"job-{i}", "description": "<p>Deskripsi</p>", "qualifications": "<ul><li>Q</li></ul>",
         "function": function, "tenure": "Full time", "education_level": edu, "work_experience": exp,
         "company_name": "PT A", "company": {"code": "pt-a"}, "company_info": {"description": "<p>Profil</p>"},
         "google_location": {"address_components": {"city": city, "region": "Jawa Barat", "country": "Indonesia"}} if city else None,
         "base_salary": 5_000_000, "maximum_salary": 7_000_000, "salary_shown": True, "salary_interval": "month",
         "is_hybrid": hybrid, "is_work_from_home": wfh, "is_open_to_fresh_grads": True,
         "activation_date": "2026-11-20T01:00:00+00:00"}
    if sds is not None:
        j["job_sds_skills"] = [{"sds_skill": {"name": n}} for n in sds]
    return j


def raw_df(jobs):
    df = pd.DataFrame(jobs)
    df["first_seen"] = pd.Timestamp("2026-11-30")
    df["last_seen"] = pd.Timestamp("2026-11-30")
    df["n_snapshot"] = 1
    return df


def test_flatten_label_location_scheme():
    df = flatten_jobs(raw_df([rawjob(1, function="IT and Software", city="South Jakarta", wfh=True),
                              rawjob(2, function="Data Analysis", city=None, hybrid=True)]), CODES)
    assert df.is_it.tolist() == [1, 0]
    assert df.kota_grup.tolist() == ["DKI Jakarta", "Tidak diketahui"]
    assert df.city.tolist()[0] == "South Jakarta"
    assert df.skema_kerja.tolist() == ["WFH", "Hybrid"]
    assert df.loc[0, "education_label"] == "S1" and df.loc[0, "education_rank"] > CODES_RANK_SMA
    assert df.loc[0, "experience_label"] == "Entry/Junior"
    assert df.loc[0, "company_code"] == "pt-a" and "Profil" in df.loc[0, "company_info_text"]


def test_flatten_unknown_code_is_lainnya():
    df = flatten_jobs(raw_df([rawjob(1, edu=999)]), CODES)
    assert df.loc[0, "education_label"] == "Lainnya" and np.isnan(df.loc[0, "education_rank"])


def test_sds_missing_key_is_empty_list():
    df = flatten_jobs(raw_df([rawjob(1, sds=None), rawjob(2, sds=["Python", "SQL"])]), CODES)
    assert list(df.loc[0, "sds_skills"]) == [] and list(df.loc[1, "sds_skills"]) == ["Python", "SQL"]


def test_dedupe_removes_reposts_case_and_space_insensitive():
    df = pd.DataFrame({"id": [1, 1, 2, 3], "text": ["A  b", "A b", "a b", "c"], "last_seen": pd.to_datetime(["2026-12-01"] * 4)})
    out, rep = dedupe_jobs(df, "text")
    assert len(out) == 2 and rep == {"n_awal": 4, "id_ganda": 1, "teks_ganda": 1, "n_akhir": 2}


def test_dedupe_keeps_latest_snapshot():
    df = pd.DataFrame({"id": [1, 2], "text": ["sama", "sama"], "last_seen": pd.to_datetime(["2026-12-01", "2026-12-05"])})
    out, _ = dedupe_jobs(df, "text")
    assert out.id.tolist() == [2]


def test_filter_short_boundary():
    out, n = filter_short(pd.DataFrame({"t": ["w " * 19, "w " * 20]}), "t")
    assert n == 1 and len(out) == 1


def test_missing_report_counts_empty_string_and_list():
    rep = missing_report(pd.DataFrame({"a": ["x", "", None], "b": [[], ["s"], ["t"]]})).set_index("kolom")
    assert rep.loc["a", "n_kosong"] == 2 and rep.loc["b", "n_kosong"] == 1


def test_dedupe_near_removes_city_variants_keeps_latest():
    basis = " ".join(f"kata{i}" for i in range(60))  # teks templat panjang, mirip lowongan nyata (~150 kata)
    df = pd.DataFrame({"id": [1, 2, 3, 4],
                       "text": [basis + " kota kudus", basis + " kota boyolali", "backend engineer python django api", basis + " kota medan"],
                       "last_seen": pd.to_datetime(["2026-12-01", "2026-12-03", "2026-12-01", "2026-12-02"])})
    out, n = dedupe_near(df, "text", threshold=0.9)
    assert n == 2 and sorted(out.id) == [2, 3]


def test_dedupe_near_keeps_distinct():
    df = pd.DataFrame({"id": [1, 2], "text": ["python sql data", "penjualan target pelanggan"],
                       "last_seen": pd.to_datetime(["2026-12-01"] * 2)})
    assert dedupe_near(df, "text")[1] == 0


def test_dedupe_near_uses_model_feature_space():
    # Template pendek yang hanya berbeda nama kota: di ruang TF-IDF model (min_df=3) nama kota hilang,
    # sehingga ketiganya identik bagi model dan harus dianggap repost.
    basis = "sales trainee academy memasarkan produk belajar orang tua siswa target bulanan komisi menarik pelatihan"
    df = pd.DataFrame({"id": [1, 2, 3, 4],
                       "text": [basis + " kudus", basis + " boyolali", basis + " medan", "backend engineer python django"],
                       "last_seen": pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-01"])})
    out, n = dedupe_near(df, "text", threshold=0.95)
    assert n == 2 and sorted(out.id) == [3, 4]


@pytest.mark.parametrize("kota, grup", [
    ("Jakarta Selatan", "DKI Jakarta"), ("Kota Jakarta Pusat", "DKI Jakarta"), ("South Jakarta", "DKI Jakarta"),
    ("South Tangerang", "Tangerang Selatan"), ("Tangerang Selatan", "Tangerang Selatan"),
    ("Kota Bandung", "Bandung"), ("Bandung", "Bandung"), ("Kabupaten Bogor", "Bogor"), (None, "Tidak diketahui"),
    ("Bekasi Regency", "Bekasi"), ("Batam City", "Batam"),
    # akhiran " Kota"/" Kabupaten" (format Indonesia di Kalibrr) digabung ke nama dasar yang sama
    ("Bandung Kota", "Bandung"), ("Malang Kota", "Malang"), ("Tangerang Kabupaten", "Tangerang"),
    ("Bogor Kabupaten", "Bogor"), ("Tangerang Kota", "Tangerang"),
    # nama yang memang diawali "Kota" tanpa spasi tidak terpotong
    ("West Kotawaringin", "Kotawaringin Barat"), ("Kotamobagu", "Kotamobagu"),
])
def test_kota_grup_normalizes_indonesian_and_english_names(kota, grup):
    from src.cleaning import kota_grup
    assert kota_grup(kota) == grup
