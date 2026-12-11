import pandas as pd
import pytest

from src import config
from src.lokasi import KOORDINAT, per_provinsi, provinsi_baku, titik_kota


def test_titik_kota_aggregates_by_coordinate():
    jobs = pd.DataFrame({"id": [1, 2, 3, 4, 5], "kota_grup": ["DKI Jakarta"] * 3 + ["Bekasi", "Bekasi"],
                         "is_it": [1, 0, 1, 1, 0]})
    t = titik_kota(jobs)
    assert list(t.columns) == ["kota", "lat", "lon", "n", "it"]
    assert t.iloc[0].kota == "DKI Jakarta" and t.iloc[0].n == 3 and t.iloc[0].it == 2
    bekasi = t[t.kota == "Bekasi"].iloc[0]
    assert bekasi.n == 2 and bekasi.it == 1 and len(t) == 2


def test_coordinate_table_uses_base_names_only():
    # kota_grup menyatukan "X Kota"/"X Kabupaten" ke nama dasar; kunci bersufiks itu tidak pernah terpakai
    assert not [k for k in KOORDINAT if k.endswith((" Kota", " Kabupaten"))]


def test_titik_kota_skips_unknown_city():
    jobs = pd.DataFrame({"id": [1, 2], "kota_grup": ["DKI Jakarta", "Kota Fiksi"], "is_it": [1, 1]})
    assert titik_kota(jobs).n.sum() == 1


def test_coordinates_inside_indonesia():
    for kota, (lat, lon) in KOORDINAT.items():
        assert -11.5 < lat < 6.5 and 94.5 < lon < 141.5, kota


@pytest.mark.skipif(not (config.DATA_DIR / "processed" / "jobs_clean.parquet").exists(), reason="data terproses belum ada")
def test_every_processed_city_has_coordinates():
    kota = set(pd.read_parquet(config.DATA_DIR / "processed" / "jobs_clean.parquet").kota_grup)
    assert kota <= set(KOORDINAT), sorted(kota - set(KOORDINAT))


@pytest.mark.parametrize("mentah,baku", [
    ("West Java (Jawa Barat)", "Jawa Barat"), ("Jawa Barat", "Jawa Barat"), ("West Java", "Jawa Barat"),
    ("Daerah Khusus Ibukota Jakarta", "DKI Jakarta"), ("Jakarta", "DKI Jakarta"), ("DKI Jakarta", "DKI Jakarta"),
    ("Daerah Istimewa Yogyakarta", "DI Yogyakarta"), ("North Sumatra (Sumatra Utara)", "Sumatera Utara"),
    ("Sumatera Selatan", "Sumatera Selatan"), ("Kalimantan Utara", "Kalimantan Utara"), (None, None), ("Atlantis", None),
])
def test_provinsi_baku(mentah, baku):
    assert provinsi_baku(mentah) == baku


def test_per_provinsi_counts_and_iso():
    jobs = pd.DataFrame({"id": range(5), "province": ["DKI Jakarta", "Jakarta", "Banten", "West Java", "Atlantis"],
                         "is_it": [1, 0, 1, 0, 1]})
    t = per_provinsi(jobs).set_index("provinsi")
    assert t.loc["DKI Jakarta", "n"] == 2 and t.loc["DKI Jakarta", "it"] == 1 and t.loc["DKI Jakarta", "iso"] == "ID-JK"
    assert t.loc["DKI Jakarta", "persen_it"] == 50.0 and t.loc["Banten", "persen_it"] == 100.0
    assert t.n.sum() == 4


@pytest.mark.skipif(not (config.DATA_DIR / "processed" / "jobs_clean.parquet").exists(), reason="data terproses belum ada")
def test_every_processed_province_recognised():
    prov = pd.read_parquet(config.DATA_DIR / "processed" / "jobs_clean.parquet").province.dropna().unique()
    assert [p for p in prov if provinsi_baku(p) is None] == []
