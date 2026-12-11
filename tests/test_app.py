"""Tes asap dashboard Streamlit dengan AppTest, memakai artefak kecil dari tests/dashboard_fixture.py."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tests.dashboard_fixture import build_tiny_artifacts

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
PAGES = ["Ringkasan", "Cek Lowongan IT", "Peta Peran IT", "Paket Skill", "Lowongan Mirip"]


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    return build_tiny_artifacts(tmp_path_factory.mktemp("app"))


@pytest.fixture()
def tiny_artifacts(dirs, monkeypatch):
    for k, v in dirs.items():
        monkeypatch.setenv(f"JMM_{k.upper()}_DIR", v)
    return dirs


def _buka(page: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.radio(key="nav").set_value(page).run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(tiny_artifacts, page):
    at = _buka(page)
    assert not at.exception, at.exception
    assert not at.error


def test_nav_has_five_pages(tiny_artifacts):
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert list(at.radio(key="nav").options) == PAGES


def test_cek_lowongan_empty_text(tiny_artifacts):
    at = _buka("Cek Lowongan IT")
    at.text_area(key="teks_cek").set_value("").run()
    at.button(key="periksa").click().run()
    assert any("kosong" in w.value for w in at.warning)


def test_cek_lowongan_example_predicts(tiny_artifacts):
    at = _buka("Cek Lowongan IT")
    at.button(key="contoh_it").click().run()
    at.button(key="periksa").click().run()
    assert not at.exception
    assert any("IT" in m.value for m in at.markdown if "hasil-label" in m.value)


def test_lowongan_mirip_text_mode(tiny_artifacts):
    at = _buka("Lowongan Mirip")
    at.radio(key="mode_mirip").set_value("Tempel teks").run()
    at.text_area(key="teks_mirip").set_value("Backend developer Python Django SQL dan REST API").run()
    at.button(key="cari_mirip").click().run()
    assert not at.exception
    assert any("hasil-mirip" in m.value for m in at.markdown)


def test_paket_skill_filter(tiny_artifacts):
    at = _buka("Paket Skill")
    pilihan = [o for o in at.selectbox(key="skill_rules").options if o != "Semua skill"]
    at.selectbox(key="skill_rules").set_value(pilihan[0]).run()
    assert not at.exception


def test_missing_artifact_message(tmp_path, monkeypatch):
    for k in ("MODELS", "PROCESSED", "INTERIM", "METRICS"):
        monkeypatch.setenv(f"JMM_{k}_DIR", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("05a" in e.value for e in at.error)


def test_cek_shows_baseline_and_ambiguous_example(tiny_artifacts):
    at = _buka("Cek Lowongan IT")
    at.button(key="contoh_ambigu").click().run()
    at.button(key="periksa").click().run()
    assert not at.exception
    teks = " ".join(m.value for m in at.markdown)
    assert "hasil-label" in teks and "Kata yang paling berpengaruh" in teks
    assert "TF-IDF" not in teks and "regresi" not in teks and "Skor dasar" not in teks
    at.button(key="hapus_teks").click().run()
    assert at.text_area(key="teks_cek").value == ""


def test_mirip_text_results_persist_after_rerun(tiny_artifacts):
    at = _buka("Lowongan Mirip")
    at.radio(key="mode_mirip").set_value("Tempel teks").run()
    at.button(key="contoh_mirip").click().run()
    at.button(key="cari_mirip").click().run()
    at.run()
    assert any("hasil-mirip" in m.value for m in at.markdown)


def test_peran_default_is_software_developer(tiny_artifacts):
    at = _buka("Peta Peran IT")
    assert at.radio(key="peran").value == "Software Developer"


def test_paket_shows_most_connected_skill(tiny_artifacts):
    at = _buka("Paket Skill")
    assert any("Skill paling terhubung" in m.value for m in at.markdown)


def test_ringkasan_uses_processed_data_and_draws_map(tiny_artifacts):
    at = _buka("Ringkasan")
    assert not at.exception
    teks = " ".join(m.value for m in at.markdown)
    assert "lowongan unik" in teks and 'class="hero"' in teks
    # basis per iklan disebut sebagai pembanding agar konsisten dengan notebook 03/06 dan README
    assert "Dihitung per iklan, porsi IT" in teks
    assert at.radio(key="wilayah_peta").value == "Indonesia"
    for pulau in ["Jawa", "Sumatra", "Kalimantan", "Sulawesi", "Papua", "Timor"]:
        at.radio(key="wilayah_peta").set_value(pulau).run()
        assert not at.exception, pulau
    at.radio(key="ukuran_peta").set_value("Jumlah lowongan IT").run()
    assert not at.exception


def test_choropleth_features_carry_counts():
    import sys
    sys.path.insert(0, str(Path(APP).parent))
    import pandas as pd
    import peta
    from src.lokasi import per_provinsi
    prov = per_provinsi(pd.DataFrame({"id": [1, 2, 3], "province": ["DKI Jakarta", "Jakarta", "Kalimantan Utara"],
                                      "is_it": [1, 0, 1]}))
    fitur = {f["properties"]["iso"]: f["properties"] for f in peta.fitur_berisi(prov)}
    assert fitur["ID-JK"]["n"] == 2 and fitur["ID-JK"]["label_porsi"].startswith("50,0%")
    assert fitur["ID-KI"]["it"] == 1 and fitur["ID-BA"]["n"] == 0
    assert len(peta.fitur_berisi(prov)) == 33
    assert {f["properties"]["iso"] for f in peta.fitur_berisi(prov, "Jawa")} == peta.PULAU["Jawa"]
    assert [f["properties"]["iso"] for f in peta.fitur_berisi(prov, "Timor")] == ["ID-NT"]
    assert "tidak diwarnai" in fitur["ID-JK"]["label_porsi"] and fitur["ID-JK"]["persen_warna"] is None
    for wilayah in peta.WILAYAH:
        for ukuran in peta.UKURAN:
            grafik, legenda = peta.choropleth(prov, ukuran=ukuran, wilayah=wilayah)
            grafik.to_dict()
            assert "tidak ada lowongan" in legenda
    assert peta.warna_skala(0, 10) == peta.RENTANG[0] and peta.warna_skala(10, 10) == peta.RENTANG[-1]


@pytest.mark.parametrize("page", PAGES)
def test_no_technical_jargon_for_users(tiny_artifacts, page):
    at = _buka(page)
    if page == "Cek Lowongan IT":
        at.button(key="contoh_it").click().run()
        at.button(key="periksa").click().run()
    teks = " ".join(m.value for m in at.markdown).lower()
    for istilah in ["tf-idf", "k-means", "fp-growth", "precision@", "cosine", "klaster", "ari)", "regresi logistik",
                    "support ", "confidence", "dedup", "model penjelas", "probabilitas", "ambang"]:
        assert istilah not in teks, (page, istilah)
