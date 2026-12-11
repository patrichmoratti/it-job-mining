"""Tes pada metrik nyata reports/metrics (dilewati bila notebook belum dijalankan)."""

import pytest

from src import config
from src.evaluation import load_metrics

BQ2 = config.METRICS_DIR / "bq2.json"


@pytest.mark.skipif(not BQ2.exists(), reason="jalankan notebook 05b")
def test_bq2_criterion_ari_uses_seeds_independent_of_k_selection():
    m = load_metrics("bq2")
    # K dipilih dengan seed 0-4; nilai kriteria harus dari seed lain agar tidak bias seleksi.
    assert m["ari_seed_kriteria"] == list(range(5, 25))
    assert m["ari"] == m["ari_independen"] and "ari_pemilihan_k" in m


@pytest.mark.skipif(not BQ2.exists(), reason="jalankan notebook 05b")
def test_bq2_reports_all_skills_comparison():
    assert "ari_semua_skill_k3" in load_metrics("bq2")
