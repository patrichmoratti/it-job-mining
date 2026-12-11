import matplotlib

matplotlib.use("Agg")

import pandas as pd

from src import config, evaluation, plots


def test_angka_and_persen_indonesian_format():
    assert plots.angka(1234.5, 1) == "1.234,5"
    assert plots.angka(2179) == "2.179"
    assert plots.persen(12.345) == "12,3%"
    assert plots.persen(0.5, 2) == "0,50%"


def test_save_fig_writes_png(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path)
    fig, ax = plots.buat_kartu("Judul", "Subjudul")
    plots.batang(ax, pd.Series({"a": 3, "b": 5}), sorot={"b"})
    p = plots.save_fig(fig, "uji", "tmp", show=False)
    assert p == tmp_path / "tmp" / "uji.png" and p.stat().st_size > 1000


def test_save_fig_displays_path_relative_to_project(monkeypatch):
    # output notebook tidak boleh membocorkan path lokal mesin (C:/Users/...): tampil relatif ke root proyek
    monkeypatch.setattr(config, "FIGURES_DIR", config.ROOT_DIR / "reports" / "figures")
    fig, _ = plots.buat_kartu("J", "S")
    p = plots.save_fig(fig, "_uji_repr", "_tmp_uji", show=False)
    try:
        assert repr(p) == "'reports/figures/_tmp_uji/_uji_repr.png'" and p.is_absolute() and p.exists()
    finally:
        p.unlink()
        p.parent.rmdir()


def test_buat_kartu_multi_panel_returns_list():
    _, axes = plots.buat_kartu("J", "S", panel=((0.05, 0.1, 0.4, 0.6), (0.55, 0.1, 0.4, 0.6)))
    assert isinstance(axes, list) and len(axes) == 2


def test_metrics_roundtrip_and_rounding(tmp_path):
    evaluation.save_metrics("bqx", {"f1": 0.812345678, "n": 3, "nama": "lr", "daftar": [0.123456]}, tmp_path)
    m = evaluation.load_metrics("bqx", tmp_path)
    assert m == {"f1": 0.8123, "n": 3, "nama": "lr", "daftar": [0.1235]}
