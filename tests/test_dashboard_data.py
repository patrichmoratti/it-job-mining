import pandas as pd
import pytest

from src.dashboard_data import (MissingArtifactError, filter_rules, it_vs_pasar, load_artifacts, market_tables,
                                resolve_dirs,
                                role_examples, similar_jobs)
from tests.dashboard_fixture import build_tiny_artifacts


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    return build_tiny_artifacts(tmp_path_factory.mktemp("dash"))


@pytest.fixture(scope="module")
def art(dirs):
    return load_artifacts(dirs["models"], dirs["processed"], dirs["interim"], dirs["metrics"])


def test_resolve_dirs_reads_env_at_call_time(monkeypatch, tmp_path):
    monkeypatch.setenv("JMM_MODELS_DIR", str(tmp_path / "m"))
    assert resolve_dirs()["models"] == str(tmp_path / "m")
    monkeypatch.setenv("JMM_MODELS_DIR", str(tmp_path / "lain"))
    assert resolve_dirs()["models"] == str(tmp_path / "lain")


def test_load_artifacts_keys(art):
    assert {"clf", "cluster", "sim", "jobs", "clusters", "rules_all", "rules_it", "market", "metrics"} <= set(art)
    assert len(art["market"]) == 60 and set(art["metrics"]) == {"bq1", "bq2", "bq3", "bq4", "bq5"}


def test_missing_artifact_names_notebook(tmp_path):
    with pytest.raises(MissingArtifactError, match="05a"):
        load_artifacts(str(tmp_path), str(tmp_path), str(tmp_path), str(tmp_path))


def test_filter_rules():
    r = pd.DataFrame({"antecedents": [("python",), ("excel",)], "consequents": [("sql",), ("komunikasi",)]})
    assert len(filter_rules(r, "sql")) == 1 and len(filter_rules(r, None)) == 2
    assert len(filter_rules(r, "excel")) == 1 and filter_rules(r, "golang").empty


def test_market_tables(art):
    t = market_tables(art["market"])
    assert t["ringkas"]["n_lowongan"] == 60 and t["ringkas"]["n_it"] == 30
    assert t["kota"].index[0] == "DKI Jakarta" and {"n", "it", "persen_it"} <= set(t["kota"].columns)
    assert set(t["skema"].columns) == {"Onsite", "Hybrid", "WFH"}
    assert abs(t["skema"].sum(axis=1) - 100).max() < 1e-6
    assert not t["fresh"].empty and t["fungsi"].sum() == 60


def test_role_examples(art):
    nama = art["cluster"]["nama"][0]
    ex = role_examples(art["jobs"], art["clusters"], nama, n=3)
    assert len(ex) <= 3 and {"name", "company_name"} <= set(ex.columns)


def test_similar_jobs_by_id_and_text(art):
    jid = int(art["jobs"].id.iloc[0])
    by_id = similar_jobs(art, job_id=jid, k=5)
    assert len(by_id) == 5 and jid not in set(by_id.id) and by_id.skor.is_monotonic_decreasing
    by_text = similar_jobs(art, text="<p>Backend developer Python Django SQL</p>", k=3)
    assert len(by_text) == 3 and (by_text.function == "IT and Software").all()
    assert similar_jobs(art, text="   ", k=3).empty


def test_it_vs_pasar_hand_computed():
    m = pd.DataFrame({
        "is_it": [1, 1, 0, 0, 0, 0],
        "kota_grup": ["DKI Jakarta", "DKI Jakarta", "DKI Jakarta", "Bandung", "Bandung", "Bandung"],
        "skema_kerja": ["Hybrid", "Onsite", "Onsite", "Onsite", "WFH", "Onsite"],
        "is_open_to_fresh_grads": [False, True, True, True, True, False],
        "experience_label": ["Mid-Senior/Manager", "Entry/Junior", "Entry/Junior", "Magang/OJT",
                             "Associate/Supervisor", "Entry/Junior"],
        "education_label": ["S1", "S1", "SMA/SMK", "D3", "S1", "S1"],
        "company_name": ["A", "B", "R", "R", "R", "C"],
    })
    b = it_vs_pasar(m)
    assert b["jakarta"] == (100.0, 50.0)
    assert b["fleksibel"] == (50.0, pytest.approx(100 / 3))
    assert b["fresh"] == (50.0, pytest.approx(400 / 6))
    assert b["senior"] == (50.0, pytest.approx(100 / 3))
    assert b["s1_it"] == 100.0
