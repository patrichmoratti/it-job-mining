import copy
import json

import pytest

from src.evaluation import compare_to_criteria, load_criteria, save_criteria

KRITERIA = {"dikunci_pada": "2026-11-30", "BQ1": {"metrik": "f1_it_test", "operator": ">=", "nilai": 0.80}}


def test_save_criteria_refuses_changed_overwrite(tmp_path):
    p = tmp_path / "k.json"
    save_criteria(KRITERIA, p)
    ubah = copy.deepcopy(KRITERIA)
    ubah["BQ1"]["nilai"] = 0.7
    with pytest.raises(FileExistsError):
        save_criteria(ubah, p)
    sama = {**copy.deepcopy(KRITERIA), "dikunci_pada": "2026-12-15"}
    save_criteria(sama, p)
    assert json.loads(p.read_text(encoding="utf-8"))["dikunci_pada"] == "2026-11-30"
    assert load_criteria(p) == KRITERIA


CRIT = {"BQ1": {"metrik": "f1_it_test", "operator": ">=", "nilai": 0.80},
        "BQ2": {"min_share": 0.05, "min_skill_pembeda": 3, "min_ari": 0.70},
        "BQ3": {"min_rules": 10, "min_lift": 1.5, "min_confidence": 0.5},
        "BQ4": {"sub": ["BQ4-A", "BQ4-B"]},
        "BQ5": {"metrik": "precision_at_5", "operator": ">=", "nilai": 0.70}}
LOLOS = {"BQ1": {"f1_it_test": 0.9, "f1_it_baseline": 0.0}, "BQ2": {"min_share": 0.2, "ari": 0.78, "skill_pembeda_min": 5},
         "BQ3": {"n_rules_lolos_kriteria": 53}, "BQ4": {"sub_terjawab": ["BQ4-B", "BQ4-A"]}, "BQ5": {"p_at_5": 0.71}}


def test_compare_all_pass():
    t = compare_to_criteria(CRIT, LOLOS).set_index("bq")
    assert t.tercapai.all() and list(t.columns) == ["kriteria", "hasil_aktual", "tercapai", "catatan"]


@pytest.mark.parametrize("bq, ubah", [
    ("BQ1", {"f1_it_test": 0.85, "f1_it_baseline": 0.86}),
    ("BQ1", {"f1_it_test": 0.79, "f1_it_baseline": 0.0}),
    ("BQ2", {"min_share": 0.2, "ari": 0.65, "skill_pembeda_min": 5}),
    ("BQ2", {"min_share": 0.04, "ari": 0.9, "skill_pembeda_min": 5}),
    ("BQ2", {"min_share": 0.2, "ari": 0.9, "skill_pembeda_min": 2}),
    ("BQ3", {"n_rules_lolos_kriteria": 9}),
    ("BQ4", {"sub_terjawab": ["BQ4-A"]}),
    ("BQ5", {"p_at_5": 0.696}),
])
def test_compare_detects_failure(bq, ubah):
    m = {**LOLOS, bq: ubah}
    t = compare_to_criteria(CRIT, m).set_index("bq")
    assert not t.loc[bq, "tercapai"] and t.drop(index=bq).tercapai.all()


def test_compare_missing_metric_names_notebook():
    m = {k: v for k, v in LOLOS.items() if k != "BQ3"}
    with pytest.raises(KeyError, match="05c"):
        compare_to_criteria(CRIT, m)
