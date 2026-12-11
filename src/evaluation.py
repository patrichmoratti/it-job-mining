"""Evaluasi lintas tahap: kriteria sukses yang dikunci (notebook 01) dan metrik tiap BQ.

Kriteria ditulis SEKALI di references/kriteria_sukses.json sebelum modeling. Riwayat git
berkas itu menjadi bukti bahwa kriteria tidak diubah setelah melihat hasil.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src import config


def _tanpa_tanggal(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "dikunci_pada"}


def save_criteria(criteria: dict, path: Path = config.CRITERIA_PATH) -> None:
    """Simpan kriteria. Bila berkas sudah ada: isi sama -> tidak apa-apa; isi berbeda -> FileExistsError."""
    path = Path(path)
    if path.exists():
        lama = json.loads(path.read_text(encoding="utf-8"))
        if _tanpa_tanggal(lama) != _tanpa_tanggal(criteria):
            raise FileExistsError(f"{path.name} sudah dikunci dan isinya berbeda; kriteria tidak boleh diubah")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(criteria, ensure_ascii=False, indent=2), encoding="utf-8")


def load_criteria(path: Path = config.CRITERIA_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _bulatkan(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: _bulatkan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_bulatkan(v) for v in x]
    if hasattr(x, "item"):          # skalar numpy
        return _bulatkan(x.item())
    return x


def save_metrics(name: str, metrics: dict, metrics_dir: Path = config.METRICS_DIR) -> Path:
    """Simpan metrik satu BQ ke reports/metrics/<name>.json (float dibulatkan 4 desimal)."""
    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    path = metrics_dir / f"{name}.json"
    path.write_text(json.dumps(_bulatkan(metrics), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_metrics(name: str, metrics_dir: Path = config.METRICS_DIR) -> dict:
    return json.loads((Path(metrics_dir) / f"{name}.json").read_text(encoding="utf-8"))


NOTEBOOK_BQ = {"BQ1": "05a_modeling_klasifikasi", "BQ2": "05b_modeling_klastering", "BQ3": "05c_modeling_asosiasi",
               "BQ4": "03_data_understanding", "BQ5": "05d_modeling_similarity"}


def _f(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def compare_to_criteria(criteria: dict, metrics: dict[str, dict]) -> pd.DataFrame:
    """Bandingkan metrik tiap BQ dengan kriteria yang dikunci di notebook 01."""
    for bq in ("BQ1", "BQ2", "BQ3", "BQ4", "BQ5"):
        if bq not in metrics:
            raise KeyError(f"metrik {bq} belum ada; jalankan notebooks/{NOTEBOOK_BQ[bq]}.ipynb")
    rows = []
    c, m = criteria["BQ1"], metrics["BQ1"]
    ok = m["f1_it_test"] >= c["nilai"] and m["f1_it_test"] > m["f1_it_baseline"]
    rows.append(("BQ1", f"F1 kelas IT (uji) >= {_f(c['nilai'], 2)} dan > baseline",
                 f"F1 IT {_f(m['f1_it_test'])} (baseline {_f(m['f1_it_baseline'])})", ok,
                 "" if ok else "F1 di bawah target atau tidak mengalahkan baseline"))
    c, m = criteria["BQ2"], metrics["BQ2"]
    syarat = {"klaster terkecil": m["min_share"] >= c["min_share"], "ARI": m["ari"] >= c["min_ari"],
              "skill pembeda": m["skill_pembeda_min"] >= c["min_skill_pembeda"]}
    rows.append(("BQ2", f"tiap klaster >= {c['min_share']:.0%}, >= {c['min_skill_pembeda']} skill pembeda, ARI >= {_f(c['min_ari'], 2)}",
                 f"klaster terkecil {_f(m['min_share'] * 100, 1)}%, skill pembeda min {m['skill_pembeda_min']}, ARI {_f(m['ari'])}",
                 all(syarat.values()), ", ".join(k for k, v in syarat.items() if not v)))
    c, m = criteria["BQ3"], metrics["BQ3"]
    ok = m["n_rules_lolos_kriteria"] >= c["min_rules"]
    rows.append(("BQ3", f">= {c['min_rules']} rules, lift >= {_f(c['min_lift'], 1)}, confidence >= {_f(c['min_confidence'], 1)}",
                 f"{m['n_rules_lolos_kriteria']} rules (data dengan rules paling sedikit)", ok, "" if ok else "rules kurang"))
    c, m = criteria["BQ4"], metrics["BQ4"]
    kurang = sorted(set(c["sub"]) - set(m["sub_terjawab"]))
    rows.append(("BQ4", "setiap sub-pertanyaan punya 1 grafik dan 1 insight",
                 f"{len(set(c['sub']) & set(m['sub_terjawab']))} dari {len(c['sub'])} sub-pertanyaan", not kurang,
                 ("belum: " + ", ".join(kurang)) if kurang else ""))
    c, m = criteria["BQ5"], metrics["BQ5"]
    ok = m["p_at_5"] >= c["nilai"]
    rows.append(("BQ5", f"Precision@5 >= {_f(c['nilai'], 2)}", f"Precision@5 {_f(m['p_at_5'])}", ok,
                 "" if ok else f"kurang {_f(c['nilai'] - m['p_at_5'])}"))
    return pd.DataFrame(rows, columns=["bq", "kriteria", "hasil_aktual", "tercapai", "catatan"])
