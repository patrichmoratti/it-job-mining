"""Penegak Standar Notebook: setiap notebook yang selesai harus lolos check_structure."""

from pathlib import Path

import nbformat
import pytest

from scripts.check_notebooks import check_structure

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"

# (nama berkas, require_numbers). Setiap task notebook menambah entrinya di sini.
DONE_NOTEBOOKS = [
    ("01_business_understanding.ipynb", False),
    ("02_data_collection.ipynb", True),
    ("03_data_understanding.ipynb", True),
    ("04_data_preparation.ipynb", True),
    ("05a_modeling_klasifikasi.ipynb", True),
    ("05b_modeling_klastering.ipynb", True),
    ("05c_modeling_asosiasi.ipynb", True),
    ("05d_modeling_similarity.ipynb", True),
    ("06_evaluation.ipynb", True),
]


@pytest.mark.parametrize("name, require_numbers", DONE_NOTEBOOKS)
def test_notebook_structure(name, require_numbers):
    assert check_structure(NB_DIR / name, require_numbers=require_numbers) == []


def _nb(cells, tmp_path):
    nb = nbformat.v4.new_notebook()
    nb.cells = cells
    p = tmp_path / "x.ipynb"
    nbformat.write(nb, p)
    return p


def _good_cells(insight="**Insight:**\n- Ada 12 baris.\n- **Dampak:** dipakai di 04."):
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    c = code("print(1)")
    c.execution_count = 1
    return [
        md("# 03. Data Understanding\n\nNotebook ini memprofilkan data."),
        md("## Menentukan Pertanyaan\n\n| Kode | Fokus | Pertanyaan | Kegunaan |\n|---|---|---|---|\n| DU-01 | a | b | c |"),
        md("### DU-01: Apa jenis atribut?"),
        c,
        md(insight),
        md("## Kesimpulan\n\n- **Conclusion DU-01:** 12 baris."),
    ]


def test_checker_accepts_good_notebook(tmp_path):
    assert check_structure(_nb(_good_cells(), tmp_path)) == []


def test_checker_flags_missing_insight(tmp_path):
    cells = [c for c in _good_cells() if not c.source.startswith("**Insight")]
    problems = check_structure(_nb(cells, tmp_path))
    assert any("DU-01" in p for p in problems)


def test_checker_flags_insight_without_numbers(tmp_path):
    problems = check_structure(_nb(_good_cells("**Insight:**\n- Ada banyak.\n- **Dampak:** dipakai."), tmp_path))
    assert any("angka" in p for p in problems)
    assert check_structure(_nb(_good_cells("**Insight:**\n- Ada banyak.\n- **Dampak:** dipakai."), tmp_path),
                           require_numbers=False) == []


def test_checker_flags_placeholder_and_unexecuted(tmp_path):
    cells = _good_cells()
    cells[3].execution_count = None
    cells.append(nbformat.v4.new_markdown_cell("TODO isi nanti"))
    problems = check_structure(_nb(cells, tmp_path))
    assert any("placeholder" in p for p in problems) and any("dijalankan" in p for p in problems)


def test_checker_flags_missing_conclusion(tmp_path):
    cells = _good_cells()[:-1] + [nbformat.v4.new_markdown_cell("## Kesimpulan\n\n- tidak ada")]
    assert any("Conclusion DU-01" in p for p in check_structure(_nb(cells, tmp_path)))


def test_checker_accepts_table_in_next_cell(tmp_path):
    cells = _good_cells()
    head, tabel = cells[1].source.split("\n\n", 1)
    cells[1] = nbformat.v4.new_markdown_cell(head)
    cells.insert(2, nbformat.v4.new_markdown_cell(tabel))
    assert check_structure(_nb(cells, tmp_path)) == []


def test_run_notebooks_respects_data_freeze():
    from scripts.run_notebooks import pilih_notebook
    nama = lambda argv, freeze: [p.name for p in pilih_notebook(argv, freeze)]
    assert "02_data_collection.ipynb" not in nama([], "2026-11-30")
    assert "02_data_collection.ipynb" in nama(["--with-crawl"], "2026-11-30")
    assert "02_data_collection.ipynb" in nama([], None)
    assert "02_data_collection.ipynb" not in nama(["--skip-crawl"], None)
    assert nama(["notebooks/06_evaluation.ipynb"], "2026-11-30") == ["06_evaluation.ipynb"]


def test_data_freeze_configured_and_merged_data_tracked():
    import subprocess
    from src import config
    assert config.DATA_FREEZE == "2026-11-30"
    assert (config.ROOT_DIR / "data" / "interim" / "jobs_merged.parquet").exists()
    if not (config.ROOT_DIR / ".git").exists():
        pytest.skip("bukan repo git (misalnya diunduh sebagai ZIP); status ignore tidak bisa dicek")
    ignored = subprocess.run(["git", "check-ignore", "-q", "data/interim/jobs_merged.parquet"], cwd=config.ROOT_DIR)
    assert ignored.returncode == 1   # 1 = tidak di-ignore, sehingga clone bisa menjalankan notebook 03 sampai 06
