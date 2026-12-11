"""Restart & run all: menjalankan notebook berurutan dan menyimpan output ke berkas yang sama.

Pakai:
    python scripts/run_notebooks.py                      # semua notebook; 02 dilewati bila config.DATA_FREEZE terisi
    python scripts/run_notebooks.py --with-crawl         # paksa ikutkan 02 (crawling) walau data freeze
    python scripts/run_notebooks.py --skip-crawl         # tanpa 02
    python scripts/run_notebooks.py notebooks/03_data_understanding.ipynb
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
URUTAN = [
    "01_business_understanding.ipynb",
    "02_data_collection.ipynb",
    "03_data_understanding.ipynb",
    "04_data_preparation.ipynb",
    "05a_modeling_klasifikasi.ipynb",
    "05b_modeling_klastering.ipynb",
    "05c_modeling_asosiasi.ipynb",
    "05d_modeling_similarity.ipynb",
    "06_evaluation.ipynb",
]


def run(paths: list[Path], timeout: int = 1800) -> int:
    for p in paths:
        mulai = time.time()
        nb = nbformat.read(str(p), as_version=4)
        client = NotebookClient(nb, timeout=timeout, kernel_name="python3",
                                resources={"metadata": {"path": str(NB_DIR)}})
        try:
            client.execute()
        except CellExecutionError as e:
            nbformat.write(nb, str(p))
            print(f"GAGAL {p.name}: {str(e).splitlines()[-1] if str(e) else e}")
            return 1
        nbformat.write(nb, str(p))
        print(f"OK    {p.name} ({time.time() - mulai:.0f} detik)")
    return 0


def pilih_notebook(argv: list[str], data_freeze: str | None) -> list[Path]:
    args = [a for a in argv if not a.startswith("--")]
    if args:
        return [Path(a).resolve() for a in args]
    lewati_02 = "--skip-crawl" in argv or (data_freeze is not None and "--with-crawl" not in argv)
    return [NB_DIR / n for n in URUTAN if not (lewati_02 and n.startswith("02_"))]


def main(argv: list[str]) -> int:
    sys.path.insert(0, str(ROOT))
    from src import config

    paths = pilih_notebook(argv, config.DATA_FREEZE)
    if config.DATA_FREEZE and not any(p.name.startswith("02_") for p in paths) and not [a for a in argv if not a.startswith("--")]:
        print(f"data freeze {config.DATA_FREEZE}: notebook 02 (crawling) dilewati; pakai --with-crawl untuk menjalankannya")
    return run(paths)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
