"""Penegak Standar Notebook proyek (lihat plan: "Standar Notebook").

Pakai: python scripts/check_notebooks.py notebooks/03_data_understanding.ipynb [--no-numbers]
Keluar dengan kode 1 bila ada masalah.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat

KODE_RE = re.compile(r"^\|\s*([A-Z]{2}\d?-[0-9A-Z]{1,2})\s*\|", re.M)
PLACEHOLDER_RE = re.compile(r"TODO|TBD|<isi|^\s*\.\.\.\s*$", re.M)


def _bullets(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.lstrip().startswith("- ")]


def check_structure(path: Path, require_numbers: bool = True) -> list[str]:
    nb = nbformat.read(str(path), as_version=4)
    cells = nb.cells
    md = [(i, c.source) for i, c in enumerate(cells) if c.cell_type == "markdown"]
    masalah: list[str] = []

    if not md or md[0][0] != 0 or not md[0][1].startswith("# "):
        masalah.append("sel pertama harus judul '# '")

    tabel = None
    for j, (_, s) in enumerate(md):
        if "## Menentukan Pertanyaan" in s:
            kandidat = s if "| Kode |" in s else (md[j + 1][1] if j + 1 < len(md) else "")
            tabel = kandidat if "| Kode |" in kandidat else None
            break
    if tabel is None:
        masalah.append("tidak ada '## Menentukan Pertanyaan' dengan tabel '| Kode |'")
        kode_list: list[str] = []
    else:
        kode_list = KODE_RE.findall(tabel)

    for kode in kode_list:
        pos = next((i for i, s in md if s.lstrip().startswith(f"### {kode}:")), None)
        if pos is None:
            masalah.append(f"{kode}: tidak ada heading '### {kode}:'")
            continue
        insight = next((s for i, s in md if i > pos and s.lstrip().startswith("**Insight:**")), None)
        berikut = next((i for i, s in md if i > pos and s.lstrip().startswith("### ")), len(cells))
        pos_insight = next((i for i, s in md if i > pos and s.lstrip().startswith("**Insight:**")), None)
        if insight is None or pos_insight is None or pos_insight > berikut:
            masalah.append(f"{kode}: tidak ada sel '**Insight:**' setelah heading")
            continue
        butir = _bullets(insight)
        if len(butir) < 2:
            masalah.append(f"{kode}: Insight butuh >= 2 bullet")
        if not any(("**Dampak" in b or "**Keputusan" in b or "**Artinya" in b) for b in butir):
            masalah.append(f"{kode}: Insight butuh bullet '**Dampak:**' atau '**Keputusan:**'")
        if require_numbers and not re.search(r"\d", insight):
            masalah.append(f"{kode}: Insight tidak memuat angka")

    pos_kes = next((i for i, s in md if s.lstrip().startswith("## Kesimpulan")), None)
    if pos_kes is None:
        masalah.append("tidak ada '## Kesimpulan'")
    else:
        semua_md = "\n".join(s for i, s in md if i >= pos_kes)
        for kode in kode_list:
            if f"Conclusion {kode}" not in semua_md:
                masalah.append(f"Kesimpulan tidak memuat 'Conclusion {kode}'")

    for i, s in md:
        if PLACEHOLDER_RE.search(s):
            masalah.append(f"sel {i}: masih ada placeholder (TODO/TBD/<isi/...)")

    for i, c in enumerate(cells):
        if c.cell_type != "code" or not c.source.strip():
            continue
        if c.get("execution_count") is None:
            masalah.append(f"sel {i}: sel kode belum dijalankan")
        if any(o.get("output_type") == "error" for o in c.get("outputs", [])):
            masalah.append(f"sel {i}: output berisi error")
    return masalah


def main(argv: list[str]) -> int:
    require_numbers = "--no-numbers" not in argv
    paths = [Path(a) for a in argv if not a.startswith("--")]
    total = 0
    for p in paths:
        hasil = check_structure(p, require_numbers=require_numbers)
        total += len(hasil)
        print(f"{p.name}: {'OK' if not hasil else str(len(hasil)) + ' masalah'}")
        for m in hasil:
            print(f"  - {m}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
