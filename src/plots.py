"""Gaya visualisasi yang dipakai ulang agar semua grafik konsisten (pola "kartu").

Setiap grafik dibuat di dalam kartu putih berjudul dan bersubjudul (`buat_kartu`), memakai
warna netral dengan satu warna sorot, lalu disimpan ke reports/figures/<subdir>/ lewat `save_fig`.
Angka di narasi memakai format Indonesia: `angka(1234.5, 1) -> "1.234,5"`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

from src import config

# ---------------------------------------------------------------- Palet
IT = "#2563EB"          # biru: lowongan IT / data yang disorot
NON_IT = "#98A2B3"      # abu: Non-IT
SOROT = "#F59E0B"       # amber: temuan yang perlu perhatian
HIJAU = "#059669"       # baik / tercapai
MERAH = "#DC2626"       # buruk / tidak tercapai
INK = "#101828"
MUTED = "#667085"
GARIS = "#E4E7EC"
LATAR = "#F5F7F6"
NETRAL = "#D0D5DD"

FONT_JUDUL = "Segoe UI"
FONT_ISI = "Segoe UI"


def setup_style() -> None:
    global FONT_JUDUL, FONT_ISI
    ada = {f.name for f in font_manager.fontManager.ttflist}
    FONT_JUDUL = next((f for f in ("Segoe UI", "DejaVu Sans") if f in ada), "sans-serif")
    FONT_ISI = next((f for f in ("Segoe UI", "DejaVu Sans") if f in ada), "sans-serif")
    plt.rcParams.update({"font.family": FONT_ISI, "text.color": INK, "axes.labelcolor": MUTED,
                         "figure.dpi": 110, "axes.titlesize": 12})


def angka(x: float, desimal: int = 0) -> str:
    return f"{x:,.{desimal}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def persen(x: float, desimal: int = 1) -> str:
    """`x` dalam persen (12,3 bukan 0,123)."""
    return angka(x, desimal) + "%"


def rapikan(ax, grid: str | None = "y") -> None:
    ax.set_facecolor("white")
    for sisi in ("top", "right"):
        ax.spines[sisi].set_visible(False)
    for sisi in ("left", "bottom"):
        ax.spines[sisi].set_color(GARIS)
    ax.tick_params(length=0, colors=MUTED, labelsize=10)
    if grid:
        ax.grid(axis=grid, color=GARIS, linewidth=1)
        ax.set_axisbelow(True)


def judul_panel(ax, teks: str) -> None:
    ax.set_title(teks, loc="left", fontsize=12, fontweight="bold", fontfamily=FONT_JUDUL, color=INK, pad=10)


def buat_kartu(judul: str, subjudul: str, panel=((0.07, 0.12, 0.88, 0.62),), ukuran=(12, 6.4)):
    """Figure berlatar kartu putih dengan judul + subjudul. Mengembalikan (fig, ax) atau (fig, [ax, ...])."""
    fig = plt.figure(figsize=ukuran, facecolor=LATAR)
    fig.add_artist(FancyBboxPatch((0.012, 0.025), 0.976, 0.95, boxstyle="round,pad=0,rounding_size=0.018",
                                  mutation_aspect=ukuran[0] / ukuran[1], transform=fig.transFigure,
                                  facecolor="white", edgecolor=GARIS, linewidth=1.2, zorder=-10))
    fig.text(0.04, 0.925, judul, fontsize=17, fontweight="bold", fontfamily=FONT_JUDUL, color=INK, va="top")
    fig.text(0.04, 0.86, subjudul, fontsize=11, color=MUTED, va="top")
    axes = [fig.add_axes(rect) for rect in panel]
    for ax in axes:
        rapikan(ax)
    return fig, (axes if len(axes) > 1 else axes[0])


def batang(ax, series: pd.Series, sorot=(), horizontal: bool = False, garis_rata: float | None = None,
           warna_sorot: str = IT, fmt=lambda v: angka(v), label: bool = True) -> None:
    """Batang per kategori; kategori di `sorot` diwarnai, sisanya netral. Label nilai di ujung batang."""
    nama = [str(i) for i in series.index]
    warna = [warna_sorot if i in sorot else NETRAL for i in series.index]
    nilai = series.to_numpy(dtype=float)
    pad = (nilai.max() if len(nilai) else 1) * 0.01
    if horizontal:
        ax.barh(nama, nilai, color=warna, height=0.62)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GARIS)
        ax.grid(axis="y", visible=False)
        if garis_rata is not None:
            ax.axvline(garis_rata, color=MUTED, ls="--", lw=1.1)
        if label:
            for i, v in enumerate(nilai):
                ax.text(v + pad, i, fmt(v), va="center", fontsize=9.5, color=INK)
    else:
        ax.bar(nama, nilai, color=warna, width=0.62)
        if garis_rata is not None:
            ax.axhline(garis_rata, color=MUTED, ls="--", lw=1.1)
        if label:
            for i, v in enumerate(nilai):
                ax.text(i, v + pad, fmt(v), ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=INK)


class PathProyek(type(Path())):
    """Path absolut yang tampil relatif ke root proyek, agar output notebook tidak memuat path lokal mesin."""

    def __repr__(self) -> str:
        try:
            return repr(self.relative_to(config.ROOT_DIR).as_posix())
        except ValueError:
            return super().__repr__()


def save_fig(fig, nama: str, subdir: str, show: bool = True) -> Path:
    folder = Path(config.FIGURES_DIR) / subdir
    folder.mkdir(parents=True, exist_ok=True)
    path = PathProyek(folder / f"{nama}.png")
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    if show:
        plt.show()
    else:
        plt.close(fig)
    return path
