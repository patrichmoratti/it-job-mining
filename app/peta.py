"""Peta choropleth lowongan per provinsi (Altair, interaktif) untuk halaman Ringkasan.

Batas provinsi: Natural Earth 1:10m Admin 1 (domain publik), disederhanakan; app/assets/indonesia_provinsi.geojson.
Disorot kursor -> tooltip berisi angka persis dan tepi provinsi menebal. Provinsi tanpa lowongan berwarna abu muda.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import altair as alt
import pandas as pd

GEOJSON = Path(__file__).resolve().parent / "assets" / "indonesia_provinsi.geojson"
# Zoom ke pulau besar = tampilkan hanya provinsi di pulau itu; proyeksi otomatis di-fit ke provinsi yang tampil.
# (Fit ke kotak batas lewat projection.fit membuat Vega salah menempatkan pusat peta untuk kotak kecil seperti Timor.)
PULAU = {
    "Indonesia": None,
    "Jawa": {"ID-BT", "ID-JK", "ID-JB", "ID-JT", "ID-YO", "ID-JI"},
    "Sumatra": {"ID-AC", "ID-SU", "ID-SB", "ID-RI", "ID-JA", "ID-SS", "ID-BE", "ID-LA", "ID-BB"},
    "Kalimantan": {"ID-KB", "ID-KT", "ID-KS", "ID-KI"},
    "Sulawesi": {"ID-SA", "ID-GO", "ID-ST", "ID-SR", "ID-SN", "ID-SG"},
    "Papua": {"ID-PA", "ID-PB"},
    "Timor": {"ID-NT"},          # Natural Earth: Timor bagian Indonesia termasuk provinsi Nusa Tenggara Timur
}
WILAYAH = list(PULAU)
MIN_LOWONGAN = 10                # porsi IT tidak diwarnai bila lowongan di provinsi kurang dari ini
UKURAN = ["Porsi lowongan IT", "Jumlah lowongan IT"]


@lru_cache(maxsize=1)
def _fitur() -> tuple:
    return tuple(json.loads(GEOJSON.read_text(encoding="utf-8"))["features"])


def angka(x: float, desimal: int = 0) -> str:
    return f"{x:,.{desimal}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def per_iso(prov: pd.DataFrame) -> pd.DataFrame:
    """Gabung baris provinsi yang berbagi satu bentuk peta (misalnya Kalimantan Utara ke Kalimantan Timur)."""
    g = prov.groupby("iso").agg(provinsi=("provinsi", lambda s: " + ".join(sorted(s))), n=("n", "sum"), it=("it", "sum"))
    g["persen_it"] = g.it / g.n * 100
    return g


def fitur_berisi(prov: pd.DataFrame, wilayah: str = "Indonesia") -> list[dict]:
    """Fitur GeoJSON dengan angka lowongan di properties (dipakai langsung oleh Altair)."""
    data = per_iso(prov)
    hasil = []
    for f in _fitur():
        iso = f["properties"]["iso"]
        if PULAU.get(wilayah) and iso not in PULAU[wilayah]:
            continue
        p = {"iso": iso, "provinsi": f["properties"]["nama"]}
        if iso in data.index:
            r = data.loc[iso]
            cukup = r.n >= MIN_LOWONGAN
            p.update(provinsi=r.provinsi, n=int(r.n), it=int(r.it), persen_it=float(r.persen_it),
                     persen_warna=float(r.persen_it) if cukup else None,
                     label_it=f"{angka(r.it)} dari {angka(r.n)} lowongan",
                     label_porsi=f"{angka(r.persen_it, 1)}%" + ("" if cukup else f" (kurang dari {MIN_LOWONGAN} lowongan, tidak diwarnai)"))
        else:
            p.update(n=0, it=0, persen_it=None, persen_warna=None, label_it="Tidak ada lowongan", label_porsi="-")
        hasil.append({"type": "Feature", "properties": p, "geometry": f["geometry"]})
    return hasil


RENTANG = ("#E3E9FB", "#9FB0F7", "#3D5AF1", "#1B2A8F")
KOSONG = "#F0F2F6"     # tidak ada lowongan
SEDIKIT = "#D6DAE2"    # ada lowongan, tetapi kurang dari MIN_LOWONGAN (porsi tidak diwarnai)


def warna_skala(nilai: float, puncak: float, rentang: tuple = RENTANG) -> str:
    """Interpolasi linear antar titik warna `rentang` untuk nilai 0..puncak (dihitung di Python agar pasti)."""
    t = 0.0 if puncak <= 0 else min(max(nilai / puncak, 0.0), 1.0)
    seg = t * (len(rentang) - 1)
    k = min(int(seg), len(rentang) - 2)
    f = seg - k
    a = [int(rentang[k][j:j + 2], 16) for j in (1, 3, 5)]
    b = [int(rentang[k + 1][j:j + 2], 16) for j in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * f):02X}" for x, y in zip(a, b))


def legenda_html(ukuran: str, puncak: float) -> str:
    """Colorbar vertikal + kotak keterangan abu."""
    persen = ukuran == UKURAN[0]
    gradien = ", ".join(f"{c} {i / (len(RENTANG) - 1) * 100:.0f}%" for i, c in enumerate(RENTANG))
    langkah = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500) if puncak / s <= 5)
    nilai = [v * langkah for v in range(int(puncak // langkah) + 1)]
    tik = "".join(f'<span style="bottom:{v / puncak * 100:.1f}%">{angka(v)}{"%" if persen else ""}</span>' for v in nilai)
    kotak = (f'<div class="lg-kotak"><i style="background:{SEDIKIT}"></i>kurang dari {MIN_LOWONGAN} lowongan</div>' if persen else "")
    return (f'<div class="lg-peta"><div class="lg-judul">{"Porsi IT" if persen else "Lowongan IT"}</div>'
            f'<div class="lg-badan"><div class="lg-bar" style="background:linear-gradient(to top, {gradien})"></div>'
            f'<div class="lg-tik">{tik}</div></div>{kotak}'
            f'<div class="lg-kotak"><i style="background:{KOSONG}"></i>tidak ada lowongan</div></div>')


def choropleth(prov: pd.DataFrame, ukuran: str = UKURAN[0], wilayah: str = WILAYAH[0], tinggi: int = 380,
               tinta: str = "#0B1220", garis: str = "#AEB9CC", **_abaikan) -> tuple[alt.Chart, str]:
    """(grafik Altair, HTML legenda). Warna tiap provinsi sudah dihitung; skala sama di semua zoom."""
    persen = ukuran == UKURAN[0]
    kunci = "persen_warna" if persen else "it"
    semua = fitur_berisi(prov)
    puncak = max([f["properties"][kunci] or 0 for f in semua] + [1])
    fitur = fitur_berisi(prov, wilayah)
    for f in fitur:
        pr = f["properties"]
        if pr["n"] == 0:
            pr["isi"] = KOSONG
        elif pr[kunci] is None:
            pr["isi"] = SEDIKIT
        else:
            pr["isi"] = warna_skala(pr[kunci], puncak)
    sorot = alt.selection_point(on="pointerover", fields=["properties.iso"], empty=False, clear="pointerout", name="sorot")
    grafik = (alt.Chart(alt.Data(values=fitur))
              .mark_geoshape(strokeJoin="round")
              .encode(color=alt.Color("properties.isi:N", scale=None),
                      stroke=alt.condition(sorot, alt.value(tinta), alt.value(garis)),
                      strokeWidth=alt.condition(sorot, alt.value(1.8), alt.value(0.6)),
                      order=alt.condition(sorot, alt.value(1), alt.value(0)),
                      tooltip=[alt.Tooltip("properties.provinsi:N", title="Provinsi"),
                               alt.Tooltip("properties.label_porsi:N", title="Porsi IT"),
                               alt.Tooltip("properties.label_it:N", title="Lowongan IT")])
              .add_params(sorot)
              .project(type="mercator")
              .properties(height=tinggi))
    return grafik, legenda_html(ukuran, puncak)
