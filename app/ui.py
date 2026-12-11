"""Design system dashboard "Peta Kerja IT": token warna, CSS, komponen kartu, dan grafik Altair.

Arah desain dipilih pengguna lewat halaman sketsa:
latar halaman biru muda pudar, kartu putih, header foto Jakarta dengan lapisan biru, peta choropleth provinsi,
animasi ringan. Prinsip: ruang lega, satu aksen, judul grafik berupa temuan.

Aturan warna (palet divalidasi validator dataviz: lightness, chroma, CVD, kontras):
    KANVAS biru muda pudar #E3ECF7 = latar halaman (teks di atasnya gelap), kartu putih
    AKSEN  kobalt #3D5AF1 = IT, di semua grafik dan kontrol utama (di atas kartu putih, kontras 4,9:1)
    AMBER         #D9480F = sisi yang merugikan IT (lebih sempit, menuju Non-IT)
    TEAL          #0D9488 = kategori pelengkap (peran kedua, skema Hybrid)
    NETRAL        #CDD4EC = pembanding (bidang lain, pasar), sengaja resesif
"""

from __future__ import annotations

import html

import altair as alt
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------- Token
KANVAS = "#E3ECF7"
AKSEN = "#3D5AF1"
AKSEN_TUA = "#2B43CF"
AKSEN_LEMBUT = "#E8ECFF"
HERO_RGB = (22, 34, 130)
_HERO = ",".join(map(str, HERO_RGB))
AMBER = "#D9480F"
AMBER_TUA = "#B83C0B"
AMBER_LEMBUT = "#FDEDE5"
TEAL = "#0D9488"
TEAL_MUDA = "#5FC9BD"
INK = "#0B1220"
MUTED = "#5B6474"
LINE = "#E4E7EC"
LATAR = "#F3F5FB"   # tint di dalam kartu putih

# Foto header tiap halaman: (berkas di app/static/img, posisi fokus). Kredit & lisensi: app/static/img/KREDIT.md
FOTO_HALAMAN = {
    "cek": ("cek-kode.jpg", "center 40%"),
    "peran": ("peran-tim.jpg", "center 45%"),
    "paket": ("paket-css.jpg", "center 45%"),
    "mirip": ("mirip-laptop.jpg", "center 55%"),
}
_CSS_FOTO = "".join(f'.st-key-hero-hal-{k} {{ background-image: url("app/static/img/{f}"); background-position: {pos}; }}\n'
                    for k, (f, pos) in FOTO_HALAMAN.items())
NETRAL_BAR = "#D3DAE6"
NETRAL_TUA = "#7E8BC9"

WARNA_PERAN = {
    "Software Developer": AKSEN,
    "Analis Bisnis, QA & Manajemen Proyek": TEAL,
    "Infrastruktur, Jaringan & Keamanan": AMBER,
}
WARNA_SKEMA = {"Onsite": NETRAL_BAR, "Hybrid": TEAL, "WFH": TEAL_MUDA}
ARAH_IT, ARAH_NON = "Ciri IT", "Ciri bukan IT"
WARNA_ARAH = {ARAH_IT: AKSEN, ARAH_NON: AMBER}

BIDANG_ID = {
    "IT and Software": "IT & Software", "Sales and Marketing": "Sales & Marketing",
    "Education and Training": "Pendidikan & Pelatihan", "Accounting and Finance": "Akuntansi & Keuangan",
    "Administration and Coordination": "Administrasi", "Media and Creatives": "Media & Kreatif",
    "General Services": "Layanan Umum", "Hospitality and Tourism": "Perhotelan & Wisata", "Supply Chain": "Rantai Pasok",
    "Human Resources": "SDM", "Manufacturing and Production": "Manufaktur & Produksi",
    "Management and Consultancy": "Manajemen & Konsultasi", "Legal": "Hukum", "Customer Service": "Layanan Pelanggan",
    "Architecture and Engineering": "Arsitektur & Teknik", "Health and Medical": "Kesehatan", "Arts and Sports": "Seni & Olahraga",
    "Writing and Content": "Penulisan & Konten", "Public Service and NGOs": "Layanan Publik & LSM",
    "Safety and Security": "Keselamatan & Keamanan",
}
BIDANG_IT = BIDANG_ID["IT and Software"]


def label_bidang(nama: str) -> str:
    """Nama bidang Kalibrr (Inggris) -> label tampilan Indonesia yang ringkas."""
    return BIDANG_ID.get(nama, nama)


FONT = "DM Sans, Segoe UI, sans-serif"
FONT_JUDUL = "Plus Jakarta Sans, DM Sans, Segoe UI, sans-serif"   # dibuat untuk identitas kota Jakarta (OFL)

LOGO_SVG = f"""<svg width="32" height="32" viewBox="0 0 36 36" aria-hidden="true">
<rect width="36" height="36" rx="18" fill="{INK}"/>
<rect x="10" y="10" width="7" height="7" rx="2" fill="#AFBCFF"/>
<rect x="19" y="10" width="7" height="7" rx="2" fill="{AKSEN}"/>
<rect x="10" y="19" width="7" height="7" rx="2" fill="{AKSEN}"/>
<rect x="19" y="19" width="7" height="7" rx="3.5" fill="#FFFFFF"/>
</svg>"""


def esc(teks) -> str:
    """Teks dari data crawling tidak dipercaya: selalu di-escape sebelum masuk HTML."""
    return html.escape(str(teks), quote=True)


def angka(x: float, desimal: int = 0) -> str:
    return f"{x:,.{desimal}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def persen(x: float, desimal: int = 1) -> str:
    return angka(x, desimal) + "%"


# ---------------------------------------------------------------- CSS
CSS = f"""
<style>
:root {{
  --aksen: {AKSEN}; --aksen-tua: {AKSEN_TUA}; --aksen-lembut: {AKSEN_LEMBUT};
  --amber: {AMBER}; --amber-tua: {AMBER_TUA}; --amber-lembut: {AMBER_LEMBUT};
  --ink: {INK}; --muted: {MUTED}; --line: {LINE}; --latar: {LATAR}; --kanvas: {KANVAS};
  --shadow: 0 1px 2px rgba(30, 60, 120, .05), 0 6px 18px rgba(30, 60, 120, .06);
}}
html, body, [data-testid="stAppViewContainer"] {{ background: var(--kanvas); color: var(--ink); font-family: {FONT}; }}
.stApp {{ background: var(--kanvas) url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='560' height='560'><g fill='none' stroke='%23CBDAF0' stroke-width='1.1'><ellipse cx='280' cy='280' rx='46' ry='30' transform='rotate(-18 280 280)'/><ellipse cx='280' cy='280' rx='86' ry='58' transform='rotate(-18 280 280)'/><ellipse cx='280' cy='280' rx='126' ry='86' transform='rotate(-18 280 280)'/><ellipse cx='280' cy='280' rx='166' ry='114' transform='rotate(-18 280 280)'/><ellipse cx='280' cy='280' rx='206' ry='142' transform='rotate(-18 280 280)'/><ellipse cx='280' cy='280' rx='246' ry='170' transform='rotate(-18 280 280)'/><ellipse cx='280' cy='280' rx='286' ry='198' transform='rotate(-18 280 280)'/></g></svg>") 0 0 / 560px 560px; color: var(--ink); font-family: {FONT}; }}
::selection {{ background: var(--aksen-lembut); color: var(--aksen-tua); }}
* {{ scrollbar-width: thin; scrollbar-color: #C5CAD3 transparent; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1360px; padding: 8px 40px 56px; }}
[data-testid="stVerticalBlock"] {{ gap: 16px; }}
h1, h2, h3, h4 {{ font-family: {FONT_JUDUL} !important; color: var(--ink); letter-spacing: -0.02em; }}
p, li, label, span, div {{ font-variant-numeric: tabular-nums; }}
p, li {{ text-wrap: pretty; }}
a {{ color: var(--aksen); text-underline-offset: 3px; }}
:focus-visible {{ outline: 2px solid #0B1440 !important; outline-offset: 2px; }}
[data-testid="stHeaderActionElements"] {{ display: none !important; }}
[data-testid="stElementContainer"]:has([data-testid="stVegaLiteChart"]) [data-testid="stElementToolbar"] {{ display: none !important; }}

/* ---------- Top bar: putih, tab bergaris bawah */
.st-key-topbar {{ border-bottom: 1px solid #C9D7EC; padding: 4px 0 0; margin-bottom: 8px; }}
.st-key-topbar [data-testid="stHorizontalBlock"] {{ align-items: center; gap: 12px; }}
.brand {{ display: flex; align-items: center; gap: 10px; }}
.brand b {{ font-family: {FONT_JUDUL}; font-size: 1.05rem; color: var(--ink); white-space: nowrap; letter-spacing: -0.02em; }}
.brand small {{ display: block; color: var(--muted); font-size: .8rem; line-height: 1.15; white-space: nowrap; }}
.data-pill {{ display: flex; align-items: center; justify-content: flex-end; gap: 8px; color: var(--muted); font-size: .82rem; white-space: nowrap; }}
.data-pill i {{ width: 7px; height: 7px; border-radius: 50%; background: var(--aksen); flex: none; }}
.data-pill b {{ color: var(--ink); font-weight: 600; }}

[class*="st-key-nav"] [role="radiogroup"] {{ gap: 26px; flex-wrap: wrap; position: relative; }}
[class*="st-key-nav"] [role="radiogroup"] label {{ margin: 0; padding: 18px 0 16px; cursor: pointer; position: relative;
  box-shadow: inset 0 -2px 0 transparent; transition: box-shadow .18s ease-out; }}
[class*="st-key-nav"] [role="radiogroup"] label p {{ font-size: .92rem; font-weight: 500; color: var(--muted); white-space: nowrap; }}
[class*="st-key-nav"] [role="radiogroup"] label:hover p {{ color: var(--ink); }}
[class*="st-key-nav"] [role="radiogroup"] label:has(input:checked) {{ box-shadow: inset 0 -2px 0 var(--aksen); }}
[class*="st-key-nav"] [role="radiogroup"] label:has(input:checked) p {{ color: var(--ink); font-weight: 600; }}

/* ---------- Kontrol segmen (radio key pill-*) */
[class*="st-key-pill"] [role="radiogroup"] {{ gap: 2px; flex-wrap: wrap; background: #D3DEEF; border-radius: 10px; padding: 3px;
  width: fit-content; position: relative; }}
[class*="st-key-kartu"] [class*="st-key-pill"] [role="radiogroup"] {{ background: #EEF1FA; }}
[class*="st-key-pill"] [role="radiogroup"] label {{ margin: 0; padding: 7px 14px; border-radius: 8px; cursor: pointer; position: relative;
  transition: background .18s ease-out; }}
[class*="st-key-pill"] [role="radiogroup"] label p {{ font-size: .88rem; font-weight: 500; color: #44506A; white-space: nowrap; }}
[class*="st-key-kartu"] [class*="st-key-pill"] [role="radiogroup"] label p {{ color: var(--muted); }}
[class*="st-key-pill"] [role="radiogroup"] label:has(input:checked) {{ background: #fff; box-shadow: 0 1px 2px rgba(11,18,32,.08), 0 1px 4px rgba(11,18,32,.06); }}
[class*="st-key-pill"] [role="radiogroup"] label:has(input:checked) p {{ color: var(--ink); font-weight: 600; }}
[class*="st-key-nav"] [data-testid="stRadioOption"] > div > div:first-child,
[class*="st-key-pill"] [data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
[class*="st-key-nav"] [role="radiogroup"] label:has(input:focus-visible),
[class*="st-key-pill"] [role="radiogroup"] label:has(input:focus-visible) {{ outline: 2px solid var(--aksen); outline-offset: 2px; border-radius: 8px; }}


/* ---------- Kartu */
[class*="st-key-kartu"], [class*="st-key-gelap"] {{ background: #fff; border: 0; border-radius: 16px; padding: 20px 22px;
  box-shadow: var(--shadow); }}
[class*="st-key-nest"] {{ background: rgba(255,255,255,.7); border: 1px dashed #A9BEE0; border-radius: 16px; padding: 18px 20px; }}
.kartu-judul {{ font-family: {FONT_JUDUL}; font-weight: 600; font-size: 1rem; color: var(--ink); margin: 0; line-height: 1.3; letter-spacing: -0.01em; }}
.kartu-sub {{ color: var(--muted); font-size: .82rem; margin: 3px 0 0; line-height: 1.45; }}
.saran {{ margin: 10px 0 0; font-size: .84rem; font-weight: 600; color: var(--aksen-tua); line-height: 1.45; }}
.saran.amber {{ color: var(--amber-tua); }}
/* Grafik Altair muncul dari kiri (seperti batang yang tumbuh); tooltip Vega bergaya kartu */
[data-testid="stVegaLiteChart"] {{ animation: buka .8s .1s both cubic-bezier(.2,.8,.2,1); }}
#vg-tooltip-element {{ font-family: {FONT} !important; font-size: 12px !important; color: var(--ink) !important; background: #fff !important;
  border: 1px solid var(--line) !important; border-radius: 12px !important; padding: 8px 12px !important;
  box-shadow: 0 6px 18px rgba(30,60,120,.12) !important; }}
#vg-tooltip-element td.key {{ color: var(--muted) !important; font-weight: 500 !important; padding-right: 10px !important; }}
#vg-tooltip-element td.value {{ font-family: {FONT_JUDUL} !important; font-weight: 600 !important; }}

/* ---------- Tile statistik */
.tile-label {{ display: flex; align-items: center; justify-content: space-between; color: var(--muted); font-size: .88rem; font-weight: 500; }}
.tile-ikon {{ width: 28px; height: 28px; border-radius: 8px; display: grid; place-items: center; background: var(--latar); }}
.tile-ikon svg {{ width: 16px; height: 16px; }}
.tile-angka {{ font-family: {FONT_JUDUL}; font-weight: 700; font-size: 2.3rem; line-height: 1; letter-spacing: -0.03em; margin: 14px 0 10px; color: var(--ink); }}
.tile-angka.teks {{ font-size: 1.7rem; line-height: 1.1; overflow-wrap: anywhere; }}
.tile-kaki {{ display: flex; align-items: center; flex-wrap: wrap; gap: 6px 8px; color: var(--muted); font-size: .82rem; }}
.tile-gelap .tile-angka {{ color: var(--aksen); }}
.chip {{ display: inline-flex; align-items: center; gap: 4px; border-radius: 6px; padding: 2px 8px; font-size: .78rem; font-weight: 600; }}
.chip-hijau, .chip-lime {{ background: var(--aksen-lembut); color: var(--aksen-tua); }}
.chip-amber {{ background: var(--amber-lembut); color: var(--amber-tua); }}
.chip-netral {{ background: var(--latar); color: var(--muted); }}

/* ---------- Metrik IT vs pasar (Ringkasan) */
.metrik .m-label {{ color: var(--muted); font-size: .88rem; font-weight: 500; }}
.metrik .m-angka {{ font-family: {FONT_JUDUL}; font-weight: 700; font-size: 2.5rem; line-height: 1; letter-spacing: -0.035em; margin: 12px 0 8px; color: var(--ink); }}
.metrik .m-kalimat {{ font-size: .9rem; line-height: 1.45; color: var(--ink); min-height: 2.6em; }}
.metrik .m-kalimat b.naik {{ color: var(--aksen-tua); }}
.metrik .m-kalimat b.turun {{ color: var(--amber-tua); }}
.dumbbell {{ position: relative; height: 22px; margin: 16px 0 6px; }}
.dumbbell .rel {{ position: absolute; left: 0; right: 0; top: 10px; height: 2px; background: #ECEEF2; border-radius: 2px; }}
.dumbbell .ruas {{ position: absolute; top: 10px; height: 2px; }}
.dumbbell .titik {{ position: absolute; top: 4px; width: 14px; height: 14px; margin-left: -7px; border-radius: 50%; border: 2px solid #fff; box-shadow: 0 0 0 1px rgba(11,18,32,.08); }}
.dumbbell-kaki {{ display: flex; justify-content: space-between; font-size: .78rem; color: var(--muted); }}
.dumbbell-kaki i {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; vertical-align: 0; }}
.proporsi {{ display: flex; height: 8px; border-radius: 4px; overflow: hidden; margin: 18px 0 8px; background: {NETRAL_BAR}; }}

/* ---------- Tombol */
.stButton button, .stFormSubmitButton button {{ border-radius: 10px; min-height: 42px; padding: 0 18px; font-weight: 600;
  transition: background .18s ease-out, border-color .18s ease-out, transform .12s ease-out; }}
[data-testid="stBaseButton-primary"] {{ background: var(--aksen) !important; border-color: var(--aksen) !important; color: #fff !important;
  box-shadow: 0 1px 2px rgba(79, 91, 213, .25); }}
[data-testid="stBaseButton-primary"]:hover {{ background: var(--aksen-tua) !important; border-color: var(--aksen-tua) !important; }}
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-primary"] span {{ color: #fff !important; }}
[data-testid="stBaseButton-secondary"] {{ background: #fff !important; border: 1px solid var(--line) !important; color: var(--ink) !important; }}
[data-testid="stBaseButton-secondary"]:hover {{ background: var(--latar) !important; border-color: #CDD2DA !important; }}
.stButton button:active {{ transform: translateY(1px); }}

/* ---------- Input */
.stTextArea textarea, .stTextInput input {{ font-size: .95rem; line-height: 1.55; }}
[data-baseweb="textarea"], [data-baseweb="input"], [data-baseweb="select"] > div {{ border-radius: 10px !important; }}
[data-testid="stWidgetLabel"] p {{ font-weight: 600; color: var(--ink); font-size: .85rem; }}

/* ---------- Hasil prediksi */
.hasil-label {{ font-family: {FONT_JUDUL}; font-weight: 700; font-size: 2.8rem; line-height: 1; color: var(--aksen); letter-spacing: -0.03em; }}
.hasil-label.non {{ color: var(--amber-tua); }}
.meter {{ height: 8px; border-radius: 999px; background: #ECEEF2; position: relative; margin: 18px 0 8px; }}
.meter i {{ position: absolute; inset: 0 auto 0 0; min-width: 8px; border-radius: 999px; background: var(--aksen); }}
.meter i.non {{ background: var(--amber); }}
.meter b {{ position: absolute; top: -5px; width: 2px; height: 18px; background: var(--ink); border-radius: 2px; }}
.meter-kaki {{ display: flex; justify-content: space-between; font-size: .8rem; color: var(--muted); }}
.hasil-teks {{ margin: 14px 0 0; font-size: .92rem; line-height: 1.55; color: var(--ink); }}
.rincian {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 12px 0 6px; }}
.rincian div {{ background: var(--latar); border-radius: 10px; padding: 10px 12px; }}
.rincian span {{ display: block; color: var(--muted); font-size: .8rem; }}
.rincian b {{ font-family: {FONT_JUDUL}; font-size: 1.25rem; color: var(--ink); }}
.rincian .total {{ background: var(--aksen-lembut); }}
.rincian .total.non {{ background: var(--amber-lembut); }}
.coba {{ color: var(--muted); font-size: .84rem; margin: 0; }}

/* ---------- Daftar lowongan mirip */
.hasil-mirip {{ display: flex; flex-direction: column; gap: 8px; margin: 12px 0 10px; }}
.baris-mirip {{ display: grid; grid-template-columns: 32px 1fr 150px; gap: 14px; align-items: center; background: #fff;
  border: 1px solid var(--line); border-radius: 12px; padding: 12px 16px; }}
.baris-mirip .no {{ width: 28px; height: 28px; border-radius: 8px; background: var(--latar); display: grid; place-items: center;
  font-weight: 700; font-size: .82rem; color: var(--ink); }}
.baris-mirip b {{ display: block; color: var(--ink); font-size: .95rem; }}
.baris-mirip span {{ color: var(--muted); font-size: .82rem; }}
.skor {{ font-size: .8rem; color: var(--muted); text-align: right; }}
.skor .bar {{ height: 6px; border-radius: 999px; background: #ECEEF2; margin-top: 6px; overflow: hidden; }}
.skor .bar i {{ display: block; height: 100%; border-radius: 999px; background: var(--aksen); }}
.dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }}

/* ---------- Paket skill */
.kalimat {{ background: var(--latar); border-radius: 12px; padding: 14px 16px; font-size: .92rem; line-height: 1.55; color: var(--ink); }}
.kalimat b {{ color: var(--aksen-tua); font-weight: 650; }}

/* ---------- Catatan, alert, tabel */
.catatan {{ color: var(--muted); font-size: .84rem; line-height: 1.5; }}
.catatan-kartu {{ display: flex; gap: 12px; align-items: flex-start; }}
.catatan-kartu .tile-ikon {{ flex: none; background: var(--aksen-lembut); }}
.catatan-kartu p {{ margin: 0; color: var(--ink); font-size: .9rem; line-height: 1.55; max-width: 74ch; }}
[data-testid="stAlert"] {{ border-radius: 12px; }}
[data-testid="stDataFrame"] {{ border-radius: 12px; overflow: hidden; }}
.kaki-hal {{ color: var(--muted); font-size: .8rem; text-align: center; margin-top: 24px; }}
.kaki-hal a {{ color: var(--aksen-tua); }}

/* ---------- Ringkasan: header foto, peta, animasi */
/* Ukuran header SAMA di semua halaman: tinggi 340px, padding 36px 40px, judul 2.5rem.
   Ringkasan menyisakan 104px di bawah untuk kartu metrik yang menimpa tepi foto. */
.hero {{ position: relative; border-radius: 20px; overflow: hidden; height: 340px; padding: 36px 40px 104px; color: #fff;
  background: rgb({_HERO}) url("app/static/img/jakarta-sudirman.jpg") center 38% / cover; margin-top: 10px; }}
.hero::before {{ content: ""; position: absolute; inset: 0; background: linear-gradient(90deg, rgba({_HERO}, .93) 0%,
  rgba({_HERO}, .74) 46%, rgba({_HERO}, .22) 100%); }}
.hero > * {{ position: relative; }}
.hero h1 {{ color: #fff !important; font-size: 2.5rem; font-weight: 800; line-height: 1.1; margin: 0; max-width: 880px; letter-spacing: -0.03em; animation: naik .6s both cubic-bezier(.2,.8,.2,1); }}
.hero p {{ color: #F4F6FF; font-size: 1rem; line-height: 1.55; margin: 10px 0 0; max-width: 84ch; animation: naik .6s .08s both cubic-bezier(.2,.8,.2,1); }}
.st-key-baris-metrik {{ margin-top: -84px; position: relative; z-index: 2; padding: 0 22px; }}
.st-key-baris-metrik [class*="st-key-kartu"] {{ animation: naik .6s both cubic-bezier(.2,.8,.2,1); }}
.st-key-baris-metrik [data-testid="stColumn"]:nth-child(2) [class*="st-key-kartu"] {{ animation-delay: .07s; }}
.st-key-baris-metrik [data-testid="stColumn"]:nth-child(3) [class*="st-key-kartu"] {{ animation-delay: .14s; }}
.st-key-baris-metrik [data-testid="stColumn"]:nth-child(4) [class*="st-key-kartu"] {{ animation-delay: .21s; }}
.lg-peta {{ font-size: .78rem; color: var(--muted); }}
.lg-judul {{ font-weight: 600; color: var(--muted); margin-bottom: 6px; }}
.lg-badan {{ display: flex; gap: 6px; height: 220px; margin-bottom: 12px; }}
.lg-bar {{ width: 12px; border-radius: 3px; }}
.lg-tik {{ position: relative; flex: 1; }}
.lg-tik span {{ position: absolute; left: 0; transform: translateY(50%); font-variant-numeric: tabular-nums; }}
.lg-kotak {{ display: flex; align-items: center; gap: 6px; margin-top: 6px; line-height: 1.3; }}
.lg-kotak i {{ width: 12px; height: 12px; border-radius: 3px; border: 1px solid #C9D1DE; flex: none; }}
/* Kartu dalam satu baris sama tinggi (grafik dan kartu sejajar) */
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] > [class*="st-key-kartu"]) {{ align-items: stretch; }}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"]:has(> [data-testid="stLayoutWrapper"]:only-child > [class*="st-key-kartu"]) {{ height: 100%; }}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:only-child:has(> [class*="st-key-kartu"]) {{ height: 100%; }}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:only-child > [class*="st-key-kartu"] {{ height: 100%; }}
.paket {{ display: flex; flex-direction: column; gap: 8px; height: 100%; }}
.paket-angka {{ font-family: {FONT_JUDUL}; font-weight: 700; font-size: 2rem; line-height: 1; color: var(--aksen); letter-spacing: -0.03em; }}
.kalimat-paket {{ margin: 0; font-size: .92rem; line-height: 1.5; color: var(--ink); flex: 1; }}
.kalimat-paket b {{ color: var(--aksen-tua); font-weight: 650; }}
.paket .chip {{ align-self: flex-start; }}
/* ---------- Header halaman (Cek, Peran, Paket, Mirip): kartu biru gradien, lingkaran dekoratif */
[class*="st-key-hero-hal"] {{ position: relative; overflow: hidden; border-radius: 20px; height: 340px !important; min-height: 340px; padding: 36px 40px 30px; margin-top: 10px; color: #fff;
  background: rgb({_HERO}) center / cover no-repeat; box-shadow: 0 10px 30px rgba({_HERO}, .22); }}
[class*="st-key-hero-hal"]::before {{ content: ""; position: absolute; inset: 0; pointer-events: none;
  background: linear-gradient(90deg, rgba({_HERO}, .94) 0%, rgba({_HERO}, .78) 48%, rgba({_HERO}, .3) 100%); }}
[class*="st-key-hero-hal"] > * {{ position: relative; z-index: 1; }}
{_CSS_FOTO}/* teks di atas, kontrol (pilihan/filter) selalu di dasar header */
[class*="st-key-hero-hal"] > [data-testid="stElementContainer"]:first-child {{ flex: 1 1 auto; }}
[class*="st-key-hero-hal"] {{ gap: 18px; }}
[class*="st-key-hero-hal"] [data-testid="stHorizontalBlock"], [class*="st-key-hero-hal"] [class*="st-key-pill"] {{ margin-top: 12px; }}
.hh {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 20px; }}
.tips {{ margin-top: 6px; padding: 14px 16px; background: var(--latar); border-radius: 12px; font-size: .86rem; color: var(--ink); line-height: 1.5; }}
.tips b {{ display: block; margin-bottom: 4px; }}
.tips li {{ margin-left: 18px; color: var(--muted); }}
.hh h1 {{ color: #fff !important; font-size: 2.5rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1; margin: 0;
  animation: naik .55s both cubic-bezier(.2,.8,.2,1); }}
.hh p {{ color: #F4F6FF; font-size: 1rem; line-height: 1.55; margin: 10px 0 0; max-width: 62ch; }}
.hh-chip {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.hh-chip span {{ font-size: .82rem; font-weight: 600; color: #fff; background: rgba(255,255,255,.14); border-radius: 999px; padding: 6px 12px; }}
.hh-chip b {{ color: #fff; }}
[class*="st-key-hero-hal"] [data-testid="stWidgetLabel"] p {{ color: #fff !important; }}
[class*="st-key-hero-hal"] [class*="st-key-pill"] [role="radiogroup"] {{ background: rgba(255,255,255,.14); }}
[class*="st-key-hero-hal"] [class*="st-key-pill"] [role="radiogroup"] label p {{ color: #fff; }}
[class*="st-key-hero-hal"] [class*="st-key-pill"] [role="radiogroup"] label:has(input:checked) {{ background: #fff; }}
[class*="st-key-hero-hal"] [class*="st-key-pill"] [role="radiogroup"] label:has(input:checked) p {{ color: var(--aksen-tua); }}
[class*="st-key-hero-hal"] :focus-visible {{ outline-color: #fff !important; }}
/* Animasi yang membawa arti: meter keyakinan terisi, paket terkuat muncul berurutan, hasil mirip muncul sesuai peringkat */
.meter i {{ transform-origin: left; animation: tumbuh .9s .15s both cubic-bezier(.2,.8,.2,1); }}
[class*="st-key-kartu-paket-"] {{ animation: naik .5s both cubic-bezier(.2,.8,.2,1); }}
.st-key-kartu-paket-1 {{ animation-delay: .08s; }}
.st-key-kartu-paket-2 {{ animation-delay: .16s; }}
.baris-mirip {{ animation: naik .45s both cubic-bezier(.2,.8,.2,1); }}
.baris-mirip:nth-child(2) {{ animation-delay: .06s; }}
.baris-mirip:nth-child(3) {{ animation-delay: .12s; }}
.baris-mirip:nth-child(4) {{ animation-delay: .18s; }}
.baris-mirip:nth-child(5) {{ animation-delay: .24s; }}
.skor .bar i {{ transform-origin: left; animation: tumbuh .8s .3s both cubic-bezier(.2,.8,.2,1); }}
.kota-baris {{ display: grid; grid-template-columns: 1fr 56px; gap: 8px; align-items: center; padding: 10px 0; border-top: 1px solid #EEF0F6; font-size: .9rem; }}
.kota-baris b.n {{ font-family: {FONT_JUDUL}; font-size: 1.1rem; text-align: right; }}
.kota-baris .rel {{ height: 6px; border-radius: 3px; background: #EEF1FA; margin-top: 6px; overflow: hidden; }}
.kota-baris .rel i {{ display: block; height: 6px; border-radius: 3px; background: var(--aksen); }}
.bar, .proporsi i, .kota-baris .rel i, .dumbbell .ruas {{ transform-origin: left; animation: tumbuh .9s .25s both cubic-bezier(.2,.8,.2,1); }}
@keyframes naik {{ from {{ opacity: 0; transform: translateY(14px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes buka {{ from {{ clip-path: inset(0 100% 0 0); }} to {{ clip-path: inset(0 0 0 0); }} }}
@keyframes tumbuh {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}

@media (max-width: 900px) {{
  [data-testid="stMainBlockContainer"] {{ padding: 4px 16px 40px; }}
  .st-key-topbar [data-testid="stHorizontalBlock"] {{ flex-direction: column; align-items: stretch; gap: 4px; }}
  .st-key-topbar [data-testid="stColumn"] {{ width: 100% !important; flex: 1 1 auto !important; min-width: 0; max-width: 100%; min-height: 0; }}
  .st-key-nav-wadah, .st-key-nav {{ min-width: 0; max-width: 100%; }}
  .st-key-nav [role="radiogroup"] {{ flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; max-width: 100%; gap: 20px; }}
  .st-key-nav [role="radiogroup"] label {{ flex: none; padding: 12px 0; }}
  .brand {{ padding-top: 8px; }}
  .brand small {{ display: none; }}
  .data-pill {{ justify-content: flex-start; }}
  .hero {{ padding: 26px 20px 96px; height: auto; }}
  [class*="st-key-hero-hal"] {{ padding: 26px 20px; border-radius: 20px; height: auto !important; min-height: 0; }}
  .hh {{ flex-direction: column; gap: 10px; }}
  [class*="st-key-hero-hal"]::before, .hero::before {{ background: rgba({_HERO}, .86); }}  /* teks melebar penuh di layar sempit */
  .hh h1 {{ font-size: 1.8rem; }}
  .hero h1 {{ font-size: 1.8rem; }}
  .st-key-baris-metrik {{ margin-top: -72px; padding: 0 8px; }}
  .tile-angka, .metrik .m-angka {{ font-size: 2.1rem; }}
  .baris-mirip {{ grid-template-columns: 28px 1fr; }}
  .baris-mirip .skor {{ grid-column: 2; text-align: left; }}
  .rincian {{ grid-template-columns: 1fr; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""

IKON = {  # Material Symbols (Apache 2.0), path 24x24
    "kode": "M8 18 2 12l6-6 1.4 1.4L4.825 12 9.4 16.6Zm8 0-1.4-1.4 4.575-4.6L14.6 7.4 16 6l6 6Z",
    "kantor": "M4 21q-.825 0-1.412-.587T2 19V8q0-.825.588-1.412T4 6h4V4q0-.825.588-1.412T10 2h4q.825 0 1.413.588T16 4v2h4q.825 0 1.413.588T22 8v11q0 .825-.587 1.413T20 21Zm6-15h4V4h-4Z",
    "topi": "M12 21 5 17.2v-6L1 9l11-6 11 6v8h-2v-6.9l-2 1.1v6Zm0-8.3L18.85 9 12 5.3 5.15 9Z",
    "rumah": "M4 21V9l8-6 8 6v12h-6v-7h-4v7Z",
    "data": "M12 21q-3.775 0-6.387-1.162T3 17V7q0-1.65 2.638-2.825T12 3q3.725 0 6.363 1.175T21 7v10q0 1.675-2.613 2.838T12 21Zm0-12q2.225 0 4.475-.638T19 7q-.275-.725-2.512-1.363T12 5q-2.275 0-4.462.638T5 7q.35.75 2.55 1.375T12 9Zm0 5q1.05 0 2.025-.1t1.863-.288q.887-.187 1.675-.462T19 12.525v-3q-.65.35-1.437.625t-1.675.463q-.888.187-1.863.287T12 11q-1.05 0-2.05-.1t-1.888-.288q-.887-.187-1.662-.462T5 9.525v3q.625.35 1.4.625t1.663.463Q8.95 13.8 9.95 13.9T12 14Z",
    "naik": "m3.4 18-1.4-1.4 7.4-7.45 4 4L18.6 8H16V6h6v6h-2V9.4L13.4 16l-4-4Z",
    "saring": "M10 18v-2h4v2Zm-4-5v-2h12v2ZM3 8V6h18v2Z",
    "info": "M11 17h2v-6h-2Zm1-8q.425 0 .713-.288T13 8q0-.425-.288-.712T12 7q-.425 0-.712.288T11 8q0 .425.288.713T12 9Zm0 13q-2.075 0-3.9-.788t-3.175-2.137q-1.35-1.35-2.137-3.175T2 12q0-2.075.788-3.9t2.137-3.175q1.35-1.35 3.175-2.137T12 2q2.075 0 3.9.788t3.175 2.137q1.35 1.35 2.138 3.175T22 12q0 2.075-.788 3.9t-2.137 3.175q-1.35 1.35-3.175 2.138T12 22Z",
    "kota": "M3 21V7h6V3h12v18Zm2-2h2v-2H5Zm0-4h2v-2H5Zm0-4h2V9H5Zm6 8h2v-2h-2Zm0-4h2v-2h-2Zm0-4h2V9h-2Zm0-4h2V5h-2Zm4 12h2v-2h-2Zm0-4h2v-2h-2Zm0-4h2V9h-2Zm0-4h2V5h-2Z",
}


def ikon(nama: str, warna: str = INK) -> str:
    return f'<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="{warna}" d="{IKON[nama]}"/></svg>'


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header_halaman(judul: str, sub: str, key: str, chip: list[str] | None = None):
    """Kartu header biru untuk halaman selain Ringkasan; mengembalikan container agar kontrol halaman (pilihan,
    filter) bisa ditaruh di dalamnya. `chip` = HTML pendek yang sudah di-escape pemanggil."""
    wadah = st.container(key=f"hero-hal-{key}")
    wadah.markdown(f'<div class="hh"><div><h1>{esc(judul)}</h1><p>{esc(sub)}</p></div></div>', unsafe_allow_html=True)
    if chip:   # elemen terpisah agar, seperti kontrol di halaman lain, berada di dasar header
        wadah.markdown(f'<div class="hh-chip">{"".join(f"<span>{c}</span>" for c in chip)}</div>', unsafe_allow_html=True)
    return wadah


def judul_kartu(judul: str, sub: str | None = None) -> None:
    st.markdown(f'<p class="kartu-judul">{esc(judul)}</p>' + (f'<p class="kartu-sub">{esc(sub)}</p>' if sub else ""),
                unsafe_allow_html=True)


def tile(label: str, nilai: str, kaki_html: str, ikon_nama: str, gelap: bool = False, key: str = "",
         teks: bool = False) -> None:
    """Kartu statistik. `gelap=True` = tile utama halaman: angka berwarna aksen."""
    wadah = st.container(key=("gelap-" if gelap else "kartu-") + "tile-" + key)
    wadah.markdown(
        f'<div class="{"tile-gelap" if gelap else ""}">'
        f'<div class="tile-label"><span>{esc(label)}</span><span class="tile-ikon">{ikon(ikon_nama, AKSEN)}</span></div>'
        f'<div class="tile-angka{" teks" if teks else ""}">{esc(nilai)}</div><div class="tile-kaki">{kaki_html}</div></div>',
        unsafe_allow_html=True)


def rasio_teks(it: float, pasar: float) -> tuple[str, bool]:
    """('3,1×', True) bila IT lebih tinggi dari pasar; ('2,7×', False) bila lebih rendah."""
    if it <= 0 or pasar <= 0:
        return "-", it >= pasar
    return (angka(it / pasar, 1) if it >= pasar else angka(pasar / it, 1)) + "×", it >= pasar


def metrik(label: str, it: float, pasar: float, kalimat_html: str, key: str, warna: str = AKSEN) -> None:
    """Kartu metrik IT vs pasar: angka IT besar, kalimat pembanding, dan dumbbell (titik IT vs titik pasar).

    `warna=AMBER` untuk ciri yang merugikan pencari kerja (misalnya IT lebih jarang terbuka untuk fresh graduate)."""
    kiri, kanan = sorted([it, pasar])
    st.container(key=f"kartu-metrik-{key}").markdown(
        f'<div class="metrik"><div class="m-label">{esc(label)}</div><div class="m-angka">{persen(it)}</div>'
        f'<div class="m-kalimat">{kalimat_html}</div>'
        f'<div class="dumbbell" role="img" aria-label="IT {persen(it)}, semua lowongan {persen(pasar)}"><div class="rel"></div>'
        f'<div class="ruas" style="left:{kiri:.1f}%;width:{kanan - kiri:.1f}%;background:{warna}"></div>'
        f'<div class="titik" style="left:{pasar:.1f}%;background:{NETRAL_TUA}"></div>'
        f'<div class="titik" style="left:{it:.1f}%;background:{warna}"></div></div>'
        f'<div class="dumbbell-kaki"><span><i style="background:{warna}"></i>IT {persen(it)}</span>'
        f'<span><i style="background:{NETRAL_TUA}"></i>semua lowongan {persen(pasar)}</span></div></div>',
        unsafe_allow_html=True)


def metrik_proporsi(label: str, nilai: float, kalimat_html: str, key: str) -> None:
    """Kartu metrik proporsi (porsi IT): angka besar, kalimat, dan batang 100%."""
    st.container(key=f"kartu-metrik-{key}").markdown(
        f'<div class="metrik"><div class="m-label">{esc(label)}</div><div class="m-angka">{persen(nilai)}</div>'
        f'<div class="m-kalimat">{kalimat_html}</div>'
        f'<div class="proporsi" role="img" aria-label="IT {persen(nilai)} dari semua lowongan">'
        f'<i style="width:{nilai:.1f}%;background:{AKSEN}"></i></div>'
        f'<div class="dumbbell-kaki"><span><i style="background:{AKSEN}"></i>IT</span>'
        f'<span><i style="background:{NETRAL_BAR}"></i>bidang lain</span></div></div>',
        unsafe_allow_html=True)


# ---------------------------------------------------------------- Grafik (Altair)
def gaya(chart: alt.Chart, tinggi: int) -> alt.Chart:
    """Gaya grafik bersama: tanpa grid dan garis sumbu, label kecil, legenda ringkas."""
    return (chart.properties(height=tinggi, background="transparent", padding={"left": 2, "right": 8, "top": 4, "bottom": 2})
            .configure(font=FONT, locale={"number": {"decimal": ",", "thousands": ".", "grouping": [3],
                                                      "currency": ["Rp", ""]}})
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, labelFontSize=11.5, titleFontSize=11.5, titleFontWeight=500,
                            grid=False, domain=False, ticks=False, labelPadding=8)
            .configure_legend(labelColor=MUTED, labelFontSize=11.5, symbolType="square", symbolSize=70, orient="top",
                              direction="horizontal", title=None, labelLimit=0, padding=0, offset=10)
            .configure_axisY(grid=False))


def sumbu_sorot(sorot: set | None, label_limit: int = 170) -> alt.Axis:
    """Sumbu kategori: nama yang disorot gelap, sisanya diredupkan."""
    if not sorot:
        return alt.Axis(labelLimit=label_limit, labelColor=INK)
    daftar = "[" + ",".join("'" + str(s).replace("'", "\\'") + "'" for s in sorted(sorot)) + "]"
    cocok = f"indexof({daftar}, datum.value) >= 0"
    return alt.Axis(labelLimit=label_limit, labelFontWeight=alt.ExprRef(f"{cocok} ? 700 : 400"),
                    labelColor=alt.ExprRef(f"{cocok} ? '{INK}' : '{MUTED}'"))


def tampil(chart: alt.Chart, alt_text: str) -> None:
    st.altair_chart(chart, width="stretch", theme=None, alt=alt_text)


def bar_horizontal(df: pd.DataFrame, kat: str, nilai: str, sorot: set | None = None, fmt: str = ",.0f",
                   label_nilai: str | None = None, tooltip: list | None = None, judul_nilai: str = "",
                   tinggi: int | None = None, warna: str = AKSEN, garis: float | None = None,
                   garis_label: str | None = None) -> alt.Chart:
    """Batang mendatar ringkas: tanpa sumbu angka dan grid, batang 14px sudut 2px, angka langsung di ujung
    batang (tebal dan berwarna untuk kategori yang disorot, abu untuk lainnya). `sorot=None` = semua disorot."""
    d = df.copy().reset_index(drop=True)
    d["_sorot"] = [sorot is None or k in sorot for k in d[kat]]
    d["_warna"] = [warna if s else NETRAL_BAR for s in d["_sorot"]]
    d["_label"] = d[label_nilai] if label_nilai else d[nilai].map(lambda v: angka(v))
    puncak = float(max(d[nilai].max(), garis or 0, 1e-9))
    skala = alt.Scale(domain=[0, puncak * 1.32], nice=False)
    basis = alt.Chart(d).encode(y=alt.Y(f"{kat}:N", sort=list(d[kat]), title=None, axis=sumbu_sorot(sorot)))
    batang = basis.mark_bar(cornerRadius=2, size=14).encode(
        x=alt.X(f"{nilai}:Q", title=judul_nilai or None, axis=None, scale=skala),
        color=alt.Color("_warna:N", scale=None),
        tooltip=tooltip or [alt.Tooltip(f"{kat}:N", title="Kategori"), alt.Tooltip(f"{nilai}:Q", format=fmt, title="Nilai")])
    tebal = basis.transform_filter("datum._sorot").mark_text(align="left", dx=6, fontSize=11.5, font=FONT_JUDUL,
                                                             fontWeight=700, color=warna if sorot else INK).encode(
        x=alt.X(f"{nilai}:Q", scale=skala), text="_label:N")
    redup = basis.transform_filter("!datum._sorot").mark_text(align="left", dx=6, fontSize=11.5, font=FONT_JUDUL,
                                                              fontWeight=400, color=MUTED).encode(
        x=alt.X(f"{nilai}:Q", scale=skala), text="_label:N")
    lapisan = batang + tebal + redup
    if garis is not None:
        g_df = pd.DataFrame({"g": [garis], "t": [garis_label or f"rata-rata {persen(garis)}"]})
        aturan = alt.Chart(g_df).mark_rule(color=INK, strokeDash=[3, 3], strokeWidth=1, opacity=.55).encode(
            x=alt.X("g:Q", scale=skala), tooltip=[alt.Tooltip("t:N", title="Garis")])
        label_g = alt.Chart(g_df).mark_text(align="left", dx=4, dy=-4, fontSize=11, color=MUTED, baseline="bottom").encode(
            x=alt.X("g:Q", scale=skala), y=alt.value(0), text="t:N")
        lapisan = lapisan + aturan + label_g
    return gaya(lapisan, tinggi or max(120, 24 * len(d) + (14 if garis is not None else 0)))


def saran(teks_html: str, amber: bool = False) -> None:
    """Baris saran di bawah grafik ('→ ...'); `teks_html` sudah di-escape pemanggil."""
    st.markdown(f'<p class="saran{" amber" if amber else ""}">→ {teks_html}</p>', unsafe_allow_html=True)


def catatan(html_isi: str, key: str) -> None:
    """Kartu catatan dengan ikon info; `html_isi` sudah di-escape oleh pemanggil."""
    st.container(key=f"kartu-catatan-{key}").markdown(
        f'<div class="catatan-kartu"><span class="tile-ikon">{ikon("info", AKSEN_TUA)}</span><p>{html_isi}</p></div>',
        unsafe_allow_html=True)
