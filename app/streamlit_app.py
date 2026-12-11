"""Dashboard "Peta Kerja IT": peta pasar kerja IT dari data lowongan Kalibrr.

Lima halaman:
    1. Ringkasan        : profil pasar kerja (BQ4).
    2. Cek Lowongan IT  : tempel teks -> prediksi IT/Non-IT + probabilitas + kata berpengaruh (BQ1).
    3. Peta Peran IT    : tiga peran, skill pembeda, profil, contoh lowongan (BQ2).
    4. Paket Skill      : rules asosiasi yang bisa difilter per skill (BQ3).
    5. Lowongan Mirip   : 5 lowongan termirip untuk lowongan yang ada atau teks bebas (BQ5).

Dashboard hanya memuat artefak yang sudah disimpan notebook (models/, data/processed/, reports/metrics/);
tidak ada pelatihan ulang saat dashboard dipakai.

Jalankan dari root proyek: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import peta  # noqa: E402
import ui  # noqa: E402
from src.dashboard_data import (MissingArtifactError, filter_rules, it_vs_pasar, load_artifacts,  # noqa: E402
                                market_tables, resolve_dirs, role_examples, similar_jobs)
from src.lokasi import per_provinsi, titik_kota  # noqa: E402
from src.modeling.associate import ATTRIBUTE_PREFIXES, item_label, rule_to_sentence  # noqa: E402
from src.modeling.classify import explain_summary, explain_text, predict_it  # noqa: E402

st.set_page_config(page_title="Peta Kerja IT", page_icon=":material/hub:", layout="wide",
                   initial_sidebar_state="collapsed")
ui.inject_css()

HALAMAN = ["Ringkasan", "Cek Lowongan IT", "Peta Peran IT", "Paket Skill", "Lowongan Mirip"]
CONTOH_IT = ("We are looking for a Backend Developer to build and maintain REST APIs with Python and Django. "
             "Responsibilities: design PostgreSQL database schemas, write unit tests, review code, deploy services "
             "with Docker and CI/CD pipelines. Qualifications: Bachelor degree in Computer Science or Information "
             "Technology, 2 years of experience, familiar with Git, Linux, and agile scrum.")
CONTOH_NON = ("Dicari Sales Executive untuk memasarkan produk kepada pelanggan baru dan menjaga hubungan baik dengan "
              "pelanggan lama. Tanggung jawab: mencapai target penjualan bulanan, melakukan presentasi produk, membuat "
              "laporan kunjungan. Kualifikasi: pendidikan minimal D3, komunikatif, mampu negosiasi, memiliki "
              "kendaraan pribadi dan SIM C.")
CONTOH_AMBIGU = ("Kami mencari IT Support untuk membantu karyawan kantor: instalasi komputer dan printer, troubleshooting "
                 "jaringan, mengelola akun email dan inventaris perangkat. Diutamakan lulusan D3/S1, komunikatif, siap "
                 "bekerja shift.")
CONTOH_MIRIP = ("Data Analyst untuk mengolah data penjualan dengan SQL dan Python, membuat dashboard Power BI, dan menyajikan "
                "insight kepada tim bisnis. Kualifikasi: S1 Statistika, Matematika, atau Sistem Informasi.")


@st.cache_resource(show_spinner="Memuat model dan data...")
def muat(models: str, processed: str, interim: str, metrics: str) -> dict:
    art = load_artifacts(models, processed, interim, metrics)
    # Ringkasan memakai data TERPROSES (lowongan unik setelah dedup 3 lapis), sama dengan data model.
    art["pasar"] = market_tables(art["jobs"])
    art["banding"] = it_vs_pasar(art["jobs"])
    art["titik"] = titik_kota(art["jobs"])
    art["provinsi"] = per_provinsi(art["jobs"])
    art["n_iklan"] = len(art["market"])
    return art


def topbar(art: dict | None) -> str:
    bar = st.container(key="topbar")
    kiri, tengah, kanan = bar.columns([1.3, 4.3, 1.6], vertical_alignment="center")
    kiri.markdown(f'<div class="brand">{ui.LOGO_SVG}<div><b>Peta Kerja IT</b><small>Data mining lowongan Kalibrr</small></div></div>',
                  unsafe_allow_html=True)
    with tengah.container(key="nav-wadah"):
        halaman = st.radio("Halaman", HALAMAN, horizontal=True, label_visibility="collapsed", key="nav")
    if art is not None:
        r = art["pasar"]["ringkas"]
        kanan.markdown(f'<div class="data-pill"><i></i><span><b>{ui.angka(r["n_lowongan"])} lowongan unik</b> · '
                       f'{ui.angka(art["n_iklan"])} iklan · {ui.esc(tanggal_id(r["tanggal_data"]))}</span></div>',
                       unsafe_allow_html=True)
    return halaman


BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober",
         "November", "Desember"]


def tanggal_id(iso: str) -> str:
    try:
        t = pd.Timestamp(iso)
        return f"{t.day} {BULAN[t.month - 1]} {t.year}"
    except (ValueError, TypeError):
        return str(iso)


# ====================================================================== 1. Ringkasan
JABODETABEK = {"DKI Jakarta", "Tangerang", "Tangerang Selatan", "Bekasi", "Depok", "Bogor"}   # nama dasar kota_grup

def urutan_bidang(fungsi: pd.Series, nama: str = "IT and Software") -> int | None:
    return list(fungsi.index).index(nama) + 1 if nama in fungsi.index else None


def halaman_ringkasan(art: dict) -> None:
    p, b = art["pasar"], art["banding"]
    r = p["ringkas"]
    jobs = art["jobs"]
    it_jobs = jobs[jobs.is_it == 1]
    urut_it = urutan_bidang(p["fungsi"])
    satu_dari = round(100 / r["persen_it"]) if r["persen_it"] else 0
    per_sepuluh = round(b["jakarta"][0] / 10)
    fresh_rasio, fresh_lebih = ui.rasio_teks(*b["fresh"])

    # ---- Header foto + temuan utama
    judul = (f"1 dari {satu_dari} lowongan unik adalah IT, dan {per_sepuluh} dari 10 di antaranya ada di Jakarta."
             if satu_dari else "Belum ada lowongan IT pada data ini.")
    sub = (f"{ui.angka(r['n_it'])} lowongan IT dari {ui.angka(r['n_lowongan'])} lowongan unik Kalibrr per "
           f"{tanggal_id(r['tanggal_data'])}, dari {ui.angka(art['n_iklan'])} iklan (iklan ganda hanya dihitung sekali). "
           + (f"IT adalah bidang terbesar ke-{urut_it}, " if urut_it else "")
           + f"tetapi {fresh_rasio} lebih {'jarang' if not fresh_lebih else 'sering'} terbuka untuk lulusan baru.")
    st.markdown(f'<div class="hero"><h1>{ui.esc(judul)}</h1><p>{ui.esc(sub)}</p></div>', unsafe_allow_html=True)

    # ---- Empat metrik IT vs semua lowongan (menimpa tepi foto)
    with st.container(key="baris-metrik"):
        c = st.columns(4)
        with c[0]:
            ui.metrik_proporsi("Porsi lowongan IT", r["persen_it"],
                               f'{ui.angka(r["n_it"])} dari {ui.angka(r["n_lowongan"])} lowongan unik'
                               + (f', <b class="naik">bidang terbesar ke-{urut_it}</b>.' if urut_it else "."), key="porsi")
        kartu = [(c[1], "Berlokasi di Jakarta", "jakarta", "terpusat"), (c[2], "Terbuka fresh graduate", "fresh", "sempit"),
                 (c[3], "Hybrid atau WFH", "fleksibel", "fleksibel")]
        for kol, label, k, kata in kartu:
            it, pasar = b[k]
            rasio, lebih = ui.rasio_teks(it, pasar)
            if k == "fresh":
                kata, merugikan = ("lebih sempit", True) if not lebih else ("lebih terbuka", False)
            else:
                kata, merugikan = (f"lebih {kata}" if lebih else "lebih rendah"), False
            with kol:
                ui.metrik(label, it, pasar, f'<b class="{"turun" if merugikan else "naik"}">{rasio} {kata}</b> dibanding '
                          f'semua lowongan ({ui.persen(pasar)}).', key=k, warna=ui.AMBER if merugikan else ui.AKSEN)

    # ---- Peta + daftar kota
    kiri, kanan = st.columns([2.1, 1])
    with kiri.container(key="kartu-peta"):
        n_jabo = int(it_jobs.kota_grup.isin(JABODETABEK).sum())
        ui.judul_kartu(f"{ui.persen(n_jabo / max(len(it_jobs), 1) * 100)} lowongan IT ada di Jabodetabek",
                       "Warna provinsi = porsi atau jumlah lowongan IT. Arahkan kursor ke provinsi untuk angka lengkap.")
        titik = art["titik"]
        with st.container(key="pill-wilayah-peta"):
            wilayah = st.radio("Perbesar ke pulau", peta.WILAYAH, horizontal=True, label_visibility="collapsed", key="wilayah_peta")
        with st.container(key="pill-ukuran-peta"):
            ukuran = st.radio("Ukuran peta", peta.UKURAN, horizontal=True, label_visibility="collapsed", key="ukuran_peta")
        grafik, legenda = peta.choropleth(art["provinsi"], ukuran=ukuran, wilayah=wilayah, tinggi=400, tinta=ui.INK)
        kol_peta, kol_legenda = st.columns([6, 1], vertical_alignment="center")
        with kol_peta:
            ui.tampil(ui.gaya(grafik, 400), f"Peta choropleth {ukuran.lower()} per provinsi, tampilan {wilayah}")
        kol_legenda.markdown(legenda, unsafe_allow_html=True)
        st.markdown('<p class="catatan">Zoom memperlihatkan provinsi di pulau terpilih; Timor = provinsi Nusa Tenggara Timur. '
                    'Arahkan kursor ke provinsi untuk angka persis.</p>', unsafe_allow_html=True)
        dua = titik[titik.it > 0].sort_values(["it", "n"], ascending=False).head(2)
        if len(dua) == 2:
            ui.saran(f'Fokus pencarian di {ui.esc(dua.iloc[0].kota.replace("DKI ", ""))} dan {ui.esc(dua.iloc[1].kota)}: '
                     f'{ui.angka(int(dua.it.sum()))} dari {ui.angka(len(it_jobs))} lowongan IT ada di dua kota ini.')
    with kanan.container(key="kartu-kota-it"):
        per_kota = titik[titik.it > 0].sort_values(["it", "n"], ascending=False)
        if per_kota.empty:
            ui.judul_kartu("Belum ada lowongan IT")
        else:
            top = per_kota.iloc[0]
            ui.judul_kartu(f"{ui.angka(top.it)} dari {ui.angka(len(it_jobs))} lowongan IT di {top.kota.replace('DKI ', '')}",
                           "Jumlah lowongan IT per kota")
            tampil, sisa = per_kota.head(4), per_kota.iloc[4:]
            baris = [(row.kota, int(row.it)) for row in tampil.itertuples()]
            if len(sisa):
                baris.append((f"{len(sisa)} kota lain", int(sisa.it.sum())))
            puncak = max(n for _, n in baris)
            st.markdown("".join(
                f'<div class="kota-baris"><div><b style="font-weight:600">{ui.esc(nama)}</b><div class="rel">'
                f'<i style="width:{n / puncak * 100:.0f}%;animation-delay:{0.3 + i * 0.08:.2f}s"></i></div></div>'
                f'<b class="n">{ui.angka(n)}</b></div>' for i, (nama, n) in enumerate(baris)), unsafe_allow_html=True)

    # ---- Bidang dan lulusan baru
    kiri, kanan = st.columns([1.15, 1])
    with kiri.container(key="kartu-bidang"):
        f = p["fungsi"].head(10).rename_axis("bidang").reset_index(name="n")
        f["bidang"] = f.bidang.map(ui.label_bidang)
        f["persen"] = f.n / r["n_lowongan"] * 100
        f["label"] = [f"{ui.angka(n)}  ·  {ui.persen(s)}" for n, s in zip(f.n, f.persen)]
        ui.judul_kartu(f"IT bidang terbesar ke-{urut_it} dari {len(p['fungsi'])}" if urut_it else "Lowongan per bidang",
                       "10 bidang dengan lowongan unik terbanyak; IT disorot")
        ui.tampil(ui.bar_horizontal(f, "bidang", "n", sorot={ui.BIDANG_IT}, label_nilai="label",
                                    tooltip=[alt.Tooltip("bidang:N", title="Bidang"), alt.Tooltip("n:Q", title="Lowongan"),
                                             alt.Tooltip("persen:Q", title="Persen", format=".1f")]),
                  "Batang horizontal jumlah lowongan unik untuk 10 bidang terbanyak")
        if urut_it:
            atas = ui.label_bidang(p["fungsi"].index[0]) if urut_it > 1 else None
            ui.saran(f'IT menyumbang {ui.persen(r["persen_it"])} lowongan unik'
                     + (f', peluang terbesar setelah {ui.esc(atas)}.' if atas else ', bidang dengan lowongan terbanyak.'))
    with kanan.container(key="kartu-fresh"):
        fr = p["fresh"].rename_axis("bidang").reset_index()
        posisi = urutan_bidang(p["fresh"])
        fr["bidang"] = fr.bidang.map(ui.label_bidang)
        fr["label"] = fr.persen.map(lambda v: ui.persen(v))
        ui.judul_kartu(f"Untuk lulusan baru, IT di urutan ke-{posisi} dari {len(fr)} bidang" if posisi else "Terbuka untuk fresh graduate",
                       f"Persen lowongan terbuka untuk fresh graduate (bidang ≥ 20 lowongan); garis = rata-rata {ui.persen(r['persen_fresh'])}")
        ui.tampil(ui.bar_horizontal(fr, "bidang", "persen", sorot={ui.BIDANG_IT}, fmt=".0f", label_nilai="label",
                                    garis=r["persen_fresh"], warna=ui.AMBER if (b["fresh"][0] < b["fresh"][1]) else ui.AKSEN,
                                    tooltip=[alt.Tooltip("bidang:N", title="Bidang"), alt.Tooltip("persen:Q", title="Terbuka (%)", format=".1f")]),
                  "Batang persen lowongan yang terbuka untuk fresh graduate per bidang")
        n_fresh_it = round(r["n_it"] * r["persen_fresh_it"] / 100)
        if b["fresh"][0] < b["fresh"][1]:
            ui.saran(f'Lulusan baru: hanya {ui.angka(n_fresh_it)} lowongan IT terbuka untuk fresh graduate. '
                     'Siapkan portofolio proyek atau mulai dari magang.', amber=True)
        else:
            ui.saran(f'{ui.angka(n_fresh_it)} lowongan IT terbuka untuk fresh graduate, di atas rata-rata bidang lain.')

    # ---- Skema kerja dan asal data
    kiri, kanan = st.columns([1.15, 1])
    with kiri.container(key="kartu-skema"):
        sk_src = p["skema"]
        fleks = (sk_src.get("Hybrid", 0) + sk_src.get("WFH", 0)).sort_values(ascending=False)
        if "IT and Software" in fleks.index:
            uf = list(fleks.index).index("IT and Software") + 1
            ui.judul_kartu("IT adalah bidang paling fleksibel" if uf == 1 else f"IT bidang ke-{uf} paling fleksibel dari {len(fleks)}",
                           f"Hybrid + WFH {ui.persen(fleks['IT and Software'])} untuk IT; skema kerja per bidang (≥ 20 lowongan)")
        else:
            ui.judul_kartu("Skema kerja per bidang", "Persen onsite, hybrid, dan WFH (bidang ≥ 20 lowongan)")
        sk = sk_src.rename_axis("bidang").reset_index().melt(id_vars="bidang", var_name="skema", value_name="persen")
        sk["bidang"] = sk.bidang.map(ui.label_bidang)
        urut = [ui.label_bidang(x) for x in sk_src.index]
        chart = alt.Chart(sk).mark_bar(size=14, stroke="#fff", strokeWidth=1.5, cornerRadius=2).encode(
            y=alt.Y("bidang:N", sort=urut, title=None, axis=ui.sumbu_sorot({ui.BIDANG_IT})),
            x=alt.X("persen:Q", stack="normalize", title=None, axis=None),
            color=alt.Color("skema:N", scale=alt.Scale(domain=list(ui.WARNA_SKEMA), range=list(ui.WARNA_SKEMA.values())),
                            sort=list(ui.WARNA_SKEMA), legend=alt.Legend(orient="top", columns=3, labelLimit=0)),
            order=alt.Order("urutan:Q"),
            tooltip=[alt.Tooltip("bidang:N", title="Bidang"), alt.Tooltip("skema:N", title="Skema"),
                     alt.Tooltip("persen:Q", title="Persen", format=".1f")],
        ).transform_calculate(urutan="indexof(['Onsite','Hybrid','WFH'], datum.skema)")
        ui.tampil(ui.gaya(chart, 24 * len(urut) + 10), "Batang bertumpuk 100% skema kerja per bidang")
        fl_it, fl_semua = b["fleksibel"]
        ui.saran(f'Ingin hybrid atau WFH? IT menawarkannya di {ui.persen(fl_it)} lowongan, '
                 + ("di atas" if fl_it >= fl_semua else "di bawah") + f' rata-rata semua bidang {ui.persen(fl_semua)}.')
    with kanan.container(key="kartu-asal-data"):
        n_iklan, n_unik = art["n_iklan"], r["n_lowongan"]
        ui.judul_kartu(f"{ui.angka(n_iklan)} iklan menjadi {ui.angka(n_unik)} lowongan unik",
                       "Iklan yang diposting ulang atau sama di banyak kota hanya dihitung sekali")
        tahap = [("Iklan hasil crawling", n_iklan), ("Lowongan unik", n_unik), ("Lowongan IT", r["n_it"]),
                 ("IT terbuka fresh graduate", n_fresh_it)]
        st.markdown("".join(
            f'<div class="kota-baris"><div><b style="font-weight:600">{nama}</b><div class="rel">'
            f'<i style="width:{n / max(n_iklan, 1) * 100:.1f}%;animation-delay:{0.3 + i * 0.08:.2f}s'
            f'{";background:" + ui.AMBER if i == 3 else ""}"></i></div></div><b class="n">{ui.angka(n)}</b></div>'
            for i, (nama, n) in enumerate(tahap)), unsafe_allow_html=True)
        it_per_iklan = art["market"].is_it.mean() * 100 if n_iklan else 0.0
        st.markdown(f'<p class="catatan" style="margin-top:10px">Dihitung per iklan, porsi IT hanya '
                    f'{ui.persen(it_per_iklan)} karena bidang lain banyak memasang iklan berulang; seluruh angka di '
                    f'halaman ini memakai lowongan unik. {ui.angka(r["n_perusahaan"])} perusahaan di '
                    f'{ui.angka(r["n_kota"])} kota/kabupaten. Perusahaan dengan lowongan unik terbanyak: '
                    f'{ui.esc(r["perusahaan_teratas"])} ({ui.persen(r["persen_perusahaan_teratas"])}).</p>',
                    unsafe_allow_html=True)


# ====================================================================== 2. Cek lowongan IT
def isi_contoh(teks: str) -> None:
    st.session_state["teks_cek"] = teks
    st.session_state["hasil_cek"] = None


def periksa(art: dict) -> None:
    teks = st.session_state.get("teks_cek", "")
    st.session_state["hasil_cek"] = {"teks": teks, "prediksi": predict_it(art["clf"], [teks]).iloc[0].to_dict()}


def grafik_kontribusi(ex: pd.DataFrame) -> alt.Chart:
    """Batang divergen pengaruh kata (tanpa angka teknis): biru = membuat lowongan terlihat IT, oranye = sebaliknya."""
    ex = ex.copy()
    ex["arah"] = [ui.ARAH_IT if v > 0 else ui.ARAH_NON for v in ex.kontribusi]
    batas = max(ex.kontribusi.abs().max(), 1e-9) * 1.1
    skala = alt.Scale(domain=[-batas if (ex.kontribusi < 0).any() else 0, batas if (ex.kontribusi > 0).any() else 0])
    basis = alt.Chart(ex).encode(y=alt.Y("term:N", sort=list(ex.term), title=None,
                                         axis=alt.Axis(labelColor=ui.INK, labelFontSize=12, labelLimit=160)))
    batang = basis.mark_bar(size=14, cornerRadius=2).encode(
        x=alt.X("kontribusi:Q", title=None, axis=None, scale=skala),
        color=alt.Color("arah:N", scale=alt.Scale(domain=list(ui.WARNA_ARAH), range=list(ui.WARNA_ARAH.values())),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("term:N", title="Kata"), alt.Tooltip("arah:N", title="Pengaruh")])
    nol = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=ui.MUTED, strokeWidth=1, opacity=.5).encode(x=alt.X("x:Q", scale=skala))
    return ui.gaya(batang + nol, 24 * len(ex) + 34)


def halaman_cek(art: dict) -> None:
    m = art["metrics"]["bq1"]
    ui.header_halaman("Cek lowongan IT",
                      "Tempel deskripsi sebuah lowongan. Sistem menebak apakah lowongan itu termasuk bidang IT "
                      "dan menunjukkan kata yang paling memengaruhi tebakannya.", "cek",
                      chip=[f'Diuji pada <b>{ui.angka(m.get("n_uji", 0))}</b> lowongan',
                            f'<b>{ui.persen(m.get("precision_it", 0) * 100, 0)}</b> tebakan "IT" benar',
                            f'<b>{ui.persen(m.get("recall_it", 0) * 100, 0)}</b> lowongan IT dikenali'])
    kiri, kanan = st.columns([1.1, 1])
    with kiri.container(key="kartu-input"):
        ui.judul_kartu("Teks lowongan", "Bahasa Indonesia atau Inggris. Semakin lengkap tugas dan syaratnya, semakin akurat.")
        st.markdown('<p class="coba">Belum punya teks? Coba salah satu contoh:</p>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.button("Contoh IT", key="contoh_it", width="stretch", on_click=isi_contoh, args=(CONTOH_IT,))
        c2.button("Contoh non-IT", key="contoh_non", width="stretch", on_click=isi_contoh, args=(CONTOH_NON,))
        c3.button("Contoh campuran", key="contoh_ambigu", width="stretch", on_click=isi_contoh, args=(CONTOH_AMBIGU,),
                  help="Lowongan IT Support yang memadukan tugas teknis dan administrasi kantor.")
        st.text_area("Teks lowongan", key="teks_cek", height=230, label_visibility="collapsed",
                     placeholder="Contoh: Kami mencari Backend Developer yang menguasai Python, SQL, dan REST API...")
        b1, b2 = st.columns(2)
        b1.button("Periksa lowongan", type="primary", icon=":material/search:", key="periksa", width="stretch",
                  on_click=periksa, args=(art,))
        b2.button("Hapus teks", icon=":material/backspace:", key="hapus_teks", width="stretch", on_click=isi_contoh, args=("",))
        st.markdown('<div class="tips"><b>Tips agar hasil akurat</b><ul><li>Sertakan nama posisi dan tugas utamanya.</li>'
                    '<li>Tulis skill atau alat yang diminta, misalnya Python, SQL, atau jaringan.</li>'
                    '<li>Teks yang sangat pendek membuat sistem lebih sering ragu.</li></ul></div>', unsafe_allow_html=True)

    hasil = st.session_state.get("hasil_cek")
    with kanan:
        if not hasil:
            with st.container(key="nest-kosong"):
                st.markdown('<p class="kartu-judul">Belum ada hasil</p><p class="kartu-sub">Tempel teks lowongan atau pakai '
                            'salah satu contoh, lalu tekan <b>Periksa lowongan</b>. Hasil dan kata berpengaruh muncul di sini.</p>',
                            unsafe_allow_html=True)
            return
        pred = hasil["prediksi"]
        if pd.isna(pred["proba_it"]):
            st.warning("Teks lowongan masih kosong atau tidak berisi kata yang bermakna. Tempel deskripsi dan syarat "
                       "lowongan, lalu periksa lagi.", icon=":material/edit_note:")
            return
        p_it, ambang = pred["proba_it"], art["clf"]["threshold"]
        is_it = pred["label"] == "IT"
        yakin = abs(p_it - ambang) >= 0.2
        if yakin:
            kalimat = f'Sistem yakin lowongan ini {"termasuk bidang IT" if is_it else "bukan bidang IT"}.'
        else:
            kalimat = (f'Sistem ragu-ragu: keyakinannya {"sedikit di atas" if is_it else "sedikit di bawah"} batas, '
                       f'jadi lowongan ini {"dianggap IT" if is_it else "dianggap bukan IT"}. Periksa juga isi lowongannya.')
        with st.container(key="gelap-hasil"):
            st.markdown(
                f'<div class="tile-label">Hasil pemeriksaan</div>'
                f'<div class="hasil-label{"" if is_it else " non"}" style="margin-top:14px">{"IT" if is_it else "Bukan IT"}</div>'
                f'<div class="meter"><i class="{"" if is_it else "non"}" style="width:{p_it * 100:.1f}%"></i>'
                f'<b style="left:{ambang * 100:.1f}%"></b></div>'
                f'<div class="meter-kaki"><span>Keyakinan IT {ui.persen(p_it * 100, 0)}</span>'
                f'<span>batas IT {ui.persen(ambang * 100, 0)}</span></div>'
                f'<p class="hasil-teks">{kalimat}</p>', unsafe_allow_html=True)
        if pred["peringatan"]:
            st.info(f"Perhatian: {pred['peringatan']}.", icon=":material/info:")
        with st.container(key="kartu-kata"):
            ui.judul_kartu("Kata yang paling berpengaruh",
                           "Biru = ciri lowongan IT, oranye = ciri lowongan bukan IT. Batang lebih panjang = pengaruh lebih besar.")
            ex = explain_text(art["clf"], hasil["teks"], n=10)
            if ex.empty:
                st.markdown('<p class="catatan">Tidak ada kata dari teks ini yang dikenali sistem.</p>', unsafe_allow_html=True)
            else:
                ui.tampil(grafik_kontribusi(ex), "Batang pengaruh kata terhadap tebakan IT")
                rs = explain_summary(art["clf"], hasil["teks"])
                if not is_it and rs["kontribusi_kata"] > 0:
                    ui.saran("Ada kata IT di teks ini, tetapi belum cukup untuk disebut lowongan IT. "
                             "Tambahkan rincian tugas dan skill teknis.", amber=True)


# ====================================================================== 3. Peta peran IT
def grafik_sebaran(sebaran: pd.DataFrame, peran: str, warna: str) -> alt.Chart:
    """Peta titik lowongan IT dengan garis bantu (grid + bingkai) dan nama peran di tengah kelompoknya."""
    d = sebaran.assign(dipilih=sebaran.cluster_name == peran)
    pusat = d.groupby("cluster_name")[["x2d", "y2d"]].median().reset_index()
    pusat["dipilih"] = pusat.cluster_name == peran
    pusat["nama"] = pusat.cluster_name.str.replace(", Jaringan & Keamanan", ", Jaringan…", regex=False) \
                                      .str.replace(", QA & Manajemen Proyek", ", QA & PM", regex=False)
    pad_x = (d.x2d.max() - d.x2d.min()) * 0.06
    pad_y = (d.y2d.max() - d.y2d.min()) * 0.08
    sx = alt.Scale(domain=[d.x2d.min() - pad_x, d.x2d.max() + pad_x], nice=False, zero=False)
    sy = alt.Scale(domain=[d.y2d.min() - pad_y, d.y2d.max() + pad_y], nice=False, zero=False)
    sumbu = alt.Axis(grid=True, gridColor="#E3E8F0", gridDash=[3, 3], labels=False, ticks=False, domain=True,
                     domainColor="#CBD3E0", title=None, tickCount=6)
    titik = alt.Chart(d).mark_circle(stroke="#fff", strokeWidth=1).encode(
        x=alt.X("x2d:Q", scale=sx, axis=sumbu), y=alt.Y("y2d:Q", scale=sy, axis=sumbu),
        color=alt.condition("datum.dipilih", alt.value(warna), alt.value("#C9D0DC")),
        size=alt.condition("datum.dipilih", alt.value(64), alt.value(36)),
        order=alt.Order("dipilih:O"),
        tooltip=[alt.Tooltip("name:N", title="Lowongan"), alt.Tooltip("company_name:N", title="Perusahaan"),
                 alt.Tooltip("cluster_name:N", title="Peran")])
    halo = alt.Chart(pusat).mark_text(fontSize=12, fontWeight=700, stroke="#fff", strokeWidth=5, strokeJoin="round").encode(
        x=alt.X("x2d:Q", scale=sx), y=alt.Y("y2d:Q", scale=sy), text="nama:N")
    label = alt.Chart(pusat).mark_text(fontSize=12, fontWeight=700).encode(
        x=alt.X("x2d:Q", scale=sx), y=alt.Y("y2d:Q", scale=sy), text="nama:N",
        color=alt.condition("datum.dipilih", alt.value(ui.INK), alt.value(ui.MUTED)))
    return ui.gaya(titik + halo + label, 300)


def halaman_peran(art: dict) -> None:
    cl = art["cluster"]
    ada = [cl["nama"][c] for c in sorted(cl["nama"])]
    nama = [n for n in ui.WARNA_PERAN if n in ada] + [n for n in ada if n not in ui.WARNA_PERAN]
    jumlah = {n: int(cl["profil"].loc[n, "n"]) for n in nama if n in cl["profil"].index}
    with ui.header_halaman("Peta peran IT",
                           f"{ui.angka(sum(jumlah.values()))} lowongan IT yang mencantumkan skill teknis dikelompokkan otomatis "
                           f"menjadi {len(nama)} peran. Pilih peran untuk melihat skill yang paling dicari dan contoh lowongannya.",
                           "peran"):
        with st.container(key="pill-peran"):
            peran = st.radio("Peran", nama, horizontal=True, label_visibility="collapsed", key="peran",
                             format_func=lambda n: f"{n} · {jumlah.get(n, 0)}")
    c = {v: k for k, v in cl["nama"].items()}[peran]
    profil = cl["profil"].loc[peran]
    warna = ui.WARNA_PERAN.get(peran, ui.AKSEN)

    semua = cl["profil"]
    rata_fresh = (semua.n * semua.pct_fresh).sum() / semua.n.sum()
    rata_flex = (semua.n * semua.pct_wfh_hybrid).sum() / semua.n.sum()
    rata_skill = (semua.n * semua.rata2_skill_teknis).sum() / semua.n.sum()
    a, b, d, e = st.columns(4)
    with a:
        ui.tile("Lowongan di peran ini", ui.angka(profil["n"]),
                f'<span class="chip chip-lime">{ui.persen(profil["persen"])}</span> dari lowongan IT', "kantor", gelap=True, key="peran-n")
    with b:
        ui.tile("Terbuka fresh graduate", ui.persen(profil["pct_fresh"]),
                f'<span class="chip chip-netral">rata-rata IT {ui.persen(rata_fresh)}</span>', "topi", key="peran-fresh")
    with d:
        ui.tile("Skill teknis per lowongan", ui.angka(profil["rata2_skill_teknis"], 1),
                f'<span class="chip chip-netral">rata-rata IT {ui.angka(rata_skill, 1)}</span> '
                f'<span class="chip chip-hijau">{ui.esc(profil["edu_dominan"])} dominan</span>', "kode", key="peran-skill")
    with e:
        ui.tile("Hybrid atau WFH", ui.persen(profil["pct_wfh_hybrid"]),
                f'<span class="chip chip-netral">rata-rata IT {ui.persen(rata_flex)}</span>', "rumah", key="peran-flex")

    kiri, kanan = st.columns([1, 1.15])
    with kiri.container(key="kartu-pembeda"):
        ui.judul_kartu("Skill yang paling dicari", "Persen lowongan di peran ini yang meminta skill tersebut")
        sp = pd.DataFrame(cl["skill_pembeda"][c], columns=["skill", "prevalensi", "rasio"])
        sp = sp.sort_values(["prevalensi", "rasio"], ascending=False, kind="stable").reset_index(drop=True).head(8)
        if sp.empty:
            st.markdown('<p class="catatan">Belum ada skill yang menonjol untuk peran ini.</p>', unsafe_allow_html=True)
        else:
            sp["persen"] = sp.prevalensi * 100
            sp["label"] = sp.persen.map(lambda p: ui.persen(p, 0))
            sp["lebih_sering"] = sp.rasio.map(lambda r: f"{ui.angka(r, 1)}× lebih sering dari peran lain")
            ui.tampil(ui.bar_horizontal(sp, "skill", "persen", fmt=".0f", label_nilai="label", warna=warna, tinggi=300,
                                        tooltip=[alt.Tooltip("skill:N", title="Skill"),
                                                 alt.Tooltip("label:N", title="Diminta di"),
                                                 alt.Tooltip("lebih_sering:N", title="Dibanding peran lain")]),
                      "Batang persen skill yang paling dicari di peran terpilih")
            ui.saran(f'Prioritaskan {ui.esc(sp.skill.iloc[0])}: diminta di {ui.persen(sp.persen.iloc[0], 0)} lowongan peran ini.')
    with kanan.container(key="kartu-sebaran"):
        ui.judul_kartu("Peta lowongan IT", "Setiap titik = satu lowongan. Titik yang berdekatan meminta skill yang mirip.")
        sebaran = art["clusters"].merge(art["jobs"][["id", "name", "company_name"]], on="id", how="left")
        sebaran = sebaran[sebaran.cluster >= 0].copy()
        ui.tampil(grafik_sebaran(sebaran, peran, warna), "Peta titik lowongan IT; peran terpilih berwarna, peran lain abu")
        ui.saran(f'Titik berwarna = {ui.esc(peran)}; arahkan kursor ke titik untuk melihat nama lowongannya.')

    with st.container(key="kartu-contoh-peran"):
        ui.judul_kartu("Contoh lowongan di peran ini", "Lowongan nyata dari data, dipilih acak")
        ex = role_examples(art["jobs"], art["clusters"], peran, n=6).rename(columns={
            "name": "Lowongan", "company_name": "Perusahaan", "education_label": "Pendidikan", "experience_label": "Jenjang",
            "kota_grup": "Kota", "skema_kerja": "Skema kerja"}).drop(columns="id")
        st.dataframe(ex, hide_index=True, width="stretch")
    ui.catatan('<b>Cara membaca.</b> Pilih peran di atas untuk melihat skill yang paling dicari dan contoh lowongannya. '
               'Lowongan yang menggabungkan dua peran, misalnya developer yang juga mengurus server, bisa berada di '
               'perbatasan dua kelompok pada peta.', key="peran")


# ====================================================================== 4. Paket skill
def daftar_skill(items) -> str:
    return " + ".join(item_label(i) for i in items)


def halaman_paket(art: dict) -> None:
    with ui.header_halaman("Paket skill",
                           "Skill yang sering diminta bersamaan dalam satu lowongan. Gunakan untuk menentukan skill apa yang "
                           "sebaiknya dipelajari sekaligus.", "paket"):
        a, b = st.columns([1, 1.2], vertical_alignment="bottom")
        with a.container(key="pill-data"):
            data = st.radio("Jenis lowongan", ["Lowongan IT", "Semua lowongan"], horizontal=True, key="data_rules")
        rules = art["rules_it"] if data == "Lowongan IT" else art["rules_all"]
        skill_ada = sorted({i for col in ("antecedents", "consequents") for r in rules[col] for i in r if "=" not in i})
        skill = b.selectbox("Cari skill", ["Semua skill"] + skill_ada, key="skill_rules")
    terpilih = filter_rules(rules, None if skill == "Semua skill" else skill)

    tersaring = skill != "Semua skill"
    hitung = pd.Series([i for col in ("antecedents", "consequents") for r in terpilih[col] for i in r
                        if not i.startswith(ATTRIBUTE_PREFIXES) and i != skill]).value_counts()
    c = st.columns(3)
    with c[0]:
        ui.tile("Pasangan skill ditemukan", ui.angka(len(terpilih)),
                (f'<span class="chip chip-lime">dengan {ui.esc(skill)}</span>' if tersaring
                 else f'<span class="chip chip-lime">{"lowongan IT" if data == "Lowongan IT" else "semua lowongan"}</span>'),
                "saring", gelap=True, key="rules-n")
    with c[1]:
        if len(terpilih):
            top = terpilih.iloc[0]
            ui.tile("Pasangan paling kuat", f"{daftar_skill(top.antecedents)} + {daftar_skill(top.consequents)}",
                    f'<span class="chip chip-hijau">{ui.angka(top.lift, 0)}× lebih sering bersama</span>', "naik",
                    key="rules-lift", teks=True)
        else:
            ui.tile("Pasangan paling kuat", "-", '<span class="chip chip-netral">belum ada pasangan</span>', "naik", key="rules-lift")
    with c[2]:
        if len(hitung):
            ui.tile("Skill paling terhubung" if not tersaring else f"Pasangan utama {skill}", hitung.index[0],
                    f'<span class="chip chip-hijau">{ui.angka(hitung.iloc[0])} pasangan</span> memuat skill ini', "data",
                    key="rules-hub", teks=True)
        else:
            ui.tile("Skill paling terhubung", "-", '<span class="chip chip-netral">belum ada pasangan</span>', "data", key="rules-hub")

    if terpilih.empty:
        with st.container(key="nest-rules-kosong"):
            st.markdown('<p class="kartu-judul">Belum ada pasangan untuk skill ini</p><p class="kartu-sub">Skill ini jarang '
                        'diminta bersama skill lain. Pilih skill lain atau ganti jenis lowongan.</p>', unsafe_allow_html=True)
        return

    kunci = terpilih.apply(lambda x: frozenset(x.antecedents) | frozenset(x.consequents), axis=1)
    unik = terpilih.assign(_k=kunci).drop_duplicates("_k").head(3)
    kolom = st.columns(3)
    for i, (kol, (_, r)) in enumerate(zip(kolom, unik.iterrows())):
        with kol.container(key=f"kartu-paket-{i}"):
            st.markdown(f'<div class="paket"><div class="paket-angka">{ui.persen(r.confidence * 100, 0)}</div>'
                        f'<p class="kalimat-paket">{rule_to_sentence(r, html=True, ringkas=True)}</p>'
                        f'<span class="chip chip-hijau">{ui.angka(r.lift, 0)}× lebih sering bersama</span></div>',
                        unsafe_allow_html=True)

    with st.container(key="kartu-tabel-rules"):
        ui.judul_kartu("Semua pasangan skill", "Diurutkan dari pasangan paling kuat. Klik judul kolom untuk mengurutkan ulang.")
        tabel = pd.DataFrame({
            "Jika lowongan meminta": terpilih.antecedents.map(daftar_skill),
            "Biasanya juga meminta": terpilih.consequents.map(lambda c: ", ".join(item_label(i) for i in c)),
            "Seberapa sering": terpilih.confidence * 100,
            "Kekuatan": terpilih.lift.map(lambda v: ui.angka(v, 0) + "× lebih sering bersama"),
        })
        st.dataframe(tabel, hide_index=True, width="stretch", height=min(420, 38 + 35 * len(tabel)), column_config={
            "Seberapa sering": st.column_config.ProgressColumn("Seberapa sering", min_value=0, max_value=100, format="%.0f%%",
                                                               help="Persen lowongan yang juga meminta skill pasangannya"),
        })


# ====================================================================== 5. Lowongan mirip
def isi_contoh_mirip() -> None:
    st.session_state["teks_mirip"] = CONTOH_MIRIP
    st.session_state["hasil_mirip_teks"] = None


def cari_mirip(art: dict) -> None:
    """Hasil disimpan di session_state agar tetap tampil setelah rerun (misalnya saat widget lain berubah)."""
    teks = st.session_state.get("teks_mirip", "")
    st.session_state["hasil_mirip_teks"] = {"teks": teks, "hasil": similar_jobs(art, text=teks, k=5)}


def tingkat_mirip(relatif: float) -> str:
    return "sangat mirip" if relatif >= 0.9 else "mirip" if relatif >= 0.75 else "cukup mirip"


def halaman_mirip(art: dict) -> None:
    m5 = art["metrics"]["bq5"]
    jobs = art["jobs"]
    with ui.header_halaman("Lowongan mirip",
                           "Pilih lowongan yang kamu minati atau tempel teks lowongan, lalu lihat lima lowongan yang isinya "
                           "paling mirip.", "mirip"):
        with st.container(key="pill-mode"):
            mode = st.radio("Mode", ["Pilih lowongan", "Tempel teks"], horizontal=True, label_visibility="collapsed", key="mode_mirip")
    with st.container(key="kartu-kueri"):
        hasil, kueri = None, None
        if mode == "Pilih lowongan":
            opsi = jobs.sort_values(["function", "name"])
            label = {int(i): f"{n} · {c}" for i, n, c in zip(opsi.id, opsi.name, opsi.company_name)}
            awal = next((i for i in opsi.id if opsi.set_index("id").loc[i, "function"] == "IT and Software"), int(opsi.id.iloc[0]))
            jid = st.selectbox("Lowongan yang kamu minati", list(label), index=list(label).index(int(awal)),
                               format_func=label.get, key="job_mirip")
            kueri = jobs.set_index("id").loc[jid]
            hasil = similar_jobs(art, job_id=jid, k=5)
        else:
            st.text_area("Teks lowongan", key="teks_mirip", height=150, label_visibility="collapsed",
                         placeholder="Tempel deskripsi lowongan, misalnya: Data Analyst yang menguasai SQL, Python, dan Power BI...")
            b1, b2, _ = st.columns([1, 1, 1.4])
            b1.button("Cari lowongan mirip", type="primary", icon=":material/travel_explore:", key="cari_mirip", width="stretch",
                      on_click=cari_mirip, args=(art,))
            b2.button("Pakai contoh", key="contoh_mirip", width="stretch", on_click=isi_contoh_mirip)
            simpan = st.session_state.get("hasil_mirip_teks")
            if simpan is not None and simpan["teks"] == st.session_state.get("teks_mirip", ""):
                if simpan["hasil"].empty:
                    st.warning("Teks masih kosong atau tidak berisi kata yang dikenali. Tambahkan deskripsi tugas dan skill.",
                               icon=":material/edit_note:")
                else:
                    hasil = simpan["hasil"]

    if hasil is None:
        return
    with st.container(key="kartu-hasil-mirip"):
        if kueri is not None:
            ui.judul_kartu("Lima lowongan paling mirip", f"Untuk: {kueri['name']} · {ui.label_bidang(kueri['function'])}")
        else:
            ui.judul_kartu("Lima lowongan paling mirip", "Untuk teks yang kamu tempel")
        puncak = max(float(hasil.skor.max()), 1e-9)
        bidang_kueri = kueri["function"] if kueri is not None else None
        baris = []
        for no, r in enumerate(hasil.itertuples(), 1):
            sama = bidang_kueri is not None and r.function == bidang_kueri
            dot = ui.AKSEN if sama else ui.NETRAL_BAR
            rel = max(r.skor, 0) / puncak
            baris.append(
                f'<div class="baris-mirip"><div class="no">{no}</div><div><b>{ui.esc(r.name)}</b>'
                f'<span>{ui.esc(r.company_name)} · {ui.esc(r.kota_grup)} · <i class="dot" style="background:{dot}"></i>{ui.esc(ui.label_bidang(r.function))}</span></div>'
                f'<div class="skor">{tingkat_mirip(rel)}<div class="bar"><i style="width:{rel * 100:.0f}%"></i></div></div></div>')
        st.markdown('<div class="hasil-mirip">' + "".join(baris) + "</div>", unsafe_allow_html=True)
        if bidang_kueri is not None:
            st.markdown(f'<p class="catatan"><i class="dot" style="background:{ui.AKSEN}"></i>bidang sama dengan lowongan yang kamu pilih</p>',
                        unsafe_allow_html=True)
    p5, p5it = m5.get("p_at_5", 0), m5.get("p_at_5_it", 0)
    ui.catatan(f'<b>Seberapa andal?</b> Saat diuji, sekitar {round(p5 * 10)} dari 10 saran berasal dari bidang yang sama '
               f'({round(p5it * 10)} dari 10 untuk lowongan IT). Saran dari bidang lain tetap bisa relevan, misalnya pekerjaan '
               'data di bidang keuangan.', key="mirip")


# ====================================================================== Main
def main() -> None:
    try:
        art = muat(**resolve_dirs())
    except MissingArtifactError as e:
        topbar(None)
        st.error(f"{e} Dashboard membutuhkan artefak hasil notebook; jalankan `python scripts/run_notebooks.py`.",
                 icon=":material/error:")
        return
    halaman = topbar(art)
    {"Ringkasan": halaman_ringkasan, "Cek Lowongan IT": halaman_cek, "Peta Peran IT": halaman_peran,
     "Paket Skill": halaman_paket, "Lowongan Mirip": halaman_mirip}[halaman](art)
    st.markdown('<p class="kaki-hal">Peta Kerja IT · data lowongan Kalibrr, dibekukan 30 November 2026</p>',
                unsafe_allow_html=True)


main()
