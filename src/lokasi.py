"""Koordinat kota (kota_grup) untuk peta lowongan di dashboard.

Data Kalibrr hanya memuat nama kota dan alamat, tanpa koordinat. Tabel ini memetakan setiap nilai kota_grup
pada data terproses ke titik pusat kota/kabupaten (lintang, bujur; perkiraan tingkat kota, cukup untuk peta
gelembung skala nasional). Varian penulisan ("Bekasi Kota", "Kabupaten Bekasi",
"Bekasi Regency") sudah disatukan oleh `src.cleaning.kota_grup`, jadi tabel ini cukup memuat nama dasar;
titik yang koordinatnya sama tetap digabung di peta. tests/test_lokasi.py memastikan setiap kota pada data terproses punya koordinat.
"""

from __future__ import annotations

import pandas as pd

KOORDINAT: dict[str, tuple[float, float]] = {
    "DKI Jakarta": (-6.2088, 106.8456), "Tangerang": (-6.1783, 106.6319),
    "Bekasi": (-6.2383, 106.9756),
    "Bandung": (-6.9175, 107.6191), "Sleman": (-7.7167, 110.3556),
    "Tangerang Selatan": (-6.2886, 106.7179), "Malang": (-7.9666, 112.6326),
    "Semarang": (-6.9667, 110.4167), "Denpasar": (-8.65, 115.2167), "Bogor": (-6.595, 106.8166), "Batang": (-6.9081, 109.73),
    "Surabaya": (-7.2575, 112.7521), "Surakarta": (-7.5755, 110.8243), "Depok": (-6.4025, 106.7942), "Cilegon": (-6.0025, 106.0111),
    "Minahasa Utara": (1.42, 124.98), "Palembang": (-2.9761, 104.7754), "Jambi": (-1.6101, 103.6131), "Pontianak": (-0.0263, 109.3425),
    "Manado": (1.4748, 124.8421), "Lombok Utara": (-8.36, 116.15), "Cirebon": (-6.7063, 108.557), "Karawang": (-6.3227, 107.3376),
    "Makassar": (-5.1477, 119.4327), "Purwakarta": (-6.5569, 107.4431), "Gianyar": (-8.5442, 115.3256), "Medan": (3.5952, 98.6722),
    "Balikpapan": (-1.2379, 116.8529), "Bangkalan": (-7.0455, 112.7351), "Badung": (-8.58, 115.18), "Mojokerto": (-7.4726, 112.4381),
    "Mamuju": (-2.6748, 118.8885), "Mamuju Pusat": (-1.9, 119.35), "Bojonegoro": (-7.1502, 111.8817), "Palangka Raya": (-2.2161, 113.9135),
    "Salatiga": (-7.3305, 110.5084), "Ambon": (-3.6954, 128.1814), "Samarinda": (-0.5022, 117.1536), "Yogyakarta": (-7.7956, 110.3695),
    "Magelang": (-7.4797, 110.2177), "Lombok Barat": (-8.68, 116.12), "Buleleng": (-8.112, 115.0882), "Madiun": (-7.6298, 111.5239),
    "Aceh Besar": (5.38, 95.52), "Pekalongan": (-6.8886, 109.6753), "Indramayu": (-6.3264, 108.32), "Kudus": (-6.8048, 110.8405),
    "Pekanbaru": (0.5071, 101.4478), "Grobogan": (-7.0866, 110.9154), "Batam": (1.0456, 104.0305), "Jepara": (-6.5885, 110.6684),
    "Binjai": (3.6001, 98.4854), "Sumbawa": (-8.4932, 117.4202), "Boyolali": (-7.53, 110.596), "Sragen": (-7.4271, 111.0225),
    "Banyuwangi": (-8.2192, 114.3691), "Ogan Komering Ulu": (-4.13, 104.16), "Rokan Hulu": (0.87, 100.3), "Halmahera Utara": (1.73, 128.0),
    "Banjarmasin": (-3.3186, 114.5944), "Kuningan": (-6.9759, 108.4831), "Pasuruan": (-7.6453, 112.9075), "Majalengka": (-6.8364, 108.2274),
    "Jember": (-8.1845, 113.6681), "Tanah Bumbu": (-3.44, 116.0), "Trenggalek": (-8.05, 111.71), "Padang Panjang": (-0.4597, 100.4065),
    "Bandar Lampung": (-5.3971, 105.2668), "Solok": (-0.7883, 100.6544), "Sukoharjo": (-7.6808, 110.8418), "Jayapura": (-2.5337, 140.7181),
    "Banjarbaru": (-3.4572, 114.8103), "Palu": (-0.8917, 119.8707), "Toba": (2.33, 99.06), "Klaten": (-7.7056, 110.6062),
    "Bungo": (-1.47, 102.12), "Sumedang": (-6.858, 107.9164), "Ogan Komering Ulu Timur": (-4.31, 104.35), "Tarakan": (3.3, 117.6333),
    "Tegal": (-6.8694, 109.1402), "Sibolga": (1.7427, 98.7792),
}


def titik_kota(jobs: pd.DataFrame) -> pd.DataFrame:
    """Jumlah lowongan dan lowongan IT per titik koordinat (kota tanpa koordinat dilewati), urut terbanyak."""
    d = jobs[jobs.kota_grup.isin(KOORDINAT)].copy()
    d["lat"] = d.kota_grup.map(lambda k: KOORDINAT[k][0])
    d["lon"] = d.kota_grup.map(lambda k: KOORDINAT[k][1])
    # nama titik = penulisan kota terbanyak di titik itu
    d["_n_nama"] = d.groupby("kota_grup").id.transform("size")
    t = (d.sort_values("_n_nama", ascending=False)
         .groupby(["lat", "lon"], sort=False)
         .agg(kota=("kota_grup", "first"), n=("id", "size"), it=("is_it", "sum"))
         .reset_index())
    t["it"] = t["it"].astype(int)
    return t[["kota", "lat", "lon", "n", "it"]].sort_values(["n", "kota"], ascending=[False, True]).reset_index(drop=True)


# ---------------------------------------------------------------- provinsi
# Nama baku (tampilan Indonesia) -> kode ISO 3166-2 pada GeoJSON Natural Earth (app/assets/indonesia_provinsi.geojson).
# Natural Earth belum memisahkan Kalimantan Utara dari Kalimantan Timur, jadi di peta keduanya memakai ID-KI.
PROVINSI_ISO: dict[str, str] = {
    "Aceh": "ID-AC", "Bali": "ID-BA", "Kepulauan Bangka Belitung": "ID-BB", "Banten": "ID-BT", "Bengkulu": "ID-BE",
    "Gorontalo": "ID-GO", "DKI Jakarta": "ID-JK", "Jambi": "ID-JA", "Jawa Barat": "ID-JB", "Jawa Tengah": "ID-JT",
    "Jawa Timur": "ID-JI", "Kalimantan Barat": "ID-KB", "Kalimantan Selatan": "ID-KS", "Kalimantan Tengah": "ID-KT",
    "Kalimantan Timur": "ID-KI", "Kalimantan Utara": "ID-KI", "Kepulauan Riau": "ID-KR", "Lampung": "ID-LA",
    "Maluku": "ID-MA", "Maluku Utara": "ID-MU", "Nusa Tenggara Barat": "ID-NB", "Nusa Tenggara Timur": "ID-NT",
    "Papua": "ID-PA", "Papua Barat": "ID-PB", "Riau": "ID-RI", "Sulawesi Barat": "ID-SR", "Sulawesi Selatan": "ID-SN",
    "Sulawesi Tengah": "ID-ST", "Sulawesi Tenggara": "ID-SG", "Sulawesi Utara": "ID-SA", "Sumatera Barat": "ID-SB",
    "Sumatera Selatan": "ID-SS", "Sumatera Utara": "ID-SU", "DI Yogyakarta": "ID-YO",
}
_ALIAS = {
    "jakarta": "DKI Jakarta", "dki jakarta": "DKI Jakarta", "daerah khusus ibukota jakarta": "DKI Jakarta",
    "jakarta raya": "DKI Jakarta", "yogyakarta": "DI Yogyakarta", "di yogyakarta": "DI Yogyakarta",
    "daerah istimewa yogyakarta": "DI Yogyakarta", "bangka belitung": "Kepulauan Bangka Belitung",
    "bangka-belitung": "Kepulauan Bangka Belitung",
}
_ARAH = {"west": "Barat", "east": "Timur", "north": "Utara", "south": "Selatan", "central": "Tengah",
         "southeast": "Tenggara"}
_PULAU = {"java": "Jawa", "sumatra": "Sumatera", "sumatera": "Sumatera", "kalimantan": "Kalimantan",
          "sulawesi": "Sulawesi", "nusa tenggara": "Nusa Tenggara", "maluku": "Maluku", "papua": "Papua"}


def provinsi_baku(nama) -> str | None:
    """Seragamkan nama provinsi Kalibrr (campuran Inggris/Indonesia) ke nama baku; None bila tidak dikenal."""
    if not isinstance(nama, str) or not nama.strip():
        return None
    s = nama.strip()
    if "(" in s and ")" in s:                       # "West Java (Jawa Barat)" -> "Jawa Barat"
        s = s[s.index("(") + 1:s.index(")")].strip()
    kecil = " ".join(s.lower().split())
    if kecil in _ALIAS:
        return _ALIAS[kecil]
    kecil = kecil.replace("sumatra", "sumatera")
    for baku in PROVINSI_ISO:
        if baku.lower() == kecil:
            return baku
    kata = kecil.split()                            # "west java" -> "Jawa Barat"
    if len(kata) >= 2 and kata[0] in _ARAH:
        pulau = _PULAU.get(" ".join(kata[1:]))
        kandidat = f"{pulau} {_ARAH[kata[0]]}" if pulau else None
        if kandidat in PROVINSI_ISO:
            return kandidat
    return None


def per_provinsi(jobs: pd.DataFrame) -> pd.DataFrame:
    """Lowongan dan lowongan IT per provinsi baku (provinsi tak dikenal dilewati), plus kode ISO untuk peta."""
    d = jobs.assign(provinsi=jobs.province.map(provinsi_baku)).dropna(subset=["provinsi"])
    t = d.groupby("provinsi").agg(n=("id", "size"), it=("is_it", "sum")).reset_index()
    t["it"] = t["it"].astype(int)
    t["iso"] = t.provinsi.map(PROVINSI_ISO)
    t["persen_it"] = t.it / t.n * 100
    return t.sort_values(["n", "provinsi"], ascending=[False, True]).reset_index(drop=True)
