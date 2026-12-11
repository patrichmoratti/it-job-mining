# Peta Kerja IT

**Bahasa Indonesia** · [English](README.en.md)

*Klasifikasi Lowongan IT, Profil Skill, dan Asosiasi Kompetensi pada Data Lowongan Kerja Indonesia (Studi Kasus: Kalibrr)*

Pencari kerja IT di Indonesia sulit menjawab tiga pertanyaan sederhana: **berapa banyak lowongan IT yang sebenarnya ada, peran apa saja di dalamnya, dan skill apa yang diminta bersamaan.** Kategori lowongan diisi manual oleh perekrut, iklan yang sama dipasang berulang kali, dan judul posisi tidak seragam. Proyek ini mengambil sendiri 2.182 iklan lowongan dari Kalibrr dengan crawling, menyaringnya menjadi 861 lowongan unik, lalu menjawab ketiga pertanyaan itu dengan data mining. Hasilnya bisa dicoba lewat dashboard Streamlit **Peta Kerja IT**.

![Halaman Ringkasan dashboard Peta Kerja IT: angka utama pasar kerja IT dan peta sebaran lowongan per provinsi](reports/figures/portofolio/sampul.png)

## Temuan Utama

### Berapa banyak lowongan IT sebenarnya?

Sekitar **1 dari 4 lowongan unik adalah IT** (23,34%, bidang terbesar ke-2). Kalau iklan dihitung mentah, IT tampak hanya 9,26%, karena satu perusahaan memasang 58,0% iklan dan hampir semuanya iklan ulang (repost). Setelah iklan ganda, identik, dan hampir identik dibuang, 2.182 iklan menyusut menjadi 861 lowongan unik, sementara jumlah lowongan IT hampir tidak berubah (202 menjadi 201).

Lowongan IT juga terpusat dan kurang ramah lulusan baru: **89,6% ada di DKI Jakarta**, dan hanya **12,9% terbuka untuk fresh graduate**, dibanding 22,4% pada semua lowongan. Sisi baiknya, 13,4% lowongan IT bisa hybrid atau WFH, di atas rata-rata 9,4%.

![Grafik tahap pembersihan data: 2.182 iklan menyusut menjadi 861 lowongan unik, sedangkan lowongan IT tetap sekitar 200](reports/figures/04/01_funnel.png)

### Peran IT apa saja yang ada?

Berdasarkan skill yang diminta, 199 lowongan IT yang mencantumkan skill teknis terbagi otomatis menjadi tiga peran (klastering K-Means):

| Peran | Lowongan | Skill khas | Terbuka fresh graduate |
|---|---|---|---|
| Software Developer | 72 | SQL, database, Git, CI/CD, API, React, Java | 9,7% |
| Analis Bisnis, QA & Manajemen Proyek | 70 | business analysis, testing, project management, Agile, Jira | 17,1% |
| Infrastruktur, Jaringan & Keamanan | 57 | jaringan komputer, Linux, cyber security, hardware, IT support | 10,5% |

Bagi lulusan baru, peran analis bisnis dan QA paling terbuka, sedangkan software developer paling sempit.

![Halaman Peta Peran IT: skill yang paling dicari untuk Software Developer, dengan SQL diminta di 53% lowongan, dan peta lowongan IT per peran](reports/figures/portofolio/peta_peran.png)

### Skill apa yang diminta bersamaan?

Skill IT diminta sebagai satu paket teknologi (aturan asosiasi FP-Growth):

- Lowongan yang meminta CSS **selalu** juga meminta HTML (100%, 18 kali lebih sering dari rata-rata lowongan).
- Spring selalu datang bersama Java (100%).
- GCP hampir selalu bersama AWS (91%), dan Kubernetes bersama Docker (85%).

Artinya, skill sebaiknya dipelajari sebagai paket, bukan satu per satu.

![Halaman Paket Skill: 227 pasangan skill di lowongan IT, dengan pasangan terkuat CSS dan HTML](reports/figures/portofolio/paket_skill.png)

## Yang Dibangun

Alurnya: crawler Kalibrr, pembersihan dan deduplikasi data, empat model, lalu dashboard lima halaman. Semuanya disusun mengikuti CRISP-DM dalam 9 notebook dan diuji dengan 221 tes.

**Cek Lowongan IT.** Model klasifikasi teks (Linear SVM) memutuskan apakah sebuah lowongan termasuk IT hanya dari deskripsi dan kualifikasinya, lalu menunjukkan kata yang paling berpengaruh. Pada 173 lowongan uji yang tidak pernah dilihat saat pelatihan, model menangkap 34 dari 40 lowongan IT dan hanya sekali salah menandai lowongan Non-IT sebagai IT (F1 0,907, precision 0,971).

![Halaman Cek Lowongan IT: teks lowongan ditempel, sistem memutuskan IT atau bukan dan menampilkan kata yang paling berpengaruh](reports/figures/portofolio/cek_lowongan.png)

**Kebocoran data diukur, bukan hanya dihindari.** Kesalahan yang umum terjadi adalah menggandakan lowongan IT (upsampling) dan menyiapkan fitur teks (TF-IDF dan SVD) sebelum data dibagi, sehingga salinan lowongan yang sama masuk ke data latih dan data uji sekaligus dan skornya tampak terlalu bagus. Dengan model dan data yang sama, urutan yang bocor memberi F1 0,974, sedangkan urutan yang benar 0,906: lebih rendah, tetapi jujur.

![Grafik perbandingan skor: urutan langkah yang bocor F1 0,974, urutan yang benar F1 0,906](reports/figures/05a/02_bocor.png)

**Lowongan Mirip.** Untuk satu lowongan atau teks yang ditempel, sistem mencari lima lowongan yang isinya paling mirip (TF-IDF dan cosine similarity).

Kriteria sukses dikunci sebelum modeling, dan **3 dari 5 tercapai**. Dua yang meleset tipis dilaporkan apa adanya: konsistensi pembagian peran (ARI 0,698, target 0,70) dan ketepatan lowongan mirip (Precision@5 0,696, target 0,70).

## Coba Sendiri

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Butuh Python 3.14. Langkah lengkap, termasuk virtual environment dan tes, ada di [Cara Menjalankan](#6-cara-menjalankan).

---

## Detail Proyek

Klasifikasi teks, klastering, aturan asosiasi, dan pencarian lowongan serupa pada data lowongan kerja hasil crawling, disusun mengikuti kerangka **CRISP-DM**.

---

## Daftar Isi

1. [Latar Belakang](#1-latar-belakang)
2. [Pertanyaan Bisnis](#2-pertanyaan-bisnis)
3. [Tujuan Data Mining dan Kriteria Sukses](#3-tujuan-data-mining-dan-kriteria-sukses)
4. [Dataset](#4-dataset)
5. [Struktur Folder](#5-struktur-folder)
6. [Cara Menjalankan](#6-cara-menjalankan)
7. [Hasil Utama](#7-hasil-utama)
8. [Etika dan Batasan](#8-etika-dan-batasan)
9. [Pembuat](#9-pembuat)
10. [Kredit Aset](#10-kredit-aset)

---

## 1. Latar Belakang

Lowongan kerja adalah pernyataan langsung perusahaan tentang kompetensi yang sedang mereka cari, sehingga kumpulan lowongan bisa dipakai sebagai proksi permintaan tenaga kerja. Masalahnya, kategori lowongan diisi manual oleh perekrut sehingga bisa tidak konsisten, istilah teknis di lowongan IT sangat beragam sehingga peran di dalamnya sulit dipetakan dari judul saja, dan pencari kerja jarang mendapat gambaran **kombinasi** skill yang benar-benar diminta.

Proyek ini mengambil sendiri data lowongan Kalibrr dengan crawling, lalu melayani tiga pengguna: **pencari kerja dan fresh graduate** (paket skill per peran dan lowongan mirip), **kampus** (skill yang perlu ada di kurikulum), dan **job portal** (classifier untuk memvalidasi kategori lowongan).

## 2. Pertanyaan Bisnis

| Kode | Pertanyaan | Task Data Mining | Notebook |
|---|---|---|---|
| BQ1 | Bisakah lowongan IT dibedakan dari lowongan Non-IT hanya dari teks deskripsi dan kualifikasinya? Kata apa yang paling menentukan? | Klasifikasi teks biner | `05a` |
| BQ2 | Di dalam lowongan IT, profil peran apa saja yang terbentuk dari kebutuhan skill-nya? | Klastering | `05b` |
| BQ3 | Kombinasi skill dan syarat apa yang paling sering diminta bersamaan? | Aturan asosiasi | `05c` |
| BQ4 | Bagaimana sebaran lowongan menurut bidang, kota, skema kerja, dan keterbukaan untuk fresh graduate? | EDA | `03` |
| BQ5 | Untuk satu lowongan, lowongan lain mana yang paling mirip isinya? | Similarity (TF-IDF cosine) | `05d` |

## 3. Tujuan Data Mining dan Kriteria Sukses

Dikunci di notebook 01 **sebelum** melihat hasil, dalam [`references/kriteria_sukses.json`](references/kriteria_sukses.json). Output notebook 06 mencatat urutan waktunya dari riwayat pengembangan: kriteria di-commit pukul 11.41, commit hasil modeling pertama pukul 12.52 (30 November 2026).

| BQ | Metode | Metrik | Kriteria sukses |
|---|---|---|---|
| BQ1 | TF-IDF + chi2 + NB / Logistic Regression / Linear SVM / SVD + SVC rbf (pembanding kebocoran), target `is_it` | F1 kelas IT, PR-AUC | F1 kelas IT ≥ 0,80 pada data uji dan lebih baik dari baseline |
| BQ2 | LSA atau profil skill + K-Means | Silhouette, stabilitas (ARI), interpretabilitas | Tiap klaster ≥ 5% data, ≥ 3 skill pembeda, ARI ≥ 0,70 |
| BQ3 | FP-Growth / Apriori | Support, confidence, lift | ≥ 10 rules dengan lift ≥ 1,5 dan confidence ≥ 0,5 |
| BQ4 | Statistik deskriptif dan visualisasi | Kelengkapan | Setiap sub-pertanyaan punya satu grafik dan satu insight |
| BQ5 | TF-IDF / LSA + cosine similarity | Precision@5 (relevan = `function` sama) | Precision@5 ≥ 0,70 |

## 4. Dataset

| Item | Keterangan |
|---|---|
| Sumber | Kalibrr (kalibrr.com), lowongan dengan lokasi Indonesia |
| Teknik pengambilan | (1) Endpoint JSON pencarian `/kjs/job_board/search` dengan paging `limit`/`offset` + request pelengkap; (2) halaman detail HTML dengan BeautifulSoup |
| Periode crawling | Putaran 1: 30 November 2026 (data freeze). Crawler siap dijalankan berkala untuk menambah putaran |
| Jumlah data mentah | 2.182 lowongan (sama dengan `count` yang dilaporkan endpoint) |
| Jumlah data bersih | 861 lowongan teks unik (201 IT), setelah membuang repost identik dan hampir identik |
| Basis angka | **Per iklan** (2.182, termasuk repost; notebook 02 dan 03) dan **per lowongan unik** (861; dataset final, model, dan dashboard). Contoh: porsi IT 9,26% per iklan tetapi 23,34% per lowongan unik, karena bidang lain banyak memasang iklan berulang. Setiap angka BQ4 menyebut basisnya |
| Kamus data | [`references/data_dictionary.md`](references/data_dictionary.md) |
| Kamus skill | [`data/external/skills_dictionary.csv`](data/external/skills_dictionary.csv) (164 skill, 26 kategori) |

Data mentah (`data/raw/`), dataset final (`data/processed/`), dan ketiga model (`models/`) ikut di-commit, sehingga dashboard bisa langsung dijalankan dari clone dan setiap angka bisa ditelusuri ke respons asli. Folder `data/raw/_cacat/` menyimpan putaran crawling yang terkena bug paging; tidak dipakai, disimpan sebagai jejak.

## 5. Struktur Folder

```
job-market-mining/
├── README.md                <- Dokumen utama proyek (file ini)
├── README.en.md             <- Ringkasan proyek dalam bahasa Inggris
├── requirements.txt         <- Daftar library untuk mereproduksi environment
├── pyproject.toml           <- Konfigurasi pytest
│
├── data/
│   ├── raw/                 <- Hasil crawling asli + crawl_log.csv + detail/*.html (tidak pernah diubah)
│   ├── interim/             <- jobs_merged.parquet (gabungan semua putaran)
│   ├── processed/           <- jobs_clean.parquet, it_clusters.parquet, rules_all/it.parquet
│   └── external/            <- kamus skill, kode Kalibrr, stopword domain, normalisasi kata
│
├── notebooks/               <- Alur analisis, 1 notebook = 1 tahap CRISP-DM
│   ├── 01_business_understanding.ipynb
│   ├── 02_data_collection.ipynb
│   ├── 03_data_understanding.ipynb
│   ├── 04_data_preparation.ipynb
│   ├── 05a_modeling_klasifikasi.ipynb
│   ├── 05b_modeling_klastering.ipynb
│   ├── 05c_modeling_asosiasi.ipynb
│   ├── 05d_modeling_similarity.ipynb
│   └── 06_evaluation.ipynb
│
├── src/                     <- Kode yang dipakai ulang oleh notebook dan app (satu sumber kebenaran)
│   ├── config.py            <- Path, konstanta, random_state, whitelist field crawling
│   ├── crawler.py           <- Teknik 1: endpoint JSON, log, gabung putaran
│   ├── detail_parser.py     <- Teknik 2: BeautifulSoup halaman detail, peta kode
│   ├── cleaning.py          <- Flatten, label is_it, lokasi, dedup repost
│   ├── preprocessing.py     <- Pra-proses teks ID+EN, stemming terlindung
│   ├── skills.py            <- Ekstraksi skill berbasis kamus, transaksi, one-hot
│   ├── features.py          <- TF-IDF, SafeSelectKBest, LSA, split
│   ├── plots.py             <- Gaya grafik dan format angka Indonesia
│   ├── evaluation.py        <- Kriteria sukses, metrik, hasil vs kriteria
│   ├── dashboard_data.py    <- Memuat artefak dan menyiapkan tabel untuk dashboard (dipakai juga notebook 06)
│   ├── lokasi.py            <- Koordinat kota dan normalisasi nama provinsi untuk peta dashboard
│   └── modeling/            <- classify.py, cluster.py, associate.py, similarity.py
│
├── tests/                   <- pytest untuk setiap modul src/ + penegak standar notebook
├── scripts/
│   ├── run_notebooks.py     <- Restart and run all, output disimpan
│   └── check_notebooks.py   <- Cek struktur notebook (pertanyaan, insight, kesimpulan)
├── models/                  <- clf_it.joblib, cluster_it.joblib, similarity.joblib (dibuat notebook 05a-05d)
├── reports/
│   ├── figures/             <- Grafik per notebook (02, 03, 04, 05a sampai 05d, 06), tangkapan layar dashboard/ dan portofolio/
│   └── metrics/             <- bq1.json sampai bq5.json
├── app/
│   ├── streamlit_app.py     <- Dashboard "Peta Kerja IT" 5 halaman
│   ├── ui.py                <- Komponen tampilan, warna, dan grafik Altair dashboard
│   ├── peta.py              <- Peta provinsi interaktif (choropleth)
│   ├── assets/              <- Batas provinsi Indonesia (GeoJSON Natural Earth)
│   └── static/              <- Font lokal dan foto header (kredit di static/img/KREDIT.md)
└── references/
    ├── kriteria_sukses.json <- Kriteria sukses yang dikunci di notebook 01
    └── data_dictionary.md   <- Jenis atribut setiap kolom
```

`PRODUCT.md` mencatat pengguna, tujuan, dan batasan desain dashboard.

## 6. Cara Menjalankan

```bash
# 1. Siapkan environment (Python 3.14; versi library dikunci di requirements.txt)
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS/Linux
pip install -r requirements.txt

# 2. Jalankan tes
pytest

# 3. Jalankan semua notebook berurutan (restart and run all, output disimpan).
#    Data dibekukan pada 30 Nov 2026 (src/config.py: DATA_FREEZE), sehingga notebook 02 (crawling)
#    dilewati dan notebook 03 sampai 06 memakai data/interim/jobs_merged.parquet yang ikut di-commit.
#    Perintah ini juga bekerja dari clone baru tanpa data mentah.
python scripts/run_notebooks.py
python scripts/check_notebooks.py notebooks/*.ipynb

# 4. (Opsional) Menambah putaran crawling. Hasil disimpan ke data/raw/, satu berkas per hari, tidak pernah ditimpa.
python -m src.crawler --max-pages 1 --dry-run   # demo 1 halaman tanpa menyimpan
#    Untuk akumulasi: set DATA_FREEZE = None, jalankan `python -m src.crawler` tiap 2 sampai 3 hari,
#    lalu `python scripts/run_notebooks.py --with-crawl` dan perbarui angka di insight.

# 5. Jalankan dashboard "Peta Kerja IT" (5 halaman, memuat artefak yang sudah disimpan; tidak melatih ulang)
#    Model sudah ikut di-commit; jalankan ulang langkah 3 hanya bila data atau kode modeling diubah.
streamlit run app/streamlit_app.py --server.address localhost
```

Catatan reprodusibilitas: dari salinan bersih (tanpa data mentah dan tanpa model), langkah 3 menghasilkan ulang kelima `reports/metrics/bq*.json`, keempat dataset di `data/processed/`, dan ketiga model secara identik. Notebook 06 membaca riwayat git untuk membuktikan kriteria dikunci sebelum modeling. Repo di GitHub diterbitkan sebagai satu commit, jadi saat dijalankan ulang dari clone (atau dari ZIP) bagian itu dilewati dengan pesan, bukan error; output yang tersimpan tetap memuat urutan commit dari riwayat pengembangan.

### Deploy ke Streamlit Community Cloud

Dashboard bisa dibuka publik tanpa server sendiri. Semua yang dibutuhkan sudah ada di repo: model di `models/`, dataset di `data/processed/`, metrik di `reports/metrics/`, serta font dan gambar di `app/static/`.

1. Masuk ke [share.streamlit.io](https://share.streamlit.io) dengan akun GitHub, lalu pilih **Create app** dan **Deploy a public app from GitHub**.
2. Isi repository dengan repo ini, branch `main`, dan main file path `app/streamlit_app.py`.
3. Buka **Advanced settings** dan pilih **Python 3.14** (tidak bisa diubah setelah deploy; ubah berarti hapus lalu deploy ulang).
4. Klik **Deploy**. Streamlit memasang `app/requirements.txt` (dependensi dashboard saja, versi dikunci) dan memakai tema serta font dari `.streamlit/config.toml`.

Dashboard tidak memakai rahasia apa pun. Bila suatu saat butuh, isi lewat menu **Secrets** di Streamlit, jangan di repo (`.streamlit/secrets.toml` sudah ada di `.gitignore`). Aplikasi gratis akan tidur setelah lama tidak dibuka; kunjungan berikutnya membangunkannya dalam beberapa detik. Setiap push ke `main` memicu deploy ulang otomatis.

## 7. Hasil Utama

| BQ | Hasil | Kriteria |
|---|---|---|
| BQ1 | Linear SVM (TF-IDF unigram, chi2 k = 3.000, terkalibrasi) mencapai **F1 kelas IT 0,907** pada 173 lowongan uji (precision 0,971, recall 0,850, PR-AUC 0,988); baseline F1 0. Kata penentu IT (koefisien Logistic Regression sebagai *explainer*, sepakat 98,3% dengan model final): *it, user, security, testing, infrastructure*; Non-IT: *target, sales, marketing, penjualan, excel*. Urutan langkah yang bocor akan menaikkan F1 secara semu 6,8 poin. | Tercapai |
| BQ2 | Tiga peran IT: **Software Developer** (72; SQL, database, CI/CD, Git, API, React, Java), **Analis Bisnis, QA & Manajemen Proyek** (70; business analysis, testing, project management, Agile, Jira), dan **Infrastruktur, Jaringan & Keamanan** (57; jaringan, Linux, cyber security, IT support). K = 3 dipilih dengan empat bukti; stabilitas tanpa bias (20 seed baru) ARI 0,698, kurang 0,002 dari syarat 0,70. Syarat ukuran dan skill pembeda terpenuhi. | Tidak tercapai (stabilitas) |
| BQ3 | 53 rules umum dan 227 rules IT. Skill IT diminta sebagai stack: CSS ↔ HTML (lift 18,1), GCP → AWS (12,1), Kubernetes → Docker (10,5), Spring → Java (10,5). Paket umum terkuat: komunikasi + negosiasi + sales → orientasi target (lift 4,6). | Tercapai |
| BQ4 | Per iklan (2.182): IT hanya 9,26% dan satu perusahaan memasang 58,0% iklan, sebagian besar repost. Per lowongan unik (861): IT 23,34% (bidang terbesar ke-2), perusahaan terbesar hanya 11,8%. Pada kedua basis IT terpusat di Jakarta (89,6%), kurang terbuka untuk fresh graduate (12,9% vs 35,1% per iklan; 12,9% vs 22,4% per lowongan unik), dan lebih fleksibel (13,4% hybrid/WFH vs 9,4% per lowongan unik). | Tercapai |
| BQ5 | TF-IDF unigram + cosine: **Precision@5 0,696** pada 200 kueri resmi (4,3 kali tebakan acak; kueri IT 0,885). Kurang 0,004 dari target karena bidang umum yang beririsan dan label relevansi yang kasar. | Tidak tercapai |

Ringkasnya **3 dari 5 kriteria tercapai** (BQ1, BQ3, BQ4); BQ2 dan BQ5 meleset tipis dan dilaporkan apa adanya. Rincian, rekomendasi, dan keterbatasan ada di `notebooks/06_evaluation.ipynb`.

## 8. Etika dan Batasan

- Crawling mengikuti `robots.txt` Kalibrr (hanya `/root` dan `/candidate/profile` yang dilarang), memberi jeda 1,5 detik antar request, dan memakai User-Agent yang jujur.
- Hanya 25 field whitelist yang disimpan; data pribadi perekrut dan kontak perusahaan tidak disimpan.
- Data hanya mewakili lowongan yang aktif di Kalibrr pada 30 November 2026 (satu putaran crawling), bukan seluruh pasar kerja Indonesia. Satu perusahaan memasang 58,0% iklan, tetapi hampir seluruhnya repost; setelah dedup, perusahaan terbesar hanya 11,8% dari lowongan unik.
- Label `function` diisi perekrut dan mengandung noise; kamus skill dibuat manual.

## 9. Pembuat

Patrich Moratti Manurung

## 10. Kredit Aset

Dashboard memakai foto berlisensi terbuka dari Wikimedia Commons (diberi lapisan warna lewat CSS, file tidak diubah):

| Berkas | Halaman | Pembuat | Lisensi |
|---|---|---|---|
| `jakarta-sudirman.jpg` | Ringkasan | Robin Widjaja | CC BY-SA 4.0 |
| `cek-kode.jpg` | Cek Lowongan IT | Markus Spiske | CC0 |
| `peran-tim.jpg` | Peta Peran IT | Robert Scoble | CC BY 2.0 |
| `paket-css.jpg` | Paket Skill | Sai Kiran Anagani | CC0 |
| `mirip-laptop.jpg` | Lowongan Mirip | Shixart1985 | CC BY 2.0 |

Batas provinsi dari Natural Earth (domain publik); font Plus Jakarta Sans dan DM Sans (SIL Open Font License 1.1). Tautan sumber lengkap ada di [`app/static/img/KREDIT.md`](app/static/img/KREDIT.md).
