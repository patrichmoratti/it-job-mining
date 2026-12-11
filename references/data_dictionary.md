# Kamus Data

Dihasilkan otomatis oleh `notebooks/03_data_understanding.ipynb` (DU-01) dari data crawling Kalibrr.

## Kolom hasil `src/cleaning.flatten_jobs`

| Kolom | dtype | Jenis atribut | Dipakai untuk |
|---|---|---|---|
| `id` | int64 | Nominal (identifier) | Deduplikasi |
| `name` | str | Teks pendek | EDA dan validasi klaster saja; TIDAK jadi fitur BQ1 (kebocoran label) |
| `function` | str | Nominal | Sumber label BQ1 (is_it), relevansi BQ5 |
| `is_it` | int8 | Biner (turunan) | Target BQ1 |
| `tenure` | str | Nominal | EDA, item asosiasi |
| `education_code` | float64 | Ordinal berkode | Diterjemahkan ke education_label |
| `education_label` | str | Ordinal | EDA, profil klaster, item asosiasi |
| `education_rank` | float64 | Ordinal (urutan) | Pengurutan jenjang |
| `experience_code` | int64 | Ordinal berkode | Diterjemahkan ke experience_label |
| `experience_label` | str | Ordinal (jenjang karier) | EDA, item asosiasi |
| `experience_rank` | float64 | Ordinal (urutan) | Pengurutan jenjang |
| `company_name` | str | Nominal | EDA konsentrasi perusahaan |
| `company_code` | str | Nominal | URL detail, CV per perusahaan (KL-08) |
| `company_info_text` | str | Teks tidak terstruktur | Eksperimen fitur BQ1 (KL-06) |
| `city` | str | Nominal | EDA (BQ4-B) |
| `province` | str | Nominal | EDA |
| `kota_grup` | str | Nominal (turunan) | EDA (BQ4-B); nama kota ID/EN dan varian Kota/Kabupaten/Regency diseragamkan ke nama dasar, 5 kota Jakarta digabung |
| `skema_kerja` | str | Nominal (turunan) | EDA (BQ4-D), item asosiasi |
| `is_open_to_fresh_grads` | bool | Biner | EDA (BQ4-C), item asosiasi |
| `salary_min` | float64 | Rasio | EDA gaji (banyak kosong) |
| `salary_max` | float64 | Rasio | EDA gaji (banyak kosong) |
| `salary_interval` | str | Nominal | Membedakan gaji bulanan dan harian |
| `salary_shown` | bool | Biner | Cek gaji ditampilkan |
| `sds_skills` | object | Set | Pembanding kamus skill saja |
| `description_html` | str | Teks tidak terstruktur (HTML) | Fitur BQ1, BQ2, BQ5, ekstraksi skill |
| `qualifications_html` | str | Teks tidak terstruktur (HTML) | Fitur BQ1, BQ2, BQ5, ekstraksi skill |
| `activation_date` | datetime64[us, UTC] | Interval (tanggal) | Rentang waktu data |
| `first_seen` | datetime64[us] | Interval (tanggal) | Akumulasi crawling |
| `last_seen` | datetime64[us] | Interval (tanggal) | Deduplikasi (snapshot terbaru) |

## Kode Kalibrr

`education_level` dan `work_experience` pada endpoint JSON berupa kode. Labelnya diambil dari halaman detail HTML (notebook 02, CR-05) dan disimpan di `data/external/kalibrr_codes.csv`:

| jenis      |   kode | label_en                          | label_id             |   urutan |
|:-----------|-------:|:----------------------------------|:---------------------|---------:|
| education  |    200 | Graduated from high school        | SMA/SMK              |        1 |
| education  |    350 | Completed vocational course       | Kursus/Vokasi        |        2 |
| education  |    450 | Completed associate's degree      | D3                   |        3 |
| education  |    550 | Bachelor's degree graduate        | S1                   |        4 |
| education  |    650 | Master's degree graduate          | S2                   |        5 |
| experience |    100 | Internship or ojt                 | Magang/OJT           |        1 |
| experience |    200 | Entry level or junior, apprentice | Entry/Junior         |        2 |
| experience |    300 | Associate or supervisor           | Associate/Supervisor |        3 |
| experience |    400 | Mid senior level or manager       | Mid-Senior/Manager   |        4 |
| experience |    500 | Director or executive             | Direktur/Eksekutif   |        5 |

## Kolom turunan (dibuat di notebook 04)

| Kolom | Asal | Keterangan |
|---|---|---|
| `desc_text`, `qual_text`, `text_raw` | `description_html`, `qualifications_html` | Teks polos (tag HTML dibuang) |
| `text_clean` | `text_raw` | Hasil `preprocess(stem=False)` untuk TF-IDF |
| `text_stem` | `text_raw` | Hasil `preprocess(stem=True)` |
| `n_words` | `text_raw` | Jumlah kata |
| `skills`, `n_skills` | `text_raw` | Skill baku hasil `src/skills.py` |
| `split_bq1` | `is_it` | `train` / `test` (stratified 80:20, random_state 42) |

## Artefak hasil modeling

| Berkas | Dibuat di | Isi |
|---|---|---|
| `data/processed/jobs_clean.parquet` | 04 | Dataset final (teks unik, kolom di atas) |
| `data/processed/it_clusters.parquet` | 05b | `id`, `cluster`, `cluster_name`, `x2d`, `y2d` untuk lowongan IT |
| `data/processed/rules_all.parquet`, `rules_it.parquet` | 05c | `antecedents`, `consequents`, `support`, `confidence`, `lift`, `kalimat` |
| `models/clf_it.joblib` | 05a | Bundel: pra-proses, model, explainer, ambang, metadata |
| `models/cluster_it.joblib` | 05b | K-Means, kolom skill, nama peran, skill pembeda, profil |
| `models/similarity.joblib` | 05d | Indeks TF-IDF, id lowongan, Precision@5 |
| `reports/metrics/bq1.json` sampai `bq5.json` | 03, 05a sampai 05d | Metrik untuk evaluasi di notebook 06 |
