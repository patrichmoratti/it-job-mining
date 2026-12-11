# Product

## Platform

web

## Users

Mahasiswa dan pencari kerja IT di Indonesia yang ingin memahami pasar kerja IT: seberapa besar porsinya, di kota mana, peran apa saja, skill apa yang diminta bersamaan, dan lowongan mana yang mirip. Mereka membuka dashboard sendiri di laptop atau layar sendiri (juga saat berbagi layar di Zoom/Meet), membaca dari dekat.

## Product Purpose

"Peta Kerja IT" menyajikan hasil data mining 2.182 lowongan Kalibrr (data dibekukan 30 November 2026) dalam lima halaman: Ringkasan pasar (BQ4), Cek Lowongan IT (klasifikasi, BQ1), Peta Peran IT (klaster, BQ2), Paket Skill (aturan asosiasi, BQ3), dan Lowongan Mirip (similarity, BQ5). Berhasil bila pencari kerja langsung paham posisi IT di pasar kerja dan bisa memakai model untuk mengecek, membandingkan, dan menemukan lowongan.

## Positioning

Semua angka berasal dari crawling nyata dan model yang dievaluasi jujur (data uji dipakai sekali, kriteria dikunci sebelum modeling; 3 dari 5 kriteria tercapai dan yang meleset dibahas terbuka). Dashboard menampilkan artefak notebook apa adanya, tanpa pelatihan ulang.

## Operating Context

Streamlit (app/streamlit_app.py + app/ui.py), Altair untuk grafik, CSS kustom lewat st.markdown, font lokal via static serving. Dibuka di laptop; tampilan mobile 390px harus tetap rapi tanpa geser horizontal. Bahasa antarmuka Indonesia, format angka Indonesia (koma desimal, titik ribuan).

## Capabilities and Constraints

- Navigasi lima halaman di topbar dipertahankan (urutan dan nama).
- Isi, angka, dan grafik yang ada tetap tampil; redesign hanya menyentuh layout dan warna.
- Halaman Ringkasan harus langsung menyampaikan posisi IT di pasar kerja, dihitung dari data terproses (861 lowongan unik): IT 23,3% (201 lowongan, bidang terbesar ke-2), 89,6% lowongan IT di Jakarta vs 59,5% semua lowongan, terbuka fresh graduate 12,9% vs 22,4%.
- Bahasa antarmuka untuk orang awam: tanpa istilah teknis model atau back-end (dijaga tes test_no_technical_jargon_for_users).
- Teks dari data crawling selalu di-escape sebelum masuk HTML.
- Tes AppTest (tests/test_app.py) memakai key widget yang ada; key nav, peran, mode_mirip, dll. tetap.

## Brand Commitments

- Nama "Peta Kerja IT" dan logo kotak empat (dikonfirmasi pengguna, 2026-12-01).
- Font: Plus Jakarta Sans (judul/angka) + DM Sans (teks). Diganti dari Space Grotesk atas pilihan pengguna (2026-12-01, opsi "Header biru + kontur").
- Bukan proyek atau merek KSP Cempaka; jangan memakai identitas itu.
- Preferensi tetap (pengguna, 2026-12-01): tampilan modern, minimalis, profesional, tidak kekanakan, mudah dipahami orang umum, tetapi insightful. Tema terang. Prinsip kualitas: ruang lega, angka tegas, satu aksen; judul grafik berupa temuan dengan anotasi langsung; kartu ringkas dengan kalimat ringkasan di atas angka. Dunia visual tematik (rambu, peta pulau, papan tab, konsol gelap) sudah ditolak dua kali.

## Evidence on Hand

Data nyata: data/processed (lowongan, klaster, rules), models/ (clf_it.joblib, similarity), reports/metrics (bq1 sampai bq5). Tangkapan layar: reports/figures/dashboard/. Tidak ada testimoni, pengguna, atau klaim lain; jangan mengarang.

## Product Principles

1. Satu temuan utama per halaman, dibuktikan angka nyata.
2. Jujur tentang batas model: yang meleset ditampilkan, bukan disembunyikan.
3. Bisa dipakai, bukan hanya dibaca: cek teks sendiri, saring skill, cari lowongan mirip.
4. IT selalu menjadi sorotan yang konsisten di semua grafik.

## Accessibility & Inclusion

Kontras teks minimal WCAG AA, fokus keyboard terlihat, palet grafik lolos simulasi buta warna, tanpa overflow horizontal di 390px.
