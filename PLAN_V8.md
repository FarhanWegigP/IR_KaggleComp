# PLAN v8: model sederhana + pengolahan data + desain eksperimen maksimal

Dibuat 11 Des 2026, setelah evaluasi v7 (EXPERIMENTS.md §17).

## Titik awal (fakta yang sudah terukur)
- **Terbaik:** FINAL3, val 0,4227, LB 0,43462.
- **Batas data:** ±27% pembelian tidak terjangkau. Item explore-nya tidak punya jalur co-visit, kategorinya kosong, atau belum pernah dibeli.
- **Ide yang sudah tertutup:**
  - menambah minggu training (kurva datar setelah 2 minggu);
  - fitur popularitas per segmen;
  - seed bagging;
  - kembaran produk (kategori + brand + harga): <1% user menyentuh kembaran, ±2% total yang bisa terselamatkan;
  - model NN murni (0,394).
- **Masalah yang masih terbuka:**
  - (a) presisi explore datar di rank 11–100: ranker tidak bisa membedakan;
  - (b) ranker dilatih dengan logloss, bukan dengan metrik sebenarnya (recall@30);
  - (c) minggu test adalah minggu Natal, dan belum pernah dianalisis khusus.

## Prinsip
1. Model **sederhana**, dengan parameter sedikit, dilatih atau di-tuning **dari nol**.
2. Setiap fase punya **gerbang angka**. Kalau tidak lolos, fase dihentikan dan hasilnya dicatat.
3. Validasi selalu di cut 71 dan 78. Keputusan berdasarkan rata-rata **dan** CI bootstrap per user. LB bukan dasar keputusan (noise ±0,0085).
4. Tidak ada kebocoran: semua data diambil dari hari < cut.

## F0. EDA lanjutan (±1 jam): pertanyaan yang belum pernah dijawab
| # | Pertanyaan | Kenapa penting | Keputusan yang bergantung |
|---|---|---|---|
| E1 | Apa yang berubah sejak regime shift d76 (16 Des)? Pecah komposisi pembeli: baru vs lama, dorman vs aktif, repeat vs explore, konsentrasi top item | Minggu test ada di regime ini, sedangkan sebagian besar data training sebelum d76 | Bobot sampel per regime (F2) |
| E2 | Konsentrasi pembelian per minggu: share top-30/150/1000 item dari waktu ke waktu, termasuk minggu sale d45–47 | Menjelang dan saat libur, pembelian bisa lebih terpusat. Kalau begitu, porsi skor pop perlu naik | Parameter pop di F1 |
| E3 | Profil user test vs user validasi: umur, aktivitas, pernah beli, cart pending | Memastikan alokasi slot cocok untuk populasi test | Bobot segmen |
| E4 | Berapa lama jarak antara "cart" dan "beli", dan apakah cart pending masih aktif saat libur | Cart pending adalah sinyal repeat terkuat | Fitur jendela cart |
| E5 | Horizon transisi item: apakah "disentuh dalam 3 hari terakhir → dibeli dalam 7 hari" lebih tajam daripada co-visit same-day dan c2b 0–3 hari? | Target kita horizon 7 hari, sedangkan sumber kandidat dibangun dengan horizon pendek | Sumber kandidat baru (F1) |

## F1. Model sederhana: skor parametrik + desain eksperimen (±2–3 jam)
Satu fungsi skor transparan dengan ±20 parameter. Per user, kandidat diberi skor:

```
skor(u,i) = R(u,i)        # repeat: frek × peluruhan recency^a + bonus cart pending + bonus beli
          + Σ_j w_j T_j(u,i)  # transisi item→item (covis same-day, c2b, transisi 7 hari dari E5), dipicu item terbaru user dengan peluruhan umur
          + P(i | segmen u)    # popularitas tren (jendela 1/3/7 hari, campuran ditentukan E2)
```

- Semua bobot, jendela, dan laju peluruhan **dioptimalkan langsung ke recall@30** dengan Optuna (TPE, ±300 percobaan). Ini desain eksperimen yang sistematis, bukan tuning manual.
- Tuning dilakukan di cut 57/60/64/67. Validasi di 71 dan 78, yang tidak pernah dilihat saat tuning, untuk mencegah overfit.
- Satu percobaan cukup beberapa detik di GPU/CPU (skor = operasi vektor; kandidat di-cache).
- **Gerbang F1:** ≥0,40 sendirian (heuristik lama 0,371), **atau** menaikkan FINAL3 ≥+0,003 di kedua cut.
- Kenapa model ini punya peluang: GBDT kita dilatih dengan logloss pada negatif yang di-downsample, sedangkan metrik kita recall@30 per user. Skor parametrik yang dioptimalkan langsung ke metrik punya sumber error yang berbeda, jadi berguna di blend. Parameternya sedikit, sehingga lebih tahan pergeseran regime di minggu Natal.

## F2. Pengolahan data untuk ranker (±2 jam, hanya kalau E1/E2 menunjukkan pergeseran nyata)
- Bobot sampel training per kemiripan regime: minggu setelah d76 dan minggu sale diberi bobot lebih besar.
- Label berbobot: pembelian di hari ke-0–2 minggu target lebih bisa diprediksi (recall 0,56 vs 0,30), jadi bobot label dicoba per hari. Ini memperbaiki *apa* yang dipelajari, bukan jumlah datanya.
- Ranker dilatih ulang dari nol (xgbbin + xgb), dengan fitur sama dan data diproses ulang.
- **Gerbang F2:** naik di kedua cut dengan CI90 > 0.

## F3. Gabung dan putuskan (±30 menit)
- Blend RRF dengan FINAL3. Bobot dipilih di area yang stabil (bukan satu titik puncak).
- File: `output/subs/FINAL4_*.csv`. Hanya dibuat kalau lolos gerbang.

## Ekspektasi jujur
- Kenaikan yang realistis: +0,003 sampai +0,010 di validasi.
- Lonjakan besar (+0,02 ke atas) tidak didukung data: union semua model saja 0,495.
- Peluang terbesar untuk kejutan positif ada di E1/E2 (minggu Natal). Kalau minggu test memang lebih terpusat atau lebih banyak repeat, parameter F1 yang dioptimalkan untuk regime itu bisa bernilai lebih di LB daripada di validasi.
