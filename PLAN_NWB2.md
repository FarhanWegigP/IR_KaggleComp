# Rencana NWB-2: model neural dari nol (10 Des 2026)

## Prinsip
- **Berdiri sendiri:** tidak memakai apa pun dari pipeline lama.
  - Tidak ada bobot SASRec, kandidat co-visitation, fitur GBDT, maupun skor model lama.
  - Input hanya `event` (tanggal, user, produk, click/cart/buy) dan `item.csv`.
- **Satu model, end-to-end:** riwayat user masuk, lalu keluar skor untuk *semua* produk. Top-30 langsung jadi submission.
- **Aturan sama dengan sebelumnya:**
  - Tidak ada data hari ≥ cut.
  - Validasi di cut 71 dan 78.
  - Metrik global micro recall@30.
- **Pembanding (hanya sebagai patokan angka):** pipeline lama 0,4187 dan NWB-1 (inisialisasi SAS) 0,3585 di cut 78.
- **Plan ini fleksibel:** urutan, komponen, dan target boleh diubah kalau hasil eksperimen atau alasan teknis menunjukkan ada jalan yang lebih baik. Syaratnya:
  - alasannya logis,
  - terbukti lewat validasi cut 71/78,
  - dicatat di bagian "Log perubahan plan" (apa, kenapa, buktinya).
- **File:**
  - Kode: `v6_*.py`.
  - Cache: `cache/v6_*`.
  - Log: `output/logs/v6_*.log`.
  - Hasil: `output/v6_results.tsv`.
  - Submission: `output/subs/v6_*.csv`.
  - Catatan eksperimen: EXPERIMENTS.md §16.

## 1. Data dan sampel latih
- **Urutan event per user:** (hari, produk, tipe 1=klik 2=keranjang 3=beli), urut waktu, maksimal 200 event terakhir.
  - Satu baris event yang klik+keranjang+beli → satu token dengan tipe tertinggi plus flag lainnya.
- **Sampel = (user, anchor t):**
  - Input: riwayat user dengan hari < t.
  - Target: semua produk yang dibeli di [t, t+7).
  - Anchor **harian** dari hari 14 sampai cut−7.
  - Hanya user yang punya riwayat sebelum t dan membeli di minggu itu.
  - Perkiraan ±60 anchor × ±15 ribu pembeli = ±0,9 juta sampel. NWB-1 cuma 60 ribu, jadi ini ±15 kali lebih banyak.
  - Hari anomali d45–47 diberi bobot kecil.
- **Pembagian:**
  - Validasi cut C: anchor ≤ C−7. Anchor C−7 dipakai sebagai *early-stopping holdout*.
  - Evaluasi: pembeli di [C, C+7).
  - Test (C=85): anchor ≤ 78, prediksi untuk 13.089 user test.
- **Vocab produk:**
  - Semua produk yang muncul sebelum cut, plus satu token `[RARE]` untuk produk dengan <2 event.
  - Produk baru tetap dapat skor lewat fitur kategori/brand/harga/popularitas (lihat §2).

## 2. Arsitektur
**a. Item tower** (vektor produk, dihitung ulang per anchor):
- Embedding ID + kategori 1/2/3 + brand + bucket harga.
- **Popularitas dinamis sebelum t:** log jumlah klik/keranjang/beli 1, 3, 7, dan 14 hari, plus tren. Semuanya dari data < t, jadi tidak bocor.
- Semua masuk MLP, hasilnya vektor d.
- Dengan ini model tahu "produk ini sedang naik daun", termasuk untuk produk yang ID-nya jarang.

**b. Encoder user ala HSTU** (Zhai dkk., ICML 2024, DOI: 10.48550/arXiv.2402.17152):
- Token = item tower(produk) + embedding tipe event.
- 4 layer, d=256, *pointwise aggregated attention* (SiLU), *relative time bias*.
- **Time encoding ala TIDE** (Deng dkk., SIGIR 2026, DOI: 10.48550/arXiv.2605.00499): fitur Fourier dari (t − hari event) dan jarak antar event.
- **Konteks anchor:** hari dalam minggu, jarak ke 25 Des, flag regime ≥ d76.
- Output: vektor user u.

**c. Dua kepala ala TIDE** (repeat vs explore):
- **Explore head:** skor = u · item(produk) + bias, untuk semua produk.
- **Repeat head:** untuk produk yang ada di riwayat user, ditambah skor koreksi dari:
  - attention pooling atas kemunculan produk itu di riwayat,
  - jumlah kemunculan,
  - recency,
  - tipe terkuat (sudah di keranjang? sudah dibeli?).
- **Gate per produk:** menimbang kedua kepala, lalu hasilnya jadi satu skor akhir per produk.

## 3. Loss dan training
- **Loss utama:** *full softmax* multi-label atas semua produk, yaitu −mean log softmax(skor)[produk dibeli].
  - Vocab ±80 ribu × batch 512 masih muat di 16 GB dengan bf16, jadi tidak perlu negative sampling.
- **Loss bantu** (membantu belajar dari nol):
  - *Next-event:* tebak token berikutnya di setiap posisi urutan.
  - *Contrastive* ala BasketFormer: dua "view" riwayat yang sama (drop 20% event acak) harus punya vektor user yang mirip (InfoNCE).
- **Optimisasi:**
  - AdamW, lr 1e-3, warmup 5%, cosine, 20–40 epoch.
  - Early stopping pada recall@30 holdout.
  - Mixed precision bf16, gradient clipping 1.0.
- **Ensemble:** 3 seed, rata-rata skor.

## 4. Fase dan kriteria lolos (cut 78 dulu, lalu konfirmasi di 71)

| Fase | Isi | Target cut 78 | Waktu |
|---|---|---|---|
| F0 | Data loader, sampel anchor harian, transformer biasa + item ID, full softmax | ≥0,36 (setara NWB-1, tanpa SAS) | ±1 jam |
| F1 | + item tower (kategori/brand/harga/popularitas dinamis) + konteks waktu | ≥0,38 | ±1 jam |
| F2 | Encoder HSTU + time encoding Fourier + kepala repeat/explore + gate | ≥0,40 | ±1,5 jam |
| F3 | Loss bantu (next-event, contrastive), scale-up (d 384, 6 layer, maxlen 256), tuning lr/dropout/epoch | ≥0,41 | ±2 jam |
| F4 | Konfirmasi cut 71, ensemble 3 seed, training test (cut 85), tulis submission | rata-rata 71/78 setinggi mungkin | ±1,5 jam |

- Tiap fase diablasi satu per satu. Komponen yang tidak menaikkan recall di cut 78 dibuang.
- **Laporan per fase:**
  - recall@30 total, repeat, explore,
  - recall@100 dan @300,
  - waktu training.
- Kalau sebuah fase gagal mencapai targetnya: diagnosis (underfit/overfit, repeat vs explore yang turun), perbaiki, lalu lanjut. Tidak berhenti.

## 5. Keluaran
- `output/subs/v6_nwb2_val{skor}.csv`: submission dari model baru saja, yang menjadi target utama.
- **Opsional (hanya kalau Tio setuju):** blend dengan submission lama sebagai pembanding. Tidak dipakai kecuali diminta.

## 6. Risiko dan antisipasi
- **Model dari nol belajar lambat:** data diperbanyak 15 kali, ditambah loss bantu dan early stopping.
- **Barang ulangan (30% pembelian) melemah tanpa fitur buatan tangan:** repeat head memodelkan langsung jumlah, recency, dan tipe event.
- **Memori full softmax:** batch dikecilkan atau chunked logits. Cadangannya sampled softmax 32 ribu negatif + logQ.
- **Waktu:** total ±7 jam. Tiap fase menghasilkan angka, jadi progres terlihat terus.

## Log perubahan plan
| Tanggal | Perubahan | Alasan / bukti |
|---|---|---|
| 10 Des | F0 penuh dihentikan di epoch 2; langsung ke F2 penuh (bs 1024, lr 1.5e-3) | Setelah 1 epoch cut 78: F0 0,2431, F1 0,2920, F2 0,3304. F1/F2 jelas dominan, jadi GPU dipakai untuk konfigurasi terbaik. Batch dibesarkan supaya epoch lebih cepat. |
| 10 Des | Tambah mask produk masa depan + token dropout; tambah loss bantu "klik minggu depan" (F3 dimajukan) | Training F0/F2 overfit sejak epoch 2 (F2: 0,3253 → 0,1635 di ep 6) karena satu pembelian muncul di 7 anchor. Token dropout saja tidak cukup (f2a ep 3: 0,2848). Loss bantu klik 0,5: 0,3489 dan stabil di ep 2 (explore naik 0,067 → 0,072). |
| 10 Des | Audit penuh `v6_nwb2.py`. Bug: flag regime ≥ d76 di konteks tidak pernah aktif saat training (anchor ≤ cut−7) tapi aktif saat evaluasi. Flag dibuang, cukup hari-dalam-minggu. | Run f2–f3nb membawa bug ini, jadi konfigurasi terbaik dijalankan ulang dengan kode bersih. Bagian lain (riwayat < t, target < cut, fitur popularitas < t, mask produk masa depan, target klik, metrik) sudah dicek benar. |
| 10 Des | Sampel non-pembeli (nb_n) dibuang | f3nb ep1 0,3376 < f2c 0,3508; sinyal beli tenggelam oleh klik |
| 10 Des | aux_click 2,0 ditolak; aux_next (encoder kausal + tebak event berikutnya) dipakai | g2 0,3462 vs g1 0,3474; g3 (aux_next 0,5) 0,3623, explore 0,062 → 0,082 |
| 10 Des | aux_next dinaikkan; epoch >1 kini membantu | g4a (1,5; 1 ep) 0,3738; g4b (1,0; 2 ep) ep1 0,3748 → ep2 0,3802. Overfit hilang berkat sinyal next-event yang padat. |
| 10 Des | 4 epoch + aux_next 2,5 ditolak; repeat head diregularisasi | g5: explore naik terus (0,098 → 0,111) tapi repeat turun (0,275 → 0,258); terbaik 0,3778 < g4b 0,3802 |
| 10 Des | Sampel non-pembeli dibuang permanen; regularisasi repeat head ditolak | g7 (nb hanya next-event) 0,3733; g6 (rep_drop 0,3, hid 64) 0,3769; keduanya < g4b 0,3802 |
| 10 Des | Ensemble RRF antar-run dipakai untuk final | g4b+g6+g8 = 0,3838; +g5+g4a = 0,3891 (model tunggal terbaik 0,3802) |
| 10 Des | Geser skor repeat tidak dipakai | x1,2–x2,0 cuma +0,001–0,002 (0,3854 → 0,3874), praktis sudah terkalibrasi |
| 10 Des | d=384 tidak dipakai sebagai default (kapasitas bukan penghambat); maxlen 200 OOM di bs 1024 | g10 0,3800 vs g4b 0,3802 |
| 10 Des | Kepala target-attention (xhead) dipakai | g11 0,3858 vs g4b 0,3802 (+0,0056; noise seed ±0,001) |
| 10 Des | Ensemble final dipilih: g11 + g12 + g5 + g4a | cut 78: 0,3922 (vs 6 model 0,3916, 10 model 0,3902). F4: latih ulang di cut 85 lalu konfirmasi di cut 71 |
| 10 Des | BUG: ID Categorical polars (cat_id/cat1_id/brand_id) berbeda antar-proses. v6 diganti ID deterministik (rank teks); model hybrid dilatih ulang sebagai h11. Pipeline lama diuji tanpa ID mentah (h0). | 3 proses memberi cat_id max 3135/3108/3103 dan isi berbeda; versi rank teks konsisten (134 kategori, 14 kat-1, 3.569 brand) |
| 10 Des | Fitur cat_id/cat1_id/brand_id mentah dibuang dari ranker | h0 blend 0,4157 vs E3 0,4141 (validasi tidak turun, risiko test hilang) |
