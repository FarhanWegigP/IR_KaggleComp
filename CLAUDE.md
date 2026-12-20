# CLAUDE.md — Kaggle "e-Commerce Recommendation" (IR_KaggleComp)

Konteks proyek untuk Claude Code. Baca seluruh file ini sebelum mengubah apa pun.

**Sesi baru: baca [HANDOFF.md](HANDOFF.md) dulu.** Isinya status terbaru, semua eksperimen, resep FINAL8, yang sedang jalan, dan jebakan. Perbarui file itu setiap ada hasil atau keputusan baru.

## Tentang user
- Tio (Farhan Wegig), mahasiswa Sains Data UNS. Komunikasi dalam Bahasa Indonesia santai.
- Mesin: Windows, Python 3.12 (`C:\Users\Farhan Wegig\AppData\Local\Programs\Python\Python312`), GPU NVIDIA RTX (CUDA lewat XGBoost).
- Kalau mengutip paper: beri **DOI**, bukan link web; utamakan paper ≤5 tahun terakhir (kalau lebih lama, jelaskan alasannya).

## Penjelasan lomba (versi sederhana)

### Ceritanya
Ada toko online seperti Tokopedia. Toko itu mencatat semua yang dilakukan pembeli dari **1 Oktober sampai 24 Desember 2024**:
- produk apa yang dia **lihat** (`click`),
- produk apa yang dia **masukkan ke keranjang** (`cart`),
- produk apa yang dia **beli** (`buy`).

Data **minggu berikutnya (25–31 Des 2024)** disembunyikan oleh panitia. Tugas kita: **menebak barang apa yang akan dibeli tiap pembeli di minggu itu.** Ini masalah *next-week purchase prediction* / *next-basket recommendation*.

### Data yang diberikan
**a. `event.csv`: catatan aktivitas pembeli.** Contoh:

| event_time | user_id | product_id | click | cart | buy |
|---|---|---|---|---|---|
| 2024-12-20 | 101 | 555 | 1 | 1 | 0 |
| 2024-12-21 | 101 | 777 | 1 | 0 | 1 |

Cara bacanya: tanggal 20 Des, user 101 melihat produk 555 dan memasukkannya ke keranjang, tapi belum membelinya. Tanggal 21 Des, dia membeli produk 777. Satu baris = satu tanggal × user × produk, jadi tidak ada jam/sesi, hanya tanggal.

**b. `item.csv`: info tiap produk.** Isinya kategori 3 tingkat (misalnya `electronics > clocks > ...`), brand, dan harga. ID user dan ID produk sudah diacak ulang oleh panitia (tidak bermakna).

**c. `sample_submission.csv`: daftar 13.089 pembeli** yang harus ditebak. Kolom `item_ids` berisi baseline populer yang harus kita ganti.

### Yang dikumpulkan
Satu file CSV berisi, untuk setiap pembeli, **maksimal 30 produk** yang kita tebak akan dia beli:
```
user_id,item_ids
101,"555,777,900,..."
102,"123,456,..."
```

### Cara dinilai (recall@30)
Pertanyaannya: **dari semua barang yang benar-benar dibeli, berapa banyak yang ada di tebakan kita?** Semua user dijumlahkan dulu, baru dibagi sekali di akhir:
```
skor = (total barang yang kena, semua user) / (total barang yang dibeli, semua user)
```
Contoh dengan 3 user:

| User | Barang yang dibeli | Yang ada di 30 tebakan |
|---|---|---|
| A | 5 | 2 |
| B | 1 | 1 |
| C | 2 | 0 |
| **Total** | **8** | **3** |

Skor = 3/8 = **0,375**. Ini bukan rata-rata per user (yang hasilnya 0,467). Akibatnya:
- **Tebakan salah tidak mengurangi skor**, jadi 30 slot selalu diisi penuh.
- **Urutan di dalam 30 tidak berpengaruh.** Yang dihitung hanya masuk atau tidaknya.
- Hanya **30 ID unik pertama** yang dihitung; duplikat diabaikan.
- **User yang beli banyak barang lebih berpengaruh** ke skor.
- Tiap user maksimal membeli 28 barang, jadi skor 1,0 secara teori mungkin.

### Ground truth & cara mengecek sendiri
- Jawaban minggu 25–31 Des **hanya ada di server Kaggle** (private solution file). Skor test **tidak bisa dihitung sendiri**; satu-satunya cara adalah submit.
- Leaderboard **public** dihitung dari 20% user, **private** (ranking akhir) dari 80% sisanya.
- Karena itu kita pakai **validasi lokal**: minggu 18–24 Des dipura-purakan sebagai minggu rahasia. Model dilatih dari data sebelum 18 Des, lalu recall@30-nya dihitung dengan rumus yang sama persis. Ide yang menaikkan skor lokal hampir pasti menaikkan skor Kaggle.

### Baseline panitia
Semua user diberi 30 produk yang sama, yaitu produk terlaris dengan bobot pembelian yang meluruh per minggu (×0,2 per minggu ke belakang). Skornya **0,13550** public.

### Kenapa baseline mudah dikalahkan
Baseline memperlakukan semua orang sama. Padahal riwayat tiap orang ada:
- Kalau user kemarin **memasukkan produk ke keranjang tapi belum beli**, kemungkinan besar dia membelinya minggu depan.
- Kalau user **rutin beli produk yang sama**, kemungkinan dia beli lagi.
- Kalau user sering melihat produk X, tawarkan produk yang **biasa dilihat/dibeli bersama X** (co-visitation).
- Sisa slot diisi produk yang sedang laris di kategori favoritnya, lalu yang laris secara umum.

## Kompetisi (detail teknis)
- URL: https://www.kaggle.com/competitions/e-commerce-recommendation (private, Community Competition, host Hamdi Ahmad Zuhri).
- **Deadline: ±20 Des 2026.** Tim maksimal 3 (Rules menulis 10; ikuti 3). Di akhir, pilih **2 submission** untuk private LB.
- **Tugas:** untuk tiap `user_id` di `sample_submission.csv` (13.089 user), beri ≤30 `product_id` yang akan **dibeli** pada minggu rahasia **2024-12-25 s/d 2024-12-31**.
- **Format:** `user_id,item_ids` dengan `item_ids` = `"id1,id2,..."` (≤30 ID unik, integer).
- **Metrik:** global micro recall@30 = Σ|T_u ∩ P_u| / Σ|T_u|. Urutan di dalam 30 tidak berpengaruh, tebakan salah tidak dihukum, jadi **selalu isi 30 slot**. User dengan banyak pembelian lebih berbobot.
- **Leaderboard:** public = 20% user acak, private = 80% sisanya (tidak tumpang tindih).
- **Aturan penting:** data eksternal/pretrained boleh, asal tidak memuat pembelian minggu target. **Dilarang** re-identifikasi user/produk, join ke log transaksi eksternal, probing LB, berbagi kode privat antar tim. Prediksi harus bisa direproduksi dari notebook.

## Data (`data/`)
- `event_part0..7.parquet`: event.csv (15.434.216 baris) dalam Parquet, dipecah 8 bagian. Kolom: `event_time` (Date), `user_id`, `product_id`, `click`, `cart`, `buy` (int8). Satu baris = (tanggal, user, produk). Rentang 2024-10-01 s/d 2024-12-24. Baca dengan `pl.read_parquet("data/event_part*.parquet")`.
- `item.csv`: `product_id, category1, category2, category3, brand, price`. 97.209 item. **43,7% item kategorinya kosong** (`""`), 18.742 brand null. 134 path kategori unik, 3.570 brand.
- `sample_submission.csv`: 13.089 user test. **Semua user test punya riwayat di event.**
- Indeks hari: `day = (event_time - 2024-10-01).days`. Hari 78 = 18 Des, **85 = 25 Des (TEST_CUT)**. Validasi: `VAL_CUT = 78` (minggu 18–24 Des).

## Temuan EDA (sudah diverifikasi di data penuh)
- **±70% pembelian minggu depan adalah barang baru (explore)**; hanya ±30% repeat (pernah disentuh user). Riwayat saja mentok di recall ±0,29.
- User membeli ±1,15 item/minggu; median user test cuma ±8 event, dan 29% user test pernah membeli.
- Pembelian repeat: median 3 hari sejak interaksi terakhir. Recency adalah sinyal terkuat.
- Aktivitas naik tajam di Desember (minggu 18–24 Des ±1,7x Oktober). Pembeli per minggu: ±11–15k biasa, 20k di minggu terakhir.
- `cart` jarang tercatat di Oktober dan naik di Nov–Des (artefak data). Hampir semua baris punya `click=1`.
- Recall sumber kandidat (validasi cut 78, penyebut = user ber-riwayat):
  - riwayat 0,293
  - covis-klik top50 0,278 / top100 0,325
  - global pop top30 0,133 / top100 0,230 / top300 0,338
  - cat-pop 0,214
  - **click→buy** sangat kuat (fitur gain #3)
  - gabungan semua ≈0,56

## Pipeline saat ini (`ecommerce_recsys_twostage.ipynb`, v1)
Dua tahap, semua pakai **polars**:
1. **Kandidat (±287/user)**, fungsi `build(cut, users)`:
   - riwayat user-item,
   - covis klik same-day 28 hari (≤30 item/user-day, top30/item), dipicu 10 item terbaru, bobot 1/rank, top100/user,
   - click→buy (klik A lalu beli B dalam 0..3 hari, 56 hari, top20/item, top40/user),
   - global pop top150 (buy 7 hari),
   - top30 per kategori favorit (buy 14 hari),
   - top10 per brand favorit (buy 28 hari).
2. **Fitur (48):**
   - user-item: age, first_age, n, cart, buy, cart_age, buy_age, n7, decay, cart_pending, recency_rank,
   - skor/rank covis & c2b,
   - popularitas item (buy7/14/28, click3/7/14, cart14, trend, conv, pop_rank),
   - item (cat_id, cat1_id, brand_id, price),
   - user (n, buy, cart, age, tenure, items, n7, days, price),
   - afinitas user-cat/brand (n, age, frac), price_ratio, is_repeat.
3. **Ranker:**
   - LightGBM `LGBMRanker` lambdarank (600 tree, lr 0.04, 63 leaves), CPU,
   - XGBoost `XGBRanker` rank:ndcg (device auto cuda),
   - blend rank-normalized per user. Model/blend dipilih otomatis dari validasi.
4. **Training:**
   - label = beli di [cut, cut+7) oleh user ber-riwayat,
   - hanya user yang punya ≥1 positif di kandidat,
   - negatif di-downsample `NEG_FRAC=0.4`,
   - validasi: train cuts [57,64,71] → val 78. Final: train [64,71,78] → prediksi 85,
   - sisa slot diisi pop global minggu terakhir.
5. Output: `output/submission.csv`. `SAMPLE_FRAC` (env var) untuk uji cepat di subset user.

## Hasil sejauh ini
| Versi | Recall@30 validasi (18–24 Des) | Public LB |
|---|---|---|
| Baseline panitia (pop) | 0,133 | 0,13550 |
| Heuristik | 0,371 | – |
| LGB | 0,4051 | – |
| XGB | 0,4053 | – |
| **blend_lgb0.7 (v1, disubmit)** | **0,4065** | **0,43191 (peringkat 3)** |

- LB per 9 Des 2026: #1 0,43563, #2 0,43360, #3 kami 0,43191, #4 0,40819.
- Batas atas recall kandidat = 0,561, jadi ranker sudah mengambil ±72% dari yang bisa didapat.
- Selisih antar model ±0,001 (setara noise). **Kenaikan berikutnya harus dari kandidat & fitur, bukan model.**
- Public LB > validasi lokal: minggu test tampaknya sedikit lebih "mudah" / lebih repeat. Perlakukan validasi lokal sebagai pembanding relatif.
- Runtime di mesin user: sel validasi ±138 detik (LGB 81 detik, XGB GPU 42 detik).

## Fase 0 v2 (9 Des 2026): `v2_pipeline.py`, `v2_phase0.py`, `v2_phase0_depth.py`
- Reproduksi v1 (LGB saja): **cut 71 = 0,4146, cut 78 = 0,4048** (cand bound 0,564 / 0,562). Validasi standar sekarang memakai 2 cut ini. Train = 3 minggu sebelum cut. Cache ada di `cache/`, laporan lengkap di `output/phase0_report.txt`.
- Mesin: RTX 4050 Laptop **6 GB VRAM**, RAM 16 GB. torch/catboost/implicit belum terpasang.
- Pecahan pembelian di cut 78 (total = 1):
  - repeat hit 0,285, repeat miss 0,009. **Repeat sudah beres** (97% kena).
  - explore hit 0,120, explore di kandidat tapi rank >30 0,148 (0,084 di rank 31–100), **explore tidak di kandidat 0,438**.
- Explore yang tidak di kandidat:
  - 9% item belum pernah muncul,
  - 30% belum pernah dibeli siapa pun,
  - 47% tanpa beli 7 hari terakhir,
  - 40% kategorinya kosong,
  - hanya 43% kategorinya sama dengan riwayat user.
- Headroom kalau sumber diperdalam (satuan recall total):
  - covis semua pemicu, gap 1–3 hari, bobot tipe event: +0,025 @200, +0,055 @1000 kand/user,
  - buy-pop global rank 150–1000: +0,10 (tapi 850 kand/user tanpa sinyal personal),
  - click-pop hampir tidak berguna,
  - cat-pop klik/beli lebih dalam: ≤+0,05 @500,
  - c2b/b2b lebih dalam: ≤+0,02.
- Segmen terlemah: user dengan u_age ≥15 hari (32% pembelian, recall 0,23–0,30) dan user dengan 1–2 event (22%, recall 0,33).
- Jumlah sumber yang mengusulkan positif sangat prediktif (1 sumber: hit 33%, ≥3 sumber: >90%). Presisi rank-1 = 20%, rank 2–3 = 4,6%.
- **Kesimpulan:** target 0,6 tidak realistis. Kenaikan harus dari (a) recall explore (kandidat lebih banyak + sumber embedding/sekuensial) dan (b) ranker explore yang lebih baik (8% pembelian ada di rank 31–100).

## Fase 1 (9 Des 2026, berjalan): `v3_build.py`, `v3_run.py`, `v3_exp.py`, `v3_sasrec.py`, `v3_submit.py`
- **v3:**
  - 9 sumber, ±615 kand/user (gp400, cv2 berbobot tipe gap≤3 dengan semua pemicu, c2b/b2b dalam, cat/br dari 5 kategori/brand teratas), 100 fitur,
  - cand recall 0,563 → **0,630**,
  - tapi recall@30 nyaris tidak naik: XGB rata-rata 71/78 = **0,4108** vs v2 0,4097. LGB lebih buruk (0,4029). Positif explore tambahan rata-rata terlihat lebih lemah di semua fitur, jadi perlu sinyal user→item baru.
- **SASRec** (cut 78, 1 model): top-30 saja recall 0,356 / explore 0,108 (ranker v3 explore 0,121). Kandidat baru di luar v3 cuma +0,018@150. Nilainya sebagai fitur (`sas_pair`, `sas_gap`) untuk semua kandidat.
  - Training ±78 s/epoch: bucketing panjang + 4096 negatif.
  - Model ada di `cache/sas_{cut}.pt`, dilatih lewat `v3_sas_train_all.py`.
- **Temuan session bb** (`output/bb_*.txt`):
  - mega-sale/anomali d45–47 (15–17 Nov: buy 0 lalu 18k),
  - regime shift d76 (16 Des): buy/hari ±1,8k → 3,5–4,5k,
  - SD public LB 20% ≈ 0,0085, jadi selisih ke #1 = noise. **Pilih final dari rata-rata val 71+78, bukan public LB.**
  - Blend RRF v1+v3: +0,003–0,004 konsisten.
- **v3b** (perubahan yang dipasang):
  - count item ternormalisasi (share per jendela),
  - c2b/b2b tanpa d45–47,
  - skor covis penuh tanpa top-n (`*_full`, `*_rel`, `*_nt`) untuk semua kandidat,
  - train cuts 3 terbaru: 71←[57,60,64], 78←[64,67,71], 85←[71,74,78].
- RAM 16 GB sempit: SASRec + build v3 tidak bisa jalan bersamaan.
- **v3k** = v3b + SASRec (fitur `sas_logp`/`sas_gap`/`sas_r` + sumber top-150) + user-kNN di ruang vektor SAS (k=500, pool = pembeli 7 hari, sumber top-50 + `knn_score`/`knn_n`/`knn_rel`). File: `v3_knn.py`. Hasil (rata-rata 71/78):
  - xgb 0,4129, **xgbbin 0,4151**, lgb 0,4092, blend3 0,4165.
  - Objektif biner > ranker (sesuai H1 bb).
  - sas_logp jadi fitur #2 (gain 9,7%).
- **FINAL v1+v3k:** `output/submission_v1_v3k_blend.csv` (9 Des 2026).
  - RRF K=20, bobot rata dari v1 (LGB phase0) + v3k xgbbin + xgb + lgb.
  - Val: 71 = 0,4230, 78 = 0,4166, **rata-rata 0,4198** (v1 0,4097 → +0,010). Taksiran LB ±0,44.
  - Cek skew test vs val per segmen u_age: OK (<25%).
  - Cara bikin ulang:
    1. `python v3_sas_train_all.py`
    2. `python v3_submit.py --knn --tag v3k --models xgbbin,xgb,lgb --out submission_v3k.csv`
    3. `python v1_test_scores.py`
    4. `python v3_final.py --out submission_v1_v3k_blend.csv cache/v1_test_scores.parquet:s_lgb@1 cache/v3k_test_scores.parquet:rn_xgbbin@1 cache/v3k_test_scores.parquet:rn_xgb@1 cache/v3k_test_scores.parquet:rn_lgb@1`
  - Alternatif: `output/submission_v3k.csv` (v3k saja, val 0,4165).
- **Ablation v3k** (`v3_exp.py`, `output/v3k_exp.log`, rata-rata 71/78):
  - base 0,4129 | nosas 0,4121 | **noknn 0,4159** | nosasnoknn 0,4107 | binary 0,4151 | **lgbnn 0,4164** | lgbbin 0,4140.
  - **kNN merugikan:** dibuang = +0,003 di kedua cut. Final saat ini masih memakai kNN.
  - SASRec berguna kalau tanpa kNN (+0,005).
  - `lambdarank_norm=False` = model tunggal terbaik (H1).
  - CI dan pecahan per keranjang belum dihitung.
- **Log semua uji, hasil, dan keputusan: [EXPERIMENTS.md](EXPERIMENTS.md)**, termasuk kriteria keputusan yang disepakati sebelum ablation dan daftar yang belum dikerjakan.

## Fase 2 (10 Des 2026): `v4_dcn.py`, `v4_blend.py`, `v4_lgbnn_test.py`, `bb_v4_checks.py`
- **DCN-V2 neural re-ranker** di atas kandidat + fitur v3k yang sama. Fitur diproses dengan quantile→normal + flag hilang, tanpa embedding ID, BCE, **3 epoch** (overfit cepat setelah epoch 2–3). ±2–3 detik/epoch di GPU.
- DCN saja (3 seed): **71 = 0,4313, 78 = 0,4193, rata-rata 0,4253**, sudah mengalahkan semua blend GBDT.
- **FINAL v4: RRF DCN@3 + lgbnn@1** (LightGBM `lambdarank_norm=False`): val **0,4259** (+0,0061 vs final lama, CI90 [+0,0045, +0,0079]). File `output/submission_v4_dcn_lgbnn.csv`. Alternatif: `output/submission_v4_dcn.csv`.
- **Bug:** `cat_id`/`cat1_id`/`brand_id` di cache tidak konsisten antar proses build (kode `pl.Categorical`). GBDT cut 78/85 terkena, tapi dampaknya ±0 (uji §16: lgbnn ID stabil 0,4169 vs 0,4164). `v4_dcn.py` memetakan ulang dari item.csv (`stable_ids()`).
- Evaluasi blend validasi: `python v4_blend.py --base SPEC --cand SPEC ...` (RRF K=20 + CI90).
- Detail, grid, dan cara bikin ulang: EXPERIMENTS.md §15. Public LB v4 = **0,43394** (10 Des).
- §16: DCN dengan 4–5 cut train dan lgbnn dengan ID stabil **tidak menaikkan** final (selisih ±0,001, CI mencakup 0).
- §17 (`v5_ctx.py`): fitur konteks per user (24 `cx_*`, dihitung atas kandidat lengkap) dan bagging sampel negatif **tidak menaikkan** final. Beda sampel negatif saja menggeser skor 1 cut ±0,003, jadi resolusi validasi ±0,002–0,003. Ranker tampak jenuh di ±0,426; ruang tersisa di kandidat.

## Rencana v2 (prioritas)
1. **Naikkan recall kandidat (>0,561):**
   - covis dengan bobot tipe event (click 1, cart 3, buy 6) dan recency,
   - jendela ≤1 hari, bukan hanya same-day,
   - pemicu 20 item terakhir dengan bobot umur,
   - buy→buy dan cart→buy covis,
   - jendela covis 56 hari,
   - item2vec/ALS embedding (bisa di GPU) sebagai sumber kandidat + fitur kemiripan.
   
   Ukur setiap perubahan dengan *recall kandidat* dan pecah repeat vs explore.
2. **Fitur:**
   - rank kandidat di tiap sumber,
   - kemiripan harga/kategori dengan item yang baru dilihat,
   - jumlah sumber yang mengusulkan kandidat,
   - fitur tren menjelang hari besar,
   - jarak hari sejak item terakhir dibeli/di-cart oleh user mana pun.
3. **Lebih banyak minggu training** (5–6 cut) dan tuning `NEG_FRAC`.
4. **Opsional:** dua model terpisah untuk repeat vs explore. Cek apakah alokasi slot repeat perlu dinaikkan untuk minggu liburan.

## Konvensi kerja
- **Validasi lokal dulu, baru submit.** Bandingkan ide hanya lewat recall@30 di cut 78 (atau rata-rata beberapa cut). Jatah submit terbatas.
- Jangan pernah memakai data hari ≥ `cut` saat membangun kandidat/fitur untuk `cut` (kebocoran).
- Penyebut recall = pasangan beli di minggu target oleh user yang punya riwayat sebelum cut (sama dengan definisi test).
- Simpan eksperimen sebagai script/notebook baru (`v2_...`). Jangan menimpa notebook v1 yang sudah menghasilkan 0,43191.
- RAM: pakai tipe data kecil (Int32/Int16/Int8/Float32). Self-join covis bisa besar, jadi batasi item per user/hari.
- Instalasi: `pip install -U polars pyarrow pandas numpy lightgbm scikit-learn xgboost matplotlib ipykernel`. LightGBM butuh scikit-learn, `.to_pandas()` butuh pandas+pyarrow.
- Warning XGBoost "device mismatch" saat predict (data numpy di CPU, booster di cuda) itu aman.

## Referensi
- Li, Jullien, Ariannezhad, de Rijke (2023). *A Next Basket Recommendation Reality Check.* ACM TOIS 41(4). DOI: 10.1145/3587153. Pemisahan repeat vs explore.
- Ariannezhad dkk. (2022). *ReCANet: A Repeat Consumption-Aware Neural Network for Next Basket Recommendation in Grocery Shopping.* SIGIR '22. DOI: 10.1145/3477495.3531708.
- Li dkk. (2024). *Are We Really Achieving Better Beyond-Accuracy Performance in Next Basket Recommendation?* SIGIR '24. DOI: 10.1145/3626772.3657835.
- Pola kandidat + GBDT ranker dan co-visitation mengikuti solusi juara Kaggle **H&M Personalized Fashion Recommendations** (2022) dan **OTTO Multi-Objective RecSys** (2023). Write-up keduanya ada di forum Kaggle, tidak ber-DOI.

## Sesi v4 (10 Des 2026, mesin Linux A4000): ringkasan
- Detail lengkap: [EXPERIMENTS.md](EXPERIMENTS.md) §15. Harness: `v4_exp.py` (validasi 71/78 + `--sub`), blok fitur `v4_blocks.py`, blend test `v4_final.py`, semua submission di `output/subs/`.
- Venv: `.venv` (Python 3.12, `uv`). GPU dipakai bersama Ollama (±3 GB sisa), jadi SASRec dilatih dengan `SAS_BS=256 SAS_NNEG=2048`. XGB device diatur lewat `XGB_DEVICE`.
- Yang dipakai: **fitur skor EASE** (`v4_ease.py`, +0,0024 rata-rata xgbbin). Yang dibuang: `ctrans`/`mom`/`uprof`, model explore terpisah.
- Final sesi ini: `output/subs/FINAL_v1_e1_e3_e5_val0.4187.csv`, RRF v1@3 + E1 (xgbbin, xgb) + E3 (xgbbin, xgb) + E5 lgbnn. Validasi di mesin ini 0,4187 (v1 di mesin ini 0,4088).
- Belum dijalankan: `v4_nwb.py` (model next-week-buy), SASRec batch penuh.

## Sesi v6 (10–11 Des 2026): NWB-2 neural + hybrid
- Detail: [EXPERIMENTS.md](EXPERIMENTS.md) §16, plan: `PLAN_NWB2.md`. Model `v6_nwb2.py` (HSTU, softmax penuh, aux_next).
- Model murni: ensemble 4 model, val ±0,394. Di bawah pipeline lama, tapi menambah sinyal explore.
- **Final terbaru: `output/subs/FINAL3_v1_e1_e3_e5_h1x2_nwbens_x2_val0.4227.csv`** (val 0,4273 / 0,4180, rata-rata 0,4227; FINAL lama 0,4187).
- **Bug:** ID Categorical (`cat_id`, `cat1_id`, `brand_id`) dari `P.load` tidak deterministik antar proses. Jangan simpan model yang bergantung pada ID ini. Pakai dense rank teks.
- Ollama distop (`systemctl stop ollama`) supaya GPU penuh. Nyalakan lagi dengan `systemctl start ollama`.

## PLAN v8 (11 Des 2026): model sederhana + pengolahan data
- Detail: [EXPERIMENTS.md](EXPERIMENTS.md) §17–18, `PLAN_V8.md`.
- `v8_simple.py`: MLP kecil listwise, dibangun dari nol (46 fitur, build 10 detik/cut), val 0,4162 (ensemble 5).
- F2 `--cutdecay 0.5 --daywt 1.0` di `v4_exp.py`: xgbbin 0,4172.
- **Final terbaru: `output/subs/FINAL4_f3_f2c_v8mlp_x8_val0.4253.csv`** (0,4306 / 0,4200, rata-rata 0,4253; FINAL3 0,4227).
- User test ≈ pembeli minggu test (profil cocok dengan pembeli cut 78), jadi cut 78 adalah proksi terbaik.
- **v8 C (11 Des):** MLP + skor EASE/SAS/NWB (`v8b.py --extra`, fitur `v8_extra.py`) = model tunggal 0,4237. Ensemble 4 seed 0,4254 (= FINAL4).
- **FINAL5 = FINAL4 + c1ens@32:** `output/subs/FINAL5_f4_c1ens_x32_val0.4266.csv` (0,4305 / 0,4226). Naik di cut 78, datar di cut 71.
- Hati-hati: proses lain di `/root/yoks` bisa memakai GPU (sampai 8,4 GB). Jalankan job GPU satu per satu.
- **Kandidat lebar v8w** (`V8PFX=v8w`: + NWB top300, EASE top100, SAS top100): cakupan 0,62 → 0,6545, tapi model tunggal hanya +0,0005.
- **FINAL6 = FINAL4 + c1ens@16 + w1ens@16:** `output/subs/FINAL6_f4_c1x16_w1x16_val0.4271.csv` (0,4313 / 0,4230, rata-rata 0,4271). Naik di kedua cut vs FINAL4.
- **v9 (11 Des): matriks penggantian komponen** (EXPERIMENTS.md §21, `PLAN_V9.md`). Loss BCE menang sebagai model tunggal (0,4250), tapi blend butuh campuran listwise + BCE. GBDT di fitur v8 (`v9_gbdt.py`) lemah sendirian tapi menambah keragaman.
- **FINAL8 (terbaik, 13 Des, belum disubmit):** `output/subs/FINAL8_f7_xgbrank4seed_val0.4298.csv` = FINAL7 dg g1,g2 → scens@40 (XGB rank 4 seed + fitur RP3β/TE), 0,4336 / 0,4261.
- **FINAL7:** `output/subs/FINAL7_f6_wb_g1g2_rank_val0.4285.csv` (0,4327 / 0,4243, rata-rata 0,4285; FINAL6 0,4271). Dibuat dengan `v9_final.py`. **Public LB 0,44410** (12 Des 2026, disubmit Tio sbg sub7.csv; sebelumnya hdh.csv 0,44241, FINAL3 0,43462). FINAL7A (c1/wb → versi RP3β, val 0,4289 tapi naiknya hampir semua dari cut 71) public **0,44173**: lebih buruk. Aturan baru: perubahan wajib naik ≥+0,0005 di cut 78.
