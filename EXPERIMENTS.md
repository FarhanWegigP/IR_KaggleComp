# Catatan Eksperimen — IR_KaggleComp

Log lengkap semua uji, hasil, dan keputusan untuk lomba Kaggle *e-Commerce Recommendation* (recall@30, minggu target 25–31 Des 2024).
Ringkasan pipeline ada di [CLAUDE.md](CLAUDE.md). File ini mencatat **apa yang diuji, hasilnya, dan apa yang diputuskan**.

Konvensi angka:
- **Validasi** = recall@30 lokal di cut 71 (11–17 Des) dan cut 78 (18–24 Des). Kolom "rata-rata" = rata-rata kedua cut.
- **Satuan total** = porsi dari seluruh pasangan pembelian minggu target.
- **CI90** = selang kepercayaan 90% dari bootstrap user berpasangan.

Dua sesi Claude Code bekerja paralel pada 9 Des 2026:
- **Sesi utama**: membangun pipeline (v3, v3b, v3k), training, dan submission.
- **Sesi bb**: analisa, review kritis, dan uji. Script `bb_*.py`, laporan `output/bb_*.txt`.

---

## 0. Ringkasan skor

| Versi | Cut 71 | Cut 78 | Rata-rata | Public LB | Catatan |
|---|---|---|---|---|---|
| Baseline panitia (pop) | – | 0,133 | – | 0,13550 | |
| v1 (notebook lgb0.7+xgb) | – | 0,4065 | – | **0,43191** | disubmit |
| v1 reproduksi (phase0, LGB) | 0,4146 | 0,4048 | 0,4097 | – | patokan validasi |
| v3 xgb | 0,4156 | 0,4060 | 0,4108 | – | 615 kand/user |
| Blend RRF v1+v3 | 0,4190 | 0,4093 | 0,4141 | – | |
| v3k xgb / xgbbin / lgb | – | – | 0,4129 / 0,4151 / 0,4092 | – | v3b + SASRec + kNN |
| v3k blend3 | – | – | 0,4165 | – | |
| **Final: RRF v1 + v3k(xgbbin, xgb, lgb)** | 0,4230 | 0,4166 | **0,4198** | belum | `output/submission_v1_v3k_blend.csv` |
| RRF v1 + v3x + v3k(3) | 0,4238 | 0,4169 | 0,4203 | – | frame test v3 lama tidak bisa direproduksi |
| v3k tanpa kNN (ablation) | 0,4185 | 0,4133 | 0,4159 | – | lihat §11 |
| v3k lgb `lambdarank_norm=False` (ablation) | 0,4181 | 0,4146 | 0,4164 | – | model GBDT tunggal terbaik, lihat §11 |
| v4 DCN-V2 saja (noid, 3 seed) | 0,4313 | 0,4193 | 0,4253 | – | §15, `output/submission_v4_dcn.csv` |
| **v4 final: RRF DCN@3 + lgbnn@1** | 0,4304 | 0,4214 | **0,4259** | belum | §15, `output/submission_v4_dcn_lgbnn.csv` |

Taksiran LB = validasi + ±0,022 (offset v1: 0,4319 − 0,4097). Target Tio: **LB ≥ 0,44**, setara validasi ≥ ±0,418.

---

## 1. Error analysis v3 (cut 78)
Script `bb_v3_error.py`, laporan `output/bb_v3_error_78.txt`.
- **Kandidat naik, recall@30 tidak.** Cand recall 0,562 → 0,630, tapi recall@30 v3 = xgb 0,4060 / lgb 0,3984 / blend 0,4040, sedangkan v1 0,4048. **Bottleneck-nya ranking, bukan kandidat.**
- **Hit yang hilang tidak benar-benar hilang.** Hit v1 yang lepas di v3 99,7% masih ada di kandidat v3 (median rank 48, semuanya explore).
- **Explore positif yang tidak masuk top-30:** rank 31–100 = 0,0865, rank 101–400 = 0,109 (satuan total). Di luar kandidat = 0,370.
- **Sumber:**
  - gp400 = 400 kand/user, presisi 1,06 positif per 1.000 kandidat.
  - Sumber `tr` punya kontribusi unik 0.
  - Kandidat yang hanya diusulkan 1 sumber: 407/user, presisi 0,0003.
- **Model berbeda kena di pembelian berbeda.** Hanya v1 yang kena: 0,0226. Hanya v3 yang kena: 0,0218.
- **Bobot blend v3 terbaik:** w_lgb = 0 (xgb saja).

## 2. Blend v1 + v3 tanpa training ulang
Script `bb_blend_v1v3.py`.

| | Cut 71 | Cut 78 |
|---|---|---|
| v1 | 0,4146 | 0,4048 |
| v3 xgb | 0,4156 | 0,4060 |
| RRF(1/rank) v1 + v3 blend, w = 0,5 | **0,4190** | 0,4093 |
| RRF v1 + v3 xgb, w = 0,5 | 0,4175 | **0,4105** |

**Keputusan:** blend RRF dipakai di final. Prediksi test v1 harus disimpan.

## 3. Titipan sesi utama: positif explore rank 31–100 & user dorman
Script `bb_peer_req.py`, laporan `output/bb_peer_req_78.txt`.
- **A** = positif explore di rank 31–100 (n = 1.414). **Bs** = negatif di top-30 dari user yang sama.
  - A **lebih lemah** di semua sinyal personal. cv2_r median 53 vs 23 (AUC 0,70). nsrc 2 vs 3. same_cat_last 0,36 vs 0,51.
  - Fitur pop/harga tidak membedakan (AUC 0,48–0,52).
  - 28,6% A hanya diusulkan gp.
  - Kesimpulan: ranker sudah "benar" dengan fitur yang ada, jadi perlu **sinyal user→item baru**.
- **User u_age ≥ 15** (32% pembelian):
  - Repeat hanya 0,117 (user aktif 0,376).
  - 39,4% pembelian ada di gp top-400 buy-7 hari. Jendela 2 hari tidak lebih baik dari 7 hari.
  - Dari item berkategori, hanya 30% ada di kategori yang pernah mereka sentuh (user aktif 63%).

## 4. Pergeseran data & profil user test
Script `bb_shift.py`, laporan `output/bb_shift.txt`.
- **Anomali 15–17 Nov (d45–47).** d45: buy = 0, padahal ada 155k user aktif. d47: 18.350 buy (normal ±2k). Mega-sale dan/atau buy yang ditumpuk.
- **Regime shift 16 Des (d76).** Buy/hari ±1,8k → 3,5–4,5k, user aktif ±70k → ±100k, bertahan sampai 24 Des.
- **User test lebih "recent" dari user val.** gap ≥ 15 hari: 28,9% vs 35,2% (val 71) / 33,2% (val 78). n7: 4,05 vs 3,51.
- **Taksiran recall test v1** dari recall per segmen (gap × n), dibobot komposisi user test: dari cut 71 = **0,4336** (public aktual 0,4319, cocok), dari cut 78 = 0,4071.

## 5. Noise public LB
Script `bb_lb_noise.py`.
- **Noise absolut.** Bootstrap 20% user: sd **0,0082** (cut 71) / **0,0086** (cut 78). Selisih kita ke #1 (0,0037) = noise.
- **Noise selisih berpasangan.** v1 vs RRF v1+v3 pada subset yang sama: sd 0,0024, CI90 +0,0003..+0,0086 untuk peningkatan riil +0,0045.
- **Keputusan:** pilih final dari rata-rata validasi 71+78, **bukan** dari public LB.

## 6. Pembanding final dengan CI (bb_compare)
Script `bb_compare.py` (spec `file:kolom`, `+` = blend RRF, `@w` = bobot, `--krrf`), log `output/bb_compare.txt`.

| vs v1 (rata-rata 71+78) | Selisih | CI90 | P(≤ 0) |
|---|---|---|---|
| v3 xgb | +0,0010 | [−0,0011, +0,0032] | 0,218 |
| RRF v1 + v3 blend | +0,0044 | [+0,0028, +0,0060] | 0,000 |
| RRF v1 + v3 xgb | +0,0043 | [+0,0028, +0,0058] | 0,000 |

- **v3 saja tidak signifikan.** 40% kemungkinan LB menunjukkan v3 lebih buruk dari v1.
- `bb_compare.py` juga mengeluarkan pecahan per ukuran keranjang (1 / 2 / 3+) dan tumpang tindih top-30 untuk memilih slot final kedua.

## 7. Ablation count mentah vs ternormalisasi (TIDAK JALAN)
Script `bb_ablate_counts.py`, log `output/bb_ablate_counts.txt`.
- **Run 1 dihentikan manual.** RSS 3,7 GB melebihi batas RAM yang disepakati.
- **Run 2–3 dihentikan watchdog** (RAM bebas < 1,5 GB, bersamaan dengan job SASRec sesi utama).
- **Tidak dilanjutkan.** Sesi utama langsung memasang count ternormalisasi (share per jendela) di v3b, dengan alasan arah regime shift sudah jelas.

## 8. Review kode v3b
Laporan `output/bb_review_v3b.txt`. Dasar data: `bb_sale_share.py`, `bb_sas_scale.py`.

| Kode | Temuan | Bukti | Status |
|---|---|---|---|
| K1 | Cache `{tag}_train_*` tidak terikat CFG, jadi frame lama bisa dipakai diam-diam | v3_train_* lama ada di cache | tag baru `v3s`/`v3k` |
| K2 | Filter sale hanya di c2b/b2b | 31–35% buy jendela 28 hari di cut 57–74 dari d45–47; cut 78/85 = 0% | `_ihist()` tanpa d45–47 untuk semua agregat item/covis |
| P3 | Skala skor SASRec bergeser antar cut | 17,87 (57) → 19,09 (78), naik monoton | `sas_pair` diganti `sas_logp` |
| B4 | Cache vektor user SAS dikunci `users.len()` | baca kode | kunci = hash isi himpunan |
| P5 | Skor covis mentah tidak dinormalisasi | baca kode | `*_s`/`*_full` mentah dibuang |
| R6 | Tie tanpa pemecah, hasil tidak reproducible | baca kode | `product_id` sebagai kunci kedua; 2 run identik |
| M7 | Grid bobot blend dipilih dari 2 cut yang sama | – | disetujui: bobot rata |
| M8 | Urutan dalam hari SASRec disortir menurut tipe | baca kode | ditunda |

Sisa minor setelah fix: rasio tren bias ±12% (jendela bolong 3 hari), `i_first_age` bergeser ≤ 3 hari untuk item hari sale, SASRec masih dilatih dengan hari sale.

## 9. Hipotesis strategi H1–H3
Script `bb_debate1.py` + `bb_pop_force.py`. Laporan `output/bb_debate1.txt`, `output/bb_debate1_notes.txt`.
- **H1: objektif ranker tidak sejalan dengan micro-recall.** Didukung kuat oleh ablation (§11).
  - Recall user dengan 1 item 0,43, sedangkan user dengan 2 item 0,32–0,35. Multi-buyer = 22% pembelian.
  - LambdaRank menormalisasi per user. NDCG mendiskon posisi, padahal recall@30 datar.
  - Ukuran keranjang naik menjelang akhir tahun (1,105 → 1,148).
  - `lambdarank_norm` tersedia di LightGBM 4.7.0 (sudah dicek).
- **H2: model vs top-30 terlaris untuk explore.** Model menang tipis: explore 0,120 vs pop30 0,076.
  - v3 memberi slot pop30 lebih sedikit (6,2 vs 7,7/30). Ini menjelaskan v3 ≈ v1 dan kenapa blend menang.
  - Uji "paksa pop" **ditolak** secara rata-rata (cut 71 K5 −0,003, cut 78 K5 +0,002). Ranker tidak punya sinyal regime.
- **H3: minggu test lebih repeat?** Tidak ada bukti. Share repeat per minggu stabil 0,29–0,33.
- **Usul riset:**
  - User-kNN ala TIFU-KNN (Hu dkk., SIGIR 2020, DOI: 10.1145/3397271.3401066).
  - Popularitas "saat ini" (Ji dkk., SIGIR 2020, DOI: 10.1145/3397271.3401233).
  - Fitur regime per cut.

## 10. User-kNN
Diukur sesi utama di GPU (cut 78, pool = pembeli 7 hari, skor Σ sim × bobot beli, satuan total):

| Konfigurasi | Item/user | @30 | @100 | @300 | Baru di luar v3 |
|---|---|---|---|---|---|
| k = 50 | 31 | 0,255 / exp 0,076 | – | – | – |
| k = 200 | – | – | 0,329 / exp 0,133 | 0,342 / exp 0,141 | – |
| k = 500 | 232 | – | 0,344 / exp 0,152 | 0,403 / exp 0,194 | 0,024 |
| SASRec langsung | – | – | exp 0,162 | exp 0,236 | – |

**Kritik sesi bb:**
1. kNN-SAS kalah dari SAS langsung pada ukuran yang sama, jadi informasinya redundan.
2. Kontribusi baru hanya 0,024. Menambah kandidat berisiko mengulang pola v3.
3. Skor mentah bergantung pada ukuran pool.
4. Pertanyaan self-neighbor: ternyata sudah dikeluarkan.
5. Perlu ablation.

**Diterapkan:**
- Sumber kNN top-50 (bukan 150).
- `knn_score` dinormalisasi Σ sim.
- Ablation gratis di `v3_exp.py`.

Probe ruang riwayat (TIFU) vs SAS (`bb_knn_probe.py`) **belum dijalankan**.

## 11. Kriteria keputusan (disepakati SEBELUM hasil ablation keluar)
- **Komponen dipertahankan** bila base − tanpa_komponen > 0 di **kedua** cut **dan** CI90 rata-rata > 0.
- **Zona abu-abu:** positif di kedua cut dan rata-rata ≥ 0,002 tetap dipertahankan. Kalau arahnya berlawanan antar cut, buang.
- **H1 didukung** bila lgbnn/lgbbin naik di segmen keranjang 2 **dan** 3+ di kedua cut, segmen 1 turun < 0,003, dan total ≥ base.
- **Varian baru harus mengalahkan blend v1+v3 (0,4141) dengan CI90 > 0.** Jika tidak, final = blend RRF v1 + v3 + v3k terbaik.
- **Slot final kedua** = kandidat dengan tumpang tindih top-30 terendah terhadap slot pertama, yang selisihnya tidak signifikan.

## 12. Hasil ablation v3k (`v3_exp.py`, log `output/v3k_exp.log`, 9 Des 21.31)

| Varian | Cut 71 | Cut 78 | Rata-rata | vs base |
|---|---|---|---|---|
| base (xgb rank:ndcg, SAS + kNN) | 0,4159 | 0,4099 | 0,4129 | – |
| nosas | 0,4152 | 0,4091 | 0,4121 | −0,0008 |
| **noknn** | 0,4185 | 0,4133 | **0,4159** | **+0,0030** |
| nosasnoknn | 0,4127 | 0,4088 | 0,4107 | −0,0022 |
| binary (xgb) | 0,4191 | 0,4111 | 0,4151 | +0,0022 |
| **lgbnn** (lambdarank_norm=False) | 0,4181 | 0,4146 | **0,4164** | **+0,0035** |
| lgbbin | 0,4151 | 0,4128 | 0,4140 | +0,0011 |

Tafsiran menurut kriteria §11 (titik saja; **CI dan pecahan per keranjang belum dihitung**, lihat §14):
1. **kNN merugikan.** Membuangnya menaikkan skor di kedua cut (+0,0026 / +0,0034). Menurut kriteria, kNN dibuang. **Final yang sudah dibuat masih memakai kNN.**
2. **SASRec berguna jika tanpa kNN.** noknn vs nosasnoknn = +0,0058 / +0,0045. Dengan kNN, sumbangannya hanya +0,0008 (di bawah ambang 0,002) karena keduanya tumpang tindih.
3. **H1 didukung secara total.**
   - lgbnn 0,4164 vs lgb lambdarank default 0,4092 (+0,007), dan jadi model tunggal terbaik.
   - xgb biner > xgb ndcg di kedua cut.
   - Syarat per segmen keranjang **belum diuji**.
4. **Implikasi:** v3k tanpa kNN + model lgbnn/xgbbin, di-blend dengan v1, kemungkinan > final saat ini (0,4198). Belum diuji.

## 13. Submission
- **`output/submission_v1_v3k_blend.csv`**: RRF K = 20 bobot rata, v1 (LGB phase0) + v3k xgbbin + xgb + lgb. Val 0,4198. Sanity OK (13.089 baris, 30 ID unik, ID valid).
- **`output/submission_v3k.csv`**: v3k saja (val 0,4165).
- **Cek skew test (cut 85) vs val (cut 78)** dari sesi utama, per segmen u_age (0–3 / 4–14 / 15+). Tidak ada beda > 25%.

  | | Segmen 0–3 | Segmen 4–14 | Segmen 15+ |
  |---|---|---|---|
  | Slot repeat | 8,9 → 9,6 | 6,2 → 6,7 | 3,3 → 3,0 |
  | Slot gp ≤ 30 | 4,6 → 5,7 | 7,7 → 8,6 | 13,1 → 15,4 |
  | Slot sas | 22,9 → 22,3 | 21,9 → 21,7 | 20,5 → 19,7 |
  | Slot knn | 13,6 → 13,5 | 14,5 → 14,8 | 13,1 → 12,2 |

  nsrc 5,1 → 5,1. Slot gp naik di semua segmen, konsisten dengan regime ramai.
- Cara bikin ulang: lihat CLAUDE.md bagian "FINAL v1+v3k".

## 14. Belum dikerjakan
Antrean sesi bb berhenti saat sesi ditutup 9 Des malam (status per 10 Des di akhir tiap poin):
- **CI90 + pecahan per keranjang** untuk ablation v3k (atribusi SAS/kNN dan uji H1 per segmen) via `bb_compare.py`. Belum.
- **Cek silang skew independen** (`bb_skew.py`), yang merekonstruksi blend final sendiri. Belum.
- **Probe kNN** ruang riwayat (TIFU) vs SAS (`bb_knn_probe.py`, k = 500). Belum.
- **Build v3k tanpa kNN** + lgbnn/xgbbin + blend dengan v1, lalu bandingkan dengan final saat ini dengan CI. Sebagian terjawab di §L15: lgbnn dipakai di final v4.
- **Pemilihan 2 submission final** untuk private LB. Kandidat baru di §L15.

---

## 15. Sesi v4 (10 Des 2026, mesin Linux, deadline 14:00 UTC)
Mesin: RTX A4000 16 GB (±12 GB dipakai Ollama, jadi sisa ±3 GB VRAM), RAM 64 GB, 16 core. Harness baru: `v4_lib.py`, `v4_exp.py`, `v4_blocks.py`, `v4_final.py`. Hasil per eksperimen: `output/v4_results.tsv`. Submission: `output/subs/`.

**Catatan reproduksi.**
- v1 di mesin ini: cut 71 = 0,4120, cut 78 = 0,4056, rata-rata **0,4088** (di laptop 0,4097). Kemungkinan karena versi library berbeda.
- SASRec dilatih dengan `SAS_BS=256 SAS_NNEG=2048` (karena VRAM). Sumbangannya ke E1: +0,0042 di cut 71, 0,0000 di cut 78 (laptop: +0,005–0,006 di kedua cut). Jadi SAS di sini lebih lemah.
- **Angka di bagian ini tidak bisa dibandingkan langsung dengan final laptop (0,4198).**

| Eksperimen | Isi | Cut 71 | Cut 78 | Rata-rata | Keputusan |
|---|---|---|---|---|---|
| E1 xgbbin | v3b + SAS, tanpa kNN | 0,4163 | 0,4066 | 0,4114 | dasar |
| E1 xgb | sama, rank:ndcg | 0,4124 | 0,4073 | 0,4098 | anggota blend |
| E1 tanpa SAS | ablation | 0,4121 | 0,4066 | 0,4094 | SAS = +0,002 |
| E2 | E1 + `ctrans`, `mom`, `uprof` | 0,4143 | 0,4074 | 0,4108 (blend 0,4121) | **dibuang**: arah berlawanan antar cut |
| **E3** | E1 + skor EASE (`ease_s/rel/rk`) | 0,4158 | 0,4117 | **0,4138** (blend 0,4141) | **dipakai**: blend naik di kedua cut, explore 0,123 → 0,127 di cut 78 |
| E4 | model explore terpisah (TREx) | 0,4144 | 0,4083 | 0,4113 (varian terbaik e4m) | **dibuang**: tidak lebih baik dari E1 |
| E5 | LGB `lambdarank_norm=False` | 0,4147 | 0,4080 | 0,4114 | anggota blend |

- **EASE** (`v4_ease.py`, Steck 2019, DOI: 10.1145/3308558.3313710; 30k item, λ = 300, CPU ±4 menit per cut). Sebagai sumber berdiri sendiri di cut 78: @30 0,255 / @100 0,352 (explore 0,153) / @200 0,404 (explore 0,186). Setara SASRec. Dipakai sebagai fitur, bukan sumber kandidat.
- **E2 gagal:** transisi kategori, momentum item, dan kecocokan 5 item terakhir tidak menambah sinyal di luar fitur v3b.
- **E4 gagal:** mengganti skor explore dengan model khusus explore menurunkan recall (e4r 0,4077). Merata-ratakan dengan model utama hanya menyamai.

**Blend RRF (K = 20) di validasi, dibanding v1 (0,4088):**

| Blend | Cut 71 | Cut 78 | Rata-rata |
|---|---|---|---|
| v1 + E1 (xgbbin, xgb) | 0,4186 | 0,4125 | 0,4155 |
| v1@2 + E1 + E2 | 0,4203 | 0,4132 | 0,4167 |
| v1 + E3 (xgbbin, xgb) | 0,4221 | 0,4154 | 0,4188 |
| **v1@3 + E1 + E3 + E5** | 0,4227 | 0,4146 | **0,4187** |

- Bobot v1 > 1/3 dari total tidak membantu.
- Pilihan final: **v1@3 + E1 + E3 + E5**. Naik di kedua cut dengan CI90 > 0 di masing-masing cut. v1 + E3 setara, tapi CI cut 71-nya menyentuh nol.

**Kendala sesi ini:**
- Dua LGB berjalan bersamaan saling berebut thread (oversubscription OpenMP), jadi keduanya sangat lambat. Jalankan berurutan.
- Skrip penunggu antrean yang memakai `pgrep -f` saling mendeteksi command line satu sama lain sehingga macet ±20 menit. Tunggu dengan PID, bukan pola teks.
- NWB (`v4_nwb.py`, model "beli 7 hari ke depan") sudah ditulis tapi **belum dijalankan**, karena VRAM tidak cukup.

## 16. Sesi v6: NWB-2, model neural dari nol (10–11 Des 2026)

Rencana dan log perubahan plan ada di `PLAN_NWB2.md`. Kode: `v6_nwb2.py` (model), `v6_ens.py` (ensemble RRF), `v6_feat.py` + blok `nwb` di `v4_blocks.py` (fitur hybrid).

**Model.** Prediksi beli 7 hari ke depan dengan softmax penuh atas ±91k produk.
- Sampel: (user, anchor t), satu anchor per hari.
- Komponen:
  - encoder HSTU (DOI: 10.48550/arXiv.2402.17152);
  - encoding waktu Fourier (TIDE, DOI: 10.48550/arXiv.2605.00499);
  - item tower: kategori, brand, harga, popularitas dinamis;
  - repeat head;
  - head target-attention ke top-K kandidat (xhead).
- Regularisasi:
  - `mask_future`, yaitu item yang muncul pertama kali ≥ t di-mask;
  - token dropout;
  - loss bantu klik (`aux_click`);
  - loss bantu next-event dengan encoder kausal (`aux_next`, paling penting: menghentikan kolaps setelah epoch 1).

**Bug yang ditemukan dan diperbaiki:**
- Flag regime t≥76 tidak pernah terlihat saat training, tapi dipakai saat eval. Flag dibuang; run f2–f3nb tidak valid.
- Normalisasi loss dengan `w.sum()` membatalkan bobot per anchor. Sekarang dibagi jumlah pasangan.
- **ID `cat_id`/`cat1_id`/`brand_id` dari `P.load` (Categorical polars) tidak deterministik antar proses.** Sudah dicek dengan 3 proses: nilainya berbeda. Di v6 diganti dense rank teks. Di GBDT lama, membuang ID ini (h0) justru sedikit lebih baik: blend 0,4157 vs E3 0,4141.

**Hasil model murni (recall@30):**

| Model | Cut 71 | Cut 78 |
|---|---|---|
| g4b (aux_next 1.0, 2 epoch) | – | 0,3802 |
| g11 (+xhead 150) / g12 (xk 300) | – / 0,3923 | 0,3858 / 0,3863 |
| h11 (konfigurasi g11, ID deterministik) | 0,3888 | 0,3832 |
| **Ensemble h11+g12+g5+g4a** (RRF) | **0,3954** | ±0,392 (dengan g11) |

- Masih di bawah pipeline lama (v1 0,4088). Kalah di user berat (50+ event), karena maxlen 100 memotong riwayat.
- Submission murni: `output/subs/v6_ens_h11_g12_g5_g4a.csv`.

**Hybrid.**
- h1 = E3 + fitur `nwb_s/lp/rk/gap` dari h11, yang dilatih per cut di 57–85.
- Hasil: xgbbin 0,4147, xgb 0,4143, blend **0,4174** (E3 0,4141).
- h1d (tanpa ID mentah): blend 0,4157.

**Blend final (RRF K=20):**

| Blend | Cut 71 | Cut 78 | Rata-rata |
|---|---|---|---|
| FINAL lama (v1@3 + E1 + E3 + E5) | 0,4227 | 0,4146 | 0,4187 |
| + h1@2 + h11 mentah@2 (FINAL2) | 0,4261 | 0,4176 | 0,4219 |
| **+ h1@2 + ensemble NWB@2 (FINAL3)** | **0,4273** | **0,4180** | **0,4227** |

- FINAL2 vs FINAL lama: CI90 bootstrap per user [+0,0015, +0,0055] di cut 71 dan [+0,0012, +0,0046] di cut 78.
- Bobot NWB 1–3 semuanya positif. Bobot 6 sudah merugikan.
- File:
  - `output/subs/FINAL3_v1_e1_e3_e5_h1x2_nwbens_x2_val0.4227.csv` (overlap dengan FINAL2 98%);
  - `output/subs/FINAL2_v1_e1_e3_e5_h1x2_nwbx2_val0.4219.csv`.

**Belum dicoba:**
- `rep_len` (riwayat panjang untuk repeat head/xhead), untuk user berat.
- maxlen 200 dengan bs 512.
- `rec_tau`.

## 17. Sesi v7: evaluasi mendalam dan perbaikan model terbaik (11 Des 2026)

**Evaluasi mendalam** (`v7_eval.py` → `output/v7_eval_report.txt`, model h1_xgbbin).
Porsi dari total pembelian di cut 78:

| Bagian | Porsi |
|---|---|
| Repeat kena | 0,284 |
| Repeat gagal | 0,010 |
| Explore kena | 0,129 |
| Explore di kandidat, rank 31–100 | 0,084 |
| Explore di kandidat, rank > 100 | 0,126 |
| Explore tidak di kandidat | 0,368 |

- Dari explore yang tidak di kandidat:
  - 72% tanpa jalur co-visit 1-hop ke riwayat user 28 hari;
  - 40% kategorinya kosong;
  - 35% belum pernah dibeli siapa pun;
  - 12% item belum pernah muncul.
  
  Jadi ±0,27 dari total pembelian praktis tidak terjangkau.
- Presisi explore per rank hampir datar: 11–20 = 0,005, 21–30 = 0,003, 31–40 = 0,002.
- Recall per hari di minggu target: hari ke-0 0,56, hari ke-6 0,30.
- Alokasi slot repeat vs explore sudah optimal; menukar slot paling banyak +0,0007.
- Bug analisis yang sudah diperbaiki: kategori kosong ditulis `">>"` (bukan `""`) di `P.load`.

**Evaluasi perbandingan 17 model** (`v7_cmp.py` → `output/v7_cmp_report.txt`):
- Semua GBDT hampir identik. Pertukaran tebakan dengan model terbaik ±2%, dan ±50% di antaranya berada di rank 31–60 model terbaik (noise zona abu-abu).
- Batas atas oracle union semua model: 0,495–0,50.
- Sumbangan unik terbesar: NWB g5 0,006, v1 0,004.
- Segmen lemah yang sama di semua model:
  - user tidak aktif 31+ hari: 0,21–0,23;
  - user dengan 1–2 event: 0,30–0,33;
  - item yang belum laku 7 hari terakhir: 0,15–0,22.

**Uji perbaikan** (pembanding h1: xgbbin 0,4147, xgb 0,4143, blend 0,4174):

| Uji | Hasil | Keputusan |
|---|---|---|
| Kurva belajar, cut 78 dengan 1/2/3/5 minggu training | 0,4061 / 0,4101 / 0,4099 / 0,4097 | Datar setelah 2 minggu. Kurang data **bukan** masalahnya |
| Blok `segpop`: popularitas per segmen pembeli (explore/dorman/ringan, share & lift per segmen user) | blend 0,4180 (+0,0006), xgbbin −0,001 | **Dibuang**: noise |
| Seed bagging 5× (`v7bag`) | xgbbin 0,4170 (+0,0023), xgb 0,4159 (+0,0016), blend 0,4177 | Model tunggal naik, tapi di FINAL3 netral/turun (cut 78 −0,001). **Tidak dipakai**: blend sudah meredam variansi |

**Kesimpulan:** fitur sudah jenuh, dan variansi sudah diredam oleh blend. FINAL3 (0,4227) tetap yang terbaik.

## 18. PLAN v8: model sederhana + pengolahan data (11 Des 2026, `PLAN_V8.md`)

**F0, EDA** (`v8_eda.py` → `output/v8_eda_*.txt`):
- Regime d76 hanya menaikkan volume. Komposisinya stabil: explore ±0,66, dorman ±0,17, user baru ±0,22.
- Konsentrasi pop menurun: top-150 = 0,37 → 0,31.
- **Profil user test ≈ pembeli minggu cut 78.** Contoh: event ≤2 0,216 vs 0,226; pernah beli 0,292 vs 0,299. Jadi user test = pembeli minggu test, dan cut 78 adalah proksi yang baik.
- Cart: 40% dibeli di hari yang sama, cart pending hanya ±5% target.
- Transisi sentuh → beli 1–9 hari sangat jarang (±9k pasangan) dan menambah cakupan +0,0003. Ditolak.
- Kembaran produk (kategori + brand + harga): <1% user menyentuh kembaran. Ditolak.

**F1, model sederhana dari nol** (`v8_simple.py`):
- Kandidat: riwayat 150, CV same-day 200, klik→beli same-day 100, pop 300, kategori 3×40, brand 2×20. Rata-rata ±530 per user, cand recall 0,620 di cut 78. Build 8–12 detik per cut.
- 46 fitur + 5 fitur user.
- Dilatih listwise softmax di GPU, dengan cut latih = semua cut yang labelnya < cut validasi.

| Model | Cut 71 | Cut 78 | Rata-rata |
|---|---|---|---|
| Linear 2 kepala, listwise | 0,4070 | 0,3986 | 0,4028 |
| + CMA-ES 300 langsung ke recall@30 | 0,4085 | 0,3993 | 0,4039 |
| Linear, bobot cut terbaru (decay 0,5) + CMA | 0,4108 | 0,4011 | 0,4060 |
| MLP kecil (2×64), epoch 15 | 0,4200 | 0,4104 | 0,4152 |
| MLP epoch 30 (m2) | 0,4218 | 0,4112 | 0,4165 |
| m3 decay / m4 h128 / m5 drop 0,3 / m6 | – | – | 0,4155 / 0,4159 / 0,4153 / 0,4157 |
| **Ensemble RRF m2–m6 (`v8p_mens`)** | 0,4209 | 0,4114 | 0,4162 |

- CMA-ES hampir tidak menambah untuk MLP (+0,0002). Listwise sudah dekat optimum.
- **MLP sederhana menyamai/melampaui GBDT 110 fitur** (h1 xgbbin 0,4147).

**F2, ranker GBDT dilatih ulang dengan data diproses ulang** (opsi `v4_exp.py --cutdecay --daywt`):

| Varian xgbbin (fitur h1) | Cut 71 | Cut 78 | Rata-rata |
|---|---|---|---|
| h1 (pembanding) | 0,4172 | 0,4122 | 0,4147 |
| f2a: bobot cut exp(−0,5·Δminggu) | 0,4181 | 0,4107 | 0,4144 |
| f2b: bobot positif exp(−hari_beli/6) | 0,4179 | 0,4145 | 0,4162 |
| **f2c: keduanya** | **0,4203** | **0,4140** | **0,4172** |

- Bobot label per hari beli berhasil: pembelian awal minggu lebih bisa ditebak, pembelian akhir minggu lebih bising.
- xgb (ranker) dengan bobot cut lebih buruk (0,4122).

**F3, blend:**
- FINAL3 dengan h1_xgbbin diganti f2c_xgbbin, ditambah ensemble MLP v8.
- Bobot v8 4/6/8/10/14 → 0,4240 / 0,4249 / **0,4253** / 0,4247 / 0,4236. Area stabil di 6–10.
- **FINAL4** (bobot 8): cut 71 = 0,4306 (+0,0033, CI90 [+0,0010, +0,0056]), cut 78 = 0,4200 (+0,0020, CI90 [+0,0002, +0,0039]), rata-rata **0,4253**.
- File: `output/subs/FINAL4_f3_f2c_v8mlp_x8_val0.4253.csv`. Overlap dengan FINAL3 89%.

## 19. v8 lanjutan A–E (11 Des 2026, `v8b.py`, `v8_extra.py`)

Kontrol: MLP v8 m2 (a0) = 0,4194 / 0,4112, rata-rata 0,4153.

| Uji | Cut 71 | Cut 78 | Rata-rata | Keputusan |
|---|---|---|---|---|
| A1: MLP + bobot hari beli + bobot cut | 0,4190 | 0,4104 | 0,4147 | Ditolak (listwise sudah seimbang) |
| A2: MLP + bobot hari beli | 0,4194 | 0,4101 | 0,4148 | Ditolak |
| B1: cut latih harian (48..cut−7) | 0,4208 | 0,4127 | 0,4168 | Lolos, +0,0015 di kedua cut |
| B2: harian + bobot | 0,4217 | 0,4120 | 0,4169 | Setara B1 |
| D1a: MLP + target attention ke 50 item riwayat, 3 epoch | 0,4007 | 0,4023 | 0,4015 | Ditolak |
| D1b: idem tanpa embedding ID item, 6 epoch | 0,4149 | 0,4056 | 0,4103 | Ditolak |
| D2: attention + cut harian | latih 0,58 / val 0,343 | – | – | Ditolak: menghafal (label tumpang tindih antar cut harian + embedding ID). Dihentikan |
| **C1: MLP + skor EASE/SASRec/NWB** (`v8_extra.py`) | **0,4273** | **0,4201** | **0,4237** | **Lolos**: model tunggal terbaik |
| C1 seed 1/2/3 | 0,4261 / 0,4278 / 0,4272 | 0,4200 / 0,4189 / 0,4200 | – | Stabil |
| CD1: C + attention | 0,4210 | 0,4164 | 0,4187 | Ditolak |

- Fitur C dihitung per cut dari model yang hanya melihat hari < cut: EASE closed-form, `sas_{cut}.pt`, `v6_h11_{cut}.pt`. GBDT h1 dengan fitur yang sama hanya 0,4147. Jadi MLP listwise lebih baik memanfaatkannya, bukan karena kebocoran.
- **Ensemble 4 seed C1 (`v8p_c1ens`) sendirian: 0,4290 / 0,4218 = 0,4254, setara FINAL4 (0,4253) yang menggabungkan 15 model.**
- Proses lain (`/root/yoks/... run_test.py`) sempat memakai 8,4 GB VRAM dan menyebabkan OOM di run d1/v8_extra pertama. Sudah diulang.

**E, blend:**
- FINAL4 + c1ens bobot 8/16/24/32/48 → 0,4256 / 0,4261 / 0,4260 / **0,4266** / 0,4266.
- Bobot 32: cut 71 = 0,4305 (−0,0001, CI [−0,0025, +0,0020]), cut 78 = 0,4226 (+0,0026, CI [+0,0008, +0,0045]).
- **Tidak lolos penuh** aturan "naik di kedua cut dengan CI > 0": cut 71 datar. Tetap dibuat sebagai kandidat, karena cut 78 adalah proksi test terbaik (§18 E3).
- File: `output/subs/FINAL5_f4_c1ens_x32_val0.4266.csv`. Overlap dengan FINAL4 87,5%, dengan FINAL3 81%.

## 20. Kandidat lebar v8w (11 Des 2026, `V8PFX=v8w`)

- **Kandidat:** v8 + NWB top-300 + EASE top-100 + SASRec top-100. Rata-rata ±695 per user. Cakupan di cut 78: 0,620 → **0,6545**.
- **MLP+C di kandidat lebar:**

| Model | Cut 71 | Cut 78 | Rata-rata |
|---|---|---|---|
| w1 (hidden 64) | 0,4279 | 0,4205 | 0,4242 (c1 0,4237) |
| w2 (hidden 128) | 0,4267 | 0,4206 | 0,4237 |
| w3 (hidden 256) | – | OOM (11 GB) | Tidak diulang |
| Seed w1s1/s2/s3 | 0,4271 / 0,4265 / 0,4277 | 0,4225 / 0,4200 / 0,4204 | – |
| Ensemble w1 (4 seed) | 0,4282 | 0,4225 | 0,4254 |

- Cakupan +3,5 poin hanya memberi +0,0005 di model tunggal. Barang benar tambahan jatuh di rank bawah (plafon zona abu-abu).
- **Blend** (delta vs FINAL4):

| Blend | Cut 71 | Cut 78 | Rata-rata |
|---|---|---|---|
| FINAL5 (c1@32) | −0,0001 | +0,0026 | 0,4266 |
| F4 + w1@32 | +0,0009 | +0,0028 | 0,4271 |
| **F4 + c1@16 + w1@16** | **+0,0007** | **+0,0030** (CI [+0,0012, +0,0048]) | **0,4271** |

- **FINAL6:** `output/subs/FINAL6_f4_c1x16_w1x16_val0.4271.csv`.
- FINAL6 naik di kedua cut vs FINAL4 (point estimate). CI cut 71 masih menyentuh 0.

## 21. v9: matriks penggantian komponen (11 Des 2026, `v8b.py --loss/--model/--norm/--dropf`, `v9_gbdt.py`, `v9_blend.py`, `v9_final.py`)

Patokan c1 (MLP 2×64 listwise + fitur C, seed 0): 0,4273 / 0,4201 = 0,4237. Satu komponen diganti per run.

| Komponen | Diganti dengan | Cut 71 | Cut 78 | Rata-rata | Keputusan |
|---|---|---|---|---|---|
| Model | XGB binary (g1), fitur sama | 0,4194 | 0,4164 | 0,4179 | Kalah sendiri, berguna di blend |
| Model | XGB rank:ndcg (g2) | 0,4200 | 0,4164 | 0,4182 | Sama |
| Loss | BCE (pos_weight 20) | 0,4290 | 0,4209 | 0,4250 | **Menang** (seed 1–3: 0,4246 / 0,4236 / 0,4239) |
| Loss | BPR (64 neg) | 0,4253 | 0,4202 | 0,4228 | Buang |
| Loss | listwise suhu 0,5 | 0,4265 | 0,4210 | 0,4238 | Datar |
| Arsitektur | Residual MLP + LN (h128) | 0,4189 | OOM | – | Overfit (latih 0,49) |
| Arsitektur | DCN-v2 | 0,3823 | 0,3244 | 0,3534 | Gagal |
| Arsitektur | Set-MLP (mean/max pooling) | 0,4277 | 0,4198 | 0,4238 | Datar |
| Normalisasi | rank-gauss | 0,4284 | 0,4192 | 0,4238 | Datar sendiri, berguna di blend |
| Fitur | tanpa NWB / SAS / EASE | 0,4270 / 0,4267 / 0,4256 | 0,4182 / 0,4158 / 0,4191 | 0,4226 / 0,4213 / 0,4224 | Semua berguna, SAS paling penting |
| Kombinasi | BCE + rank-gauss | 0,4253 | 0,4196 | 0,4225 | Buang (sisa seed dihentikan) |

- Ensemble 4 seed BCE: xbens 0,4253 (= c1ens), wbens (kandidat lebar) 0,4292 / 0,4209.
- **Temuan:** mengganti c1 DAN w1 ke BCE merugikan blend (0,4256, cut 78 −0,0022 signifikan). Campuran listwise + BCE lebih baik: keragaman loss penting.
- Optimasi bobot TPE (`v9_blendopt.py`) tidak transfer antar cut → buang; bobot FINAL6 robust.
- **FINAL7 = FINAL6 − w1 + wbens@16 + g1@6 + g2@6 + x_rank@8:** 0,4327 / 0,4243 = **0,4285** (+0,0014 vs FINAL6, CI90 bawah ≈ 0 di kedua cut).
  File `output/subs/FINAL7_f6_wb_g1g2_rank_val0.4285.csv` (overlap 94,8% dg FINAL6). Bikin ulang: `python v9_final.py FINAL7_... "-w1;v8p_wbens@16;v8p_g1@6;v8p_g2@6;v8p_x_ranklw@8"`.

### 21b. Loop v9 setelah FINAL7 (11 Des 2026, malam) — semua dibandingkan dengan FINAL7 (0,4327 / 0,4243 = 0,4285)

| Eksperimen | Model tunggal (71 / 78) | Di blend | Keputusan |
|---|---|---|---|
| GBDT kandidat lebar gw1 / gw2 | 0,4196 / 0,4165; 0,4183 / 0,4173 | ≤0, ganti g2→gw2 −0,0009 signifikan | Buang |
| LightGBM lambdarank l1 (fitur v8) | 0,4195 / 0,4176 | +0,0001 | Buang |
| Ensemble 4 seed rank-gauss | – | +0,0004 di @12, datar di @8/@16 | Noise |
| Loss campuran listwise+BCE (mx0) | 0,4254 / 0,4219 | −0,0004 | Buang |
| Rank-gauss kandidat lebar (wr0) | 0,4287 / 0,4207 | 0 | Buang |
| Blend per segmen user (`v9_segblend.py`) | – | tidak transfer (−0,0008 / −0,0005) | Buang |
| NWB seed kedua h12, fitur rata-rata (`--nwb2`) | seed0 0,4281 / 0,4207; ens4 0,4278 / 0,4212 (< c1ens) | ≤+0,0001 | Buang (hanya kurangi varians, sudah tercakup ensemble seed) |
| SAS seed kedua | – | – | Dibatalkan (alasan sama dengan NWB2) |
| TLIN: regresi linear temporal riwayat→beli minggu depan (`v9_tlin.py`, λ=30000) | sumber @30 0,227 (EASE 0,255); MLP+TLIN 0,4280 / 0,4200 | −0,0002 | Buang |
| Stacker LightGBM menggantikan RRF (`v9_stack.py`) | – | 71→78 −0,0003, 78→71 −0,0032 | Buang (RRF berbobot lebih baik) |

- Kesimpulan: semua variasi di atas data/fitur yang sama sudah jenuh. Sedang dicoba: tambah cut latih 50 & 53 untuk MLP (`V8CUTS`).
| Tambah cut latih 50 & 53 untuk MLP (`V8CUTS`, c1m) | 0,4287 / 0,4188 (= c1) | −0,0003 | Buang (data Okt–Nov membantu 71, merugikan 78) |
| Sumber kandidat tren 2–3 hari per kategori favorit | positif baru di luar v8w ≤0,003 | – | Buang |
| SASRec besar (d256, len128, ep8, bs512, nneg4096; `SAS_TAG=big`) | sumber @30 0,3500 vs 0,3415; MLP `--sasrep sb` 0,4284 / 0,4201 | +0,0002 | Buang; sbg sumber langsung juga ≤0 |
| c2: MLP + semua fitur baru (SAS besar + NWB rata-rata + TLIN), 4 seed | seed 0–3 rata-rata ±0,4245; ens 0,4291 / 0,4220 (= c1ens) | ±0 | Buang |
| Target bantu "di-cart minggu depan" (`--cartw` 0,3 / 0,1) | 0,4233 / 0,4240 | ≤+0,0001 | Buang |
| h12 sebagai anggota tambahan sumber NWB di blend | – | 0 | Buang |
| GBDT v9f3 = f2c + blok `sasb` + `tlin` | 0,4198 / 0,4158 (f2c 0,4203 / 0,4140) | −0,0003 | Buang |
| Rumus blend z-score per user (ganti RRF) | – | −0,0009 / −0,0010 | Buang (RRF lebih baik) |
| wb2: BCE kandidat lebar + semua fitur baru (2 seed) | 0,4293 / 0,4206; 0,4294 / 0,4211 | +0,0001 | Buang |
| k RRF per sumber (greedy, uji silang) | – | −0,0010 / −0,0019 | Buang |
| Ukuran ensemble seed (1/2/4) | – | tidak berpengaruh | Info: tambah seed tidak berguna |
| Gabungan 3 upgrade (c1+c2ens, wb→wb2, rank→rkens) | – | +0,0004 / −0,0001 | Buang |

- **Plateau:** ±30 eksperimen setelah FINAL7, tidak ada yang lolos aturan keputusan. Perbaikan model tunggal (c2, v9f3, wb2, SAS besar) tidak lagi menggeser blend 15 model.
| LightGCN 10 epoch (`v9_lgcn.py`, graf 56 hari, 50k item, d64, 3 lapis, BPR) sbg sumber | @30 0,1907 (explore 0,066) di cut 78 | −0,0006 s/d −0,0018 (78, signifikan) | Buang sbg sumber; dicoba sbg fitur MLP (`--addf g`) |
| LightGCN sbg fitur MLP (`--addf g`, tag lgc; lg_s/lg_rel/lg_rk) | 0,4267 / 0,4206 = 0,4237 (= c1) | +lgc@8: −0,0005 / −0,0004; ganti separuh c1: −0,0002 / −0,0004 | Buang. Graf CF global tidak menambah di atas covis+EASE+SAS |
| Target encoding temporal (`v9_te.py`, `--addf te`: konversi item setelah disentuh/cart, porsi pembeli baru, porsi repeat user) | 0,4270 / 0,4205 = 0,4238 (= c1) | +tec@8: −0,0003 / −0,0004 | Buang. AUC univariat sedang (0,58 explore) tapi redundan dg ib*/r_* |
| RP3β (`v9_rp3.py`, semua item, graf 56 hari, β 0,3) sbg sumber | explore @30 0,1125 (β0), hit baru di luar v8∪v8w ≤0,009 @300 | – | Kandidat sudah jenuh; dipakai sbg fitur |
| RP3β sbg fitur MLP (`--addf r`, tag rpc) | seed0 **0,4296 / 0,4222 = 0,4259** (model tunggal terbaik); seed1–3 0,4247 / 0,4243 / 0,4259; rpcens 0,4301 / 0,4225 = 0,4263 | +rpc@8 +0,0002/+0,0003; c1→rpcens −0,0003 di 78; +rpcens@8 +0,0004/−0,0002 | Blend jenuh; diuji juga wbr (BCE lebar + r) |
| wbr: BCE kandidat lebar + r (4 seed) | 0,4256 / 0,4257 / 0,4261 / 0,4254; wbrens 0,4293 / 0,4230 = 0,4262 | wb→wbr −0,0000/−0,0006 | – |
| Semua komponen versi r (g1r 0,4203/0,4176, g2r 0,4226/0,4164, xrr 0,4279/0,4212) | model tunggal naik semua | A (wb,c1→r) +0,0007/+0,0001 = 0,4289; +g→r 0,4286; +x_rank→r 0,4285; g,xr saja 0,4283 | Buang: blend tidak naik walau semua anggota naik. Bukti kuat blend jenuh. Test 85 wbr OOM (yoks 3,8 GB), tidak dikejar |
| Label horizon beda: daywt +3 (awal minggu, dwe) / −2 (akhir minggu, dwl), + r | dwe 0,4256 / 0,4219; dwl 0,4269 / 0,4212 | +dwe+dwl@6 +0,0000/+0,0001; dg A +0,0001/+0,0003 | Buang |
| Sumber "brand user" (item terpopuler-klik 7 hari dari 3–5 brand user, di luar kandidat) | +2,9–22,7 kand/user, hit baru 0,0005–0,0019, presisi 0,0001 | – | Buang; kandidat jenuh |
| k global RRF FINAL7 (10/40/80) | – | 0,4282 / 0,4283 / 0,4279 (k20 = 0,4285) | k=20 tetap |
| Cut label parsial (`PARTIAL=1`: cut 67/74 dg label dipotong 4 hari sebelum cut val) + r | 0,4279 / 0,4210 = 0,4245 (< rpc 0,4259) | – | Buang. Label terpotong = pembelian hari 4–6 jadi negatif palsu |
| Peramal permintaan item (`v9_fc.py`, LGBM regresi item×cut harian; recall@1000 explore 0,322 vs ib7 0,311) sbg fitur + r | 0,4298 / 0,4213 = 0,4256 (= rpc) | lihat log | Buang |
| **FINAL7A** (cadangan final #2): FINAL7 dg c1ens→rpcens@16, wbens→wbrens@16 | – | 0,4334 / 0,4244 = 0,4289 (+0,0007/+0,0001, CI mencakup 0) | `output/subs/FINAL7A_rp3_c1wb_val0.4289.csv`. Tidak lolos aturan, tapi isinya beda (lindung nilai private LB). Test wbr dilatih dg `V8CPU=1` |
| Variasi β RP3 (r0 β=0, r6 β=0,6): rpb3 (r+r0+r6), rp6 | rpb3 0,4291 / 0,4225 = 0,4258; rp6 0,4295 / 0,4220 = 0,4258 (= rpc) | vs FINAL7A: +rpb3 −0,0004/+0,0003; +rp6 +0,0003/−0,0003 | Buang; β 0,3 sudah cukup |
| Bobot RRF beda utk item repeat vs explore (`v9_repblend.py`, pengali kelompok gbdt/nwb/mlp + skala repeat, setel silang) | – | setel 71→uji 78 +0,0001; setel 78→uji 71 +0,0006 | Buang (noise) |

### §21c DOE brutal (12 Des 2026, target +0,005, aturan cut 78)
- FINAL7A public 0,44173 < FINAL7 0,44410. Noise berpasangan 20% user SD ≈ 0,0013 → kemungkinan nyata. Pipeline cut 85 dicek (distribusi fitur, overlap antar model): tidak ada bug. **Aturan baru: wajib naik ≥ +0,0005 di cut 78.**
- **DOE MLP** (`output/logs/doe_run.sh`, `doe_cfg*.tsv`, hasil `doe_results.tsv`): 24 konfigurasi acak (hid, drop, lr, epoch, loss, decay cut, fitur r, wd) + 8 penghalusan, cut 78; top-6 dikonfirmasi di cut 71.
  - Efek utama cut 78: interaksi loss×wd (listwise+wd1e-3 0,4217, bce+wd1e-4 0,4213, bce+wd1e-3 0,4172), r +0,0017, lr 0,0015 +0,0013, hid 256 −0,0017 (overfit dg lr 0,003/50 ep: d07 0,4092).
  - Terbaik 2 cut: d10 (hid256, bce, lr0,0015, wd1e-4, r) 0,4302 / 0,4220 = **0,4261**; d23 0,4289 / 0,4225; d06 0,4281 / 0,4222; d17 0,4268 / 0,4230. Penghalusan e01–e08 semua 0,4204–0,4225 → **konvergen** (~0,422 di 78).
  - Blend vs FINAL7: +d10@8 +0,0000/+0,0004; +d23@8 +0,0003/+0,0001; +d06@8 −0,0003/−0,0007; 3 model −0,0009/−0,0006. Buang. → ganti keluarga: DOE GBDT.
- GBDT kitchen-sink LightGBM CPU (semua fitur, 2500 pohon): dihentikan setelah 4 jam tanpa hasil (CPU berebut).
- **DOE XGB** (20 konfigurasi, cut 78): rank > binary, depth 6 > 8 > 10 (0,404), 1000 pohon > 2500. Terbaik x04 (v8w, r,te,fc) 0,4230.
- **sc** = XGB rank:ndcg, v8 + r,te, depth 6, neg 0,2, 1000 pohon: seed 0–3 = 0,4308/0,4234, 0,4315/0,4239, 0,4308/0,4254, 0,4313/0,4243 (rata-rata ±0,4277, model tunggal terbaik). scens 0,4307 / 0,4246.
- Stacking temporal (`v9_stack2.py`, basis sa,sb,sc): 0,4231 / 0,4205 < RRF basis 0,4327 / 0,4236. Buang. Catatan: untuk val 71 tahap-2 hanya punya 1 cut latih (64).
- **FINAL8 = FINAL7 − g1 − g2 + scens@40:** 0,4336 / 0,4261 = **0,4298** (+0,0009 [−0,0007,+0,0023] / +0,0017 [+0,0004,+0,0031]). Bobot 24–60 semua naik. `python v9_final.py FINAL8_f7_xgbrank4seed_val0.4298 "-w1;v8p_wbens@16;v8p_x_ranklw@8;v8p_scens@40"`. Cut 78 sudah sering dipakai memilih, jadi kenaikan aslinya mungkin lebih kecil.

## 22. Sesi 13–14 Des 2026: XGB DOE tahap 2, cut harian, 8 lawan 8 seed
Tabel lengkap dan kesimpulan ada di [HANDOFF.md](HANDOFF.md) §8.5 dan §9. Data mentah: `output/logs/rdoe_results.tsv`, `output/logs/scale_*.log`.
- CatBoost binary k04 (0,4301 / 0,4230): di blend FINAL8 cut 78 −0,0001..−0,0007. Buang.
- r02 / r09 (1 seed) menggantikan sc di FINAL8: 0,4340 / 0,4249 dan 0,4337 / 0,4251. Tidak lolos.
- Seed tambahan: r09 dan sc sementara sama-sama rata-rata 0,4246 di cut 78.
- Build fitur `x` cut harian (`v9_xstale.py`) selesai untuk 20 cut tambahan.

---

# Lampiran: catatan sesi laptop (disalin dari branch `main`, nomor diberi awalan L)

## L15. (laptop) v4: Neural re-ranker DCN-V2 (10 Des 2026)
Script `v4_dcn.py` (DCN), `v4_blend.py` (evaluasi blend RRF + CI90), `v4_lgbnn_test.py` (skor test lgbnn), `bb_v4_checks.py` (cek pendukung).
Log: `output/v4_dcn_exp1.log`, `v4_dcn_grid1.log`, `v4_dcn_grid2.log`, `v4_blend_check.log`, `v4_blend_1.log`, `v4_blend_2.log`, `v4_dcn_test.log`, `v4_lgbnn_test.log`, `bb_v4_checks.txt`.
Paper: Wang dkk., *DCN V2*, WWW 2021. DOI: 10.1145/3442381.3450078.

**Setup.** Kandidat & fitur persis v3k (cache `v3k_train_*`, `v3k_tgt_*`, `v3k_test_85`), train cut sama dengan GBDT (71←[57,60,64], 78←[64,67,71], 85←[71,74,78]), negatif 0,15.
- Numerik: quantile transform (fit di train, 513 titik) → normal (ndtri), nilai hilang = 0 + flag hilang (84 flag). 104 fitur numerik.
- Model: DCN-V2 paralel, 3 cross layer full-rank + MLP 512-256-128 (BN, SiLU, dropout 0,15). AdamW lr 2e-3, wd 1e-4, OneCycle, batch 4096.
- Data val/test dibaca per batch dan disimpan fp16 di VRAM; recall@30 dihitung di GPU. ±2–3 detik/epoch.

**Temuan bug: kode cat_id/cat1_id/brand_id di cache tidak konsisten antar proses build** (`bb_v4_checks.py` §1).
- Kode berasal dari `pl.Categorical.to_physical()` yang urutannya tergantung proses. Ada 3 grup: {train 57/60/64, tgt71}, {train 67/71, tgt78}, {train 74/78, test85}. Antar grup, ±100% produk punya kode berbeda.
- Dampak: validasi cut 71 bersih; cut 78 dan test 85 melatih GBDT dengan kode campur. Untuk DCN, kode dipetakan ulang dari item.csv (`stable_ids()`), dan ternyata versi tanpa embedding ID (`--noid`) tetap lebih baik.
- **GBDT belum dibenahi.** Uji lanjutan: GBDT dengan ID stabil atau tanpa ID.

**Uji 1: 8 epoch (bce).** Overfit kuat: puncak di epoch 1–2 (rata-rata 0,4201), turun ke 0,3983 di epoch 8. Batch dihentikan, diganti jadwal pendek.

**Grid 1 (1 seed, `--grid`, rata-rata 71/78):**

| Varian | Cut 71 | Cut 78 | Rata-rata |
|---|---|---|---|
| e2 | 0,4279 | 0,4177 | 0,4228 |
| e3 | 0,4269 | 0,4175 | 0,4222 |
| e4 | 0,4226 | 0,4148 | 0,4187 |
| e3 lr 1e-3 | 0,4280 | 0,4179 | 0,4229 |
| e4 dropout 0,3 wd 1e-2 | 0,4233 | 0,4157 | 0,4195 |
| e3 batch 1024 | 0,4265 | 0,4175 | 0,4220 |
| list loss (softmax per user) | 0,4243 | 0,4164 | 0,4203 |
| mix (list + bce) | 0,4250 | 0,4163 | 0,4206 |
| **noid e3** | **0,4299** | **0,4198** | **0,4248** |
| small (256-128, 2 cross) | 0,4288 | 0,4172 | 0,4230 |
| wide (1024-512-256, dropout 0,3) | 0,4257 | 0,4191 | 0,4224 |

**Grid 2 (3 seed, noid, 3 epoch):** noid3 **0,4313 / 0,4193 = 0,4253** | lr 1e-3 0,4247 | small 0,4241 | tanpa kNN 0,4244. Beda dengan GBDT, kNN sedikit membantu DCN, jadi tetap dipakai.

**Verifikasi** (`bb_v4_checks.py` §2): `R.recall_report` lama memberi angka sama (0,4313). Tie di dalam user 52 baris, tie-break acak tidak mengubah hasil. Overlap top-30 DCN vs xgbbin 72%.

**Blend RRF K=20** (`v4_blend.py`, model dipotong top-300/user; BASE = final lama v1 + v3k xgbbin/xgb/lgb, direproduksi persis 0,4230 / 0,4166):

| Blend | Cut 71 | Cut 78 | Rata-rata | vs BASE [CI90] |
|---|---|---|---|---|
| BASE (final lama) | 0,4230 | 0,4166 | 0,4198 | – |
| DCN saja | 0,4313 | 0,4193 | 0,4253 | +0,0055 [+0,0037, +0,0076] |
| 4 konfigurasi DCN | 0,4301 | 0,4199 | 0,4250 | +0,0052 |
| BASE + DCN@4 | 0,4285 | 0,4203 | 0,4244 | +0,0046 |
| BASE + DCN@8 | 0,4299 | 0,4204 | 0,4251 | +0,0053 |
| DCN@3 + xgbbin | 0,4296 | 0,4195 | 0,4246 | +0,0048 |
| DCN@4 + v1 | 0,4299 | 0,4197 | 0,4248 | +0,0050 |
| DCN@2 + lgbnn | 0,4289 | 0,4213 | 0,4251 | +0,0053 |
| **DCN@3 + lgbnn** | 0,4304 | **0,4214** | **0,4259** | **+0,0061 [+0,0045, +0,0079]** |
| DCN@4 + lgbnn | 0,4311 | 0,4212 | 0,4262 | +0,0063 |
| DCN@4 + lgbnn + xgbbin | 0,4296 | 0,4200 | 0,4248 | +0,0050 |

- **DCN sendiri sudah mengalahkan semua blend GBDT.** Menambah GBDT dengan bobot rata justru menurunkan hasil.
- **DCN + lgbnn** terbaik dan menang di cut 78, minggu yang paling mirip test. Bobot 3–4 datar; dipilih 3 (opsi yang ditandai sebelum grid bobot). Selisih dengan DCN saja (+0,0006) masih noise.
- Catatan: noid3 dipilih dari 11 konfigurasi di 2 cut yang sama, jadi angkanya mungkin sedikit optimis. Konfirmasi 3 seed mengurangi risiko ini.

**Test.** DCN dilatih di [71,74,78] (2,62 juta baris, 27.959 positif), 5 seed, 3 epoch, 164 detik. lgbnn dilatih di cut yang sama (288 detik).
- Skew top-30 DCN test vs val 78 (`bb_v4_checks.py` §3): slot repeat 9,4→10,0 / 6,9→7,1 / 4,0→3,4; slot gp≤30 naik di semua segmen (4,2→5,1, 7,6→8,5, 13,2→14,7). Arahnya sama dengan GBDT di §13, semua <25%.
- Overlap top-30 submission v4 final vs final lama: 82,7%. vs DCN saja: 93,8%.

**Keputusan.**
- Final baru: **`output/submission_v4_dcn_lgbnn.csv`** (val 0,4259, +0,0061 vs final lama, CI90 > 0 di kriteria §11). Taksiran LB ±0,448.
- Kandidat slot kedua: `output/submission_v4_dcn.csv` (DCN saja, val 0,4253) atau final lama `submission_v1_v3k_blend.csv` (overlap 82,7%, lebih beragam).
- Cara bikin ulang:
  1. `python v4_dcn.py --test --noid --epochs 3 --seeds 5 --tag v4dcn`
  2. `python v4_lgbnn_test.py`
  3. `python v3_final.py --out submission_v4_dcn_lgbnn.csv cache/v4dcn_test_scores.parquet:s_dcn@3 cache/v3k_lgbnn_test_scores.parquet:s_lgbnn@1`

**Lanjutan yang masuk akal:**
- Benahi ID kategori di GBDT.
- Lebih banyak seed DCN di val.
- DCN dengan cut train lebih banyak (5 cut). Dengan NN, tambahan data mungkin lebih berguna daripada di GBDT.
- Model khusus explore (ide #2 di daftar metode).

## L16. (laptop) Uji lanjutan v4: lebih banyak minggu train DCN & ID kategori stabil di lgbnn (10 Des 2026)
Konteks: final v4 (`submission_v4_dcn_lgbnn.csv`) disubmit, **public LB 0,43394** (sebelumnya 0,43191; peringkat 2, #1 = 0,44004). Kenaikan public +0,002 vs val +0,006 masih dalam noise selisih berpasangan (sd ±0,0024, §5).
Script: `v4_dcn.py --ncuts N` (N cut cache terbaru, label selesai sebelum cut), `v4_ids.py` (ID stabil, dipakai DCN & GBDT), `v4_lgbnn.py --ids cache|stable|none`.
Log: `output/v4_ncuts.log`, `output/v4_lgbnn_ids.log`, `output/v4_blend_3.log`, `output/v4_blend_4.log`.

**Uji 1: DCN noid dengan lebih banyak minggu train** (3 seed). Cut 71 maksimal 3 cut (cache v3k 50/53 tidak ada dan tercemar mega-sale), jadi di cut 71 diuji 2 vs 3.

| Cut train | Cut 71 | Cut 78 |
|---|---|---|
| 2 (e3 / e2) | 0,4299 / 0,4307 | – |
| 3 (e3 / e2, sekarang) | **0,4313** / – | 0,4193 / 0,4186 |
| 4 (e3 / e2) | – | 0,4198 / 0,4194 |
| 5 (e3 / e2) | – | 0,4197 / 0,4199 |

Arah "lebih banyak data = lebih baik" ada, tapi jenuh: 3→5 cut di cut 78 hanya +0,0005 (noise 3-seed ±0,001).

**Uji 2: lgbnn dengan ID kategori stabil** (urutan kolom dipertahankan supaya colsample sama; satu-satunya beda = nilai ID).

| Varian | Cut 71 | Cut 78 | Rata-rata |
|---|---|---|---|
| kode cache (lgbnn lama) | 0,4181 | 0,4146 | 0,4164 |
| ID stabil | 0,4192 | 0,4147 | 0,4169 |
| tanpa ID | 0,4186 | 0,4134 | 0,4160 |

Bug ID kategori (§15) **hampir tidak berdampak ke GBDT** (cut 78, tempat kode tercampur, +0,0001). Fitur kategori memang lemah.

**Blend vs final v4** (BASE = DCN@3 + lgbnn lama, 0,4304 / 0,4214):

| Kandidat | Cut 71 | Cut 78 | vs BASE [CI90] |
|---|---|---|---|
| DCN@3 + lgbnn ID stabil | 0,4305 | 0,4205 | −0,0004 [−0,0013, +0,0003] |
| DCN@3 + lgbnn stabil + lgbnn lama | 0,4294 | 0,4215 | −0,0004 |
| DCN@3 + lgbnn tanpa ID | 0,4304 | 0,4194 | −0,0010 [−0,0018, −0,0001] |
| DCN 5 cut @3 + lgbnn lama (cut 78 saja) | – | 0,4218 | +0,0004 [−0,0009, +0,0016] |
| DCN 4 cut @3 + lgbnn lama (cut 78 saja) | – | 0,4207 | −0,0007 |
| DCN 3 cut + 5 cut + lgbnn lama (cut 78 saja) | – | 0,4207 | −0,0007 |
| DCN 3 cut + 5 cut + lgbnn stabil (cut 78 saja) | – | 0,4207 | −0,0007 |

**Keputusan:** tidak ada yang lolos kriteria §11. **Final tetap `submission_v4_dcn_lgbnn.csv`**, tidak ada submit baru. Kenaikan berikutnya kemungkinan harus dari sinyal baru (fitur konteks per user, re-ranker set-wise, atau kandidat), bukan dari jumlah data atau perbaikan ID.

## L17. (laptop) v5: Fitur konteks per user & bagging sampel negatif (10 Des 2026)
Script `v5_ctx.py` (build), `v4_dcn.py --src v5c [--drop cx_]`, `v4_lgbnn.py --src v5c [--drop cx_]`. Log: `output/v5_ctx_build.log`, `v5_dcn.log`, `v5_lgbnn.log`, `v5_blend_bag.log`.

**Masalah yang dipecahkan.** `v3_build.train_part` men-downsample negatif SEBELUM fitur dihitung, jadi statistik per user dari cache train akan bias terhadap frame val/test (lengkap). `v5_ctx.py` membangun ulang kandidat lengkap tiap cut train, menghitung fitur konteks, baru men-downsample (neg 0,15). Build 7 cut + 3 frame val/test ±3,5 menit (RAM bebas ±5 GB).
- **24 fitur konteks `cx_*`:** persentil dalam user untuk 17 kolom (sas_logp, cv1/cv2/c2b/b2b_rel, knn_score, i_buy7, i_buy1, i_click3, i_conv14, i_trend7_28, i_users7, ui_wdecay, uc_frac, ub_frac, price_ratio, nsrc); `cx_sas_dmax` (selisih ke maks user), `cx_sas_p` (softmax SAS atas kandidat user), `cx_sas_z`, `cx_buy7_rmax`, `cx_cv2_rmax`, `cx_ncand`, `cx_nrep`.
- **Cek (`v5_ctx.py check`):** nilai fitur untuk pasangan yang sama identik dengan v3k (selisih 0), positif sama (cut 74: 9.943 vs 9.944). **Tapi negatif terpilih hanya ±2/3 sama**, karena urutan baris kandidat tidak deterministik antar run (`group_by` polars). Karena itu pembanding = model di cache v5c yang sama tanpa `cx_*`.

**Hasil (rata-rata 71/78, pasangan dengan sampel yang sama):**

| Model | Cut 71 | Cut 78 | Rata-rata |
|---|---|---|---|
| DCN noid e3, tanpa cx | 0,4304 | 0,4197 | **0,4250** |
| DCN noid e3, dengan cx | 0,4301 | 0,4186 | 0,4243 |
| DCN noid e2, tanpa cx / dengan cx | 0,4298 / 0,4297 | 0,4197 / 0,4180 | 0,4248 / 0,4239 |
| lgbnn (ID stabil), tanpa cx | 0,4221 | 0,4135 | **0,4178** |
| lgbnn (ID stabil), dengan cx | 0,4182 | 0,4148 | 0,4165 |

**Fitur konteks tidak membantu** (DCN −0,0007, lgbnn −0,0013; arah lgbnn berlawanan antar cut). Dugaan: informasi relatif per user sudah tertangkap fitur rank sumber (`*_r`, `ui_recency_rank`) dan `sas_logp`/`sas_gap` yang sudah ternormalisasi.

**Noise sampel negatif.** lgbnn dengan fitur identik: v3k 0,4192 / 0,4147 vs v5c 0,4221 / 0,4135. Beda sampel negatif saja menggeser satu cut sampai ±0,003. **Resolusi validasi kita ±0,002–0,003 per model tunggal.**

**Bagging dua sampel negatif (blend RRF, BASE = final v4, 0,4304 / 0,4214):**

| Kandidat | Cut 71 | Cut 78 | vs BASE [CI90] |
|---|---|---|---|
| DCN (v3k + v5c) + lgbnn v3k | 0,4305 | 0,4211 | −0,0001 [−0,0006, +0,0004] |
| DCN v3k + lgbnn (v3k + v5c) | 0,4308 | 0,4206 | −0,0002 [−0,0009, +0,0005] |
| DCN (v3k + v5c) + lgbnn (v3k + v5c) | 0,4308 | 0,4203 | −0,0004 [−0,0011, +0,0003] |
| + DCN dengan cx | 0,4300 | 0,4202 | −0,0008 [−0,0017, −0,0000] |

**Keputusan:** fitur konteks dan bagging dibuang. **Final tetap `submission_v4_dcn_lgbnn.csv`.** Sisi ranker (model, data, fitur relatif, ensemble) tampaknya sudah jenuh di ±0,426 untuk kandidat v3k. Ruang tersisa ada di kandidat: ±37% pembelian explore tidak ada di kandidat (§1).
