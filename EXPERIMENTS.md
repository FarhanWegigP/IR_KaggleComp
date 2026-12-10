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
- **Build v3k tanpa kNN** + lgbnn/xgbbin + blend dengan v1, lalu bandingkan dengan final saat ini dengan CI. Sebagian terjawab di §15: lgbnn dipakai di final v4.
- **Pemilihan 2 submission final** untuk private LB. Kandidat baru di §15.

## 15. v4: Neural re-ranker DCN-V2 (10 Des 2026)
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

## 16. Uji lanjutan v4: lebih banyak minggu train DCN & ID kategori stabil di lgbnn (10 Des 2026)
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

## 17. v5: Fitur konteks per user & bagging sampel negatif (10 Des 2026)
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
