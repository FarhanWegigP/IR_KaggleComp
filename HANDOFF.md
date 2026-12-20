# HANDOFF — konteks lengkap proyek (baca ini dulu kalau ganti sesi)

Terakhir diperbarui: **14 Des 2026, 02:00 UTC**. Satu file ini cukup untuk melanjutkan kerja. Rincian mentah tiap uji: [EXPERIMENTS.md](EXPERIMENTS.md). Penjelasan lomba dan data: [CLAUDE.md](CLAUDE.md).

Isi: 1 Status · 2 Aturan dari Tio · 3 Lomba · 4 Skor · 5 Fakta data · 6 Pipeline · 7 Cara bikin ulang FINAL8 · 8 Semua eksperimen · 9 Yang sedang jalan · 10 Ide berikutnya · 11 Operasional & jebakan · 12 Peta file · 13 Referensi

---

## 1. Status sekarang

- **Terbaik di validasi: FINAL8**, 0,4336 (cut 71) / 0,4261 (cut 78) = **0,4298**. File `output/subs/FINAL8_f7_xgbrank4seed_val0.4298.csv`. Sudah di Google Drive Tio. **Belum disubmit.**
- **Terbaik di public LB: FINAL7 = 0,44410** (disubmit sebagai sub7.csv).
- Target Tio: naik **+0,005** dari FINAL7. Baru tercapai +0,0013 di validasi, jadi **target belum tercapai**.
- Sedang berjalan: uji adil 8 seed vs 8 seed untuk setelan ranker XGB baru, lalu uji penambahan cut latih (lihat §9).
- Deadline lomba ±20 Des 2026. Di akhir pilih **2 submission** untuk private LB.

## 2. Aturan kerja dari Tio (wajib)

- Bahasa Indonesia santai, jawaban ringkas. Kutip paper dengan **DOI**.
- Loop eksperimen terus sampai disuruh berhenti. Final baru yang lebih baik jadi patokan baru, lalu kabari.
- **Jangan terpaku di satu metode.** Kalau sudah mentok atau konvergen, ganti keluarga model lalu DOE besar-besaran.
- **Jangan submit ke Kaggle tanpa izin**, jangan probing LB, jangan memilih model dari public LB.
- **Aturan keputusan:** perubahan diterima hanya kalau naik **≥ +0,0005 di cut 78** dan **tidak turun di cut 71**, diukur di **blend**, bukan model tunggal. Bandingkan jumlah seed yang sama.
- **GPU dibagi dengan teman Tio:** pakai maksimal 50% komputasi dan ±7 GB VRAM sampai Tio bilang temannya selesai. Penerapan: `throttle50.sh` (§11).
- Hanya hentikan proses milik sendiri. `/root/yoks`, `/root/ir_kaggle`, dan `/root/venv-sentimen` **bukan** milik proyek ini.
- Cache 64 GB (`tlin_*.npy`, `ease_*.npz`, `lgcn_*.pt`) sudah dinilai aman dihapus, tapi Tio bilang **nanti dulu**.
- Commit/push hanya kalau diminta. Akhiri pesan commit dengan baris Co-Authored-By yang berlaku di sesi itu.

## 3. Lomba singkat

- Tebak ≤30 produk yang dibeli tiap user (13.089 user) pada 25–31 Des 2024. Data event 1 Okt – 24 Des 2024, 15,4 juta baris.
- Metrik: recall@30 mikro global. Urutan tidak berpengaruh, tebakan salah tidak dihukum, jadi selalu isi 30 slot.
- Public LB = 20% user, private = 80% sisanya.
- Hari ke-`d` = tanggal − 2024-10-01. **Cut** = hari pertama minggu yang ditebak. Cut 71 = 11–17 Des, cut 78 = 18–24 Des, **cut 85 = minggu test**.
- Untuk validasi cut `v`, data latih hanya boleh dari cut `c` dengan `c + 7 ≤ v`.

## 4. Skor

| Versi | Isi | Cut 71 | Cut 78 | Rata-rata | Public LB |
|---|---|---|---|---|---|
| Baseline panitia | terlaris | – | 0,133 | – | 0,13550 |
| v1 | kandidat heuristik + LGB/XGB | 0,4146 | 0,4048 | 0,4097 | 0,43191 |
| v1+v3k (laptop) | + SASRec, kNN | 0,4230 | 0,4166 | 0,4198 | – |
| v4 laptop | DCN-V2@3 + lgbnn@1 | 0,4304 | 0,4214 | 0,4259 | 0,43394 |
| FINAL (v4 Linux) | v1@3 + E1 + E3 + E5 | 0,4227 | 0,4146 | 0,4187 | – |
| FINAL2 | + hybrid NWB | 0,4261 | 0,4176 | 0,4219 | – |
| FINAL3 | + ensemble NWB-2 | 0,4273 | 0,4180 | 0,4227 | 0,43462 |
| FINAL4 | + MLP v8 | 0,4306 | 0,4200 | 0,4253 | – |
| FINAL5 | + MLP c1 (fitur EASE/SAS/NWB) | 0,4305 | 0,4226 | 0,4266 | – |
| FINAL6 | c1@16 + w1@16 | 0,4313 | 0,4230 | 0,4271 | 0,44241 (hdh.csv, diduga FINAL6, belum dipastikan) |
| **FINAL7** | w1 → BCE, + XGB, + rank-gauss | 0,4327 | 0,4243 | 0,4285 | **0,44410** |
| FINAL7A | c1/wb versi RP3β | 0,4334 | 0,4244 | 0,4289 | 0,44173 (lebih buruk) |
| **FINAL8** | XGB lama → XGB rank 4 seed | **0,4336** | **0,4261** | **0,4298** | belum disubmit |

Cara membaca skor:
- **Public LB biasanya di atas validasi** ±0,01–0,02, dan urutannya kadang beda. SD public LB (20% user) ±0,0085. Untuk selisih dua submission mirip, SD ±0,0013.
- **Noise model tunggal:** beda seed saja menggeser cut 78 sekitar ±0,0006–0,0008 SD. Beda sampel negatif pernah menggeser sampai ±0,003 (catatan laptop). **Jangan percaya hasil 1 seed.**
- **Cut 78 proksi terbaik** karena profil user test mirip pembeli minggu cut 78. Tapi cut 78 sudah dipakai memilih puluhan kali, jadi kenaikan kecil di sana kemungkinan terlalu optimis. Cut 67 dipakai sebagai bukti tambahan.
- Skor v1 di Linux 0,4120 / 0,4056 (laptop 0,4146 / 0,4048), jadi angka antar mesin jangan dibandingkan terlalu ketat.

## 5. Fakta data yang penting

- **±70% pembelian adalah barang baru (explore)**, ±30% repeat. Repeat sudah ±97% kena. Ruang naik hampir semuanya di explore.
- Pecahan pembelian cut 78 (model h1): repeat kena 0,284 · repeat gagal 0,010 · explore kena 0,129 · explore rank 31–100 0,084 · explore rank >100 0,126 · **explore tidak di kandidat 0,368**.
- Dari explore di luar kandidat: 72% tanpa jalur co-visit 1 langkah, 40% tanpa kategori, 35% belum pernah dibeli siapa pun, 12% item belum pernah muncul. Jadi ±0,27 dari total pembelian praktis tidak terjangkau.
- Oracle gabungan semua model hanya 0,495–0,50. Target 0,6 tidak realistis.
- **Anomali 15–17 Nov (d45–47):** buy 0 lalu menumpuk 18 ribu. Hari ini dibuang dari agregat item.
- **Pergeseran 16 Des (d76):** pembelian harian ±1,8 ribu → 3,5–4,5 ribu. Volumenya naik, komposisinya stabil.
- 43,7% item tanpa kategori. Kategori kosong ditulis `">>"` oleh `P.load`.
- Recall turun dari 0,56 (hari pertama minggu target) ke 0,30 (hari terakhir).
- Segmen terlemah: user tidak aktif 31+ hari (0,21–0,23), user dengan 1–2 event (0,30–0,33), item yang tidak laku 7 hari terakhir (0,15–0,22).

## 6. Pipeline

1. **Kandidat.**
   - `v8`: riwayat 150, covis klik 200, klik→beli 100, populer 300, kategori 3×40, brand 2×20. ±530/user, cakupan cut 78 0,620.
   - `v8w`: v8 + NWB top-300 + EASE top-100 + SASRec top-100. ±695/user, cakupan 0,6545.
2. **Fitur**, file `cache/{v8|v8w}{akhiran}_{cut}.parquet`:
   - tanpa akhiran: 46+5 fitur dasar dan label `y`.
   - `x`: skor EASE, SASRec, NWB (`v8_extra.py`). Paling penting di model.
   - `r`: random walk RP3β, β 0,3 (`v9_rp3.py`). `te`: target encoding temporal (`v9_te.py`).
   - `fc`: peramal permintaan item. `g`: LightGCN. Keduanya tidak terpakai di FINAL8.
3. **Model dasar:**
   - EASE (linear item-item), SASRec (`sas_{cut}.pt`), **NWB-2** (`v6_nwb2.py`, model urutan HSTU yang langsung menebak pembelian 7 hari ke depan).
4. **Ranker:** GBDT v4, MLP kecil 2×64 dengan loss listwise atau BCE (`v8b.py`), XGB rank:ndcg (`v9_gbdt.py`).
5. **Blend:** RRF berbobot, skor = Σ bobot/(20 + peringkat).

**Bobot FINAL8:**

| Komponen | File `cache/…_{cut}` | Bobot |
|---|---|---|
| v1 | `phase0_pred` (val), `v1_test_scores` (test) | 3 |
| E1 xgbbin, E1 xgb, E3 xgbbin, E3 xgb, E5 lgbnn | `v4p_e1_*`, `v4p_e3_*`, `v4p_e5_lgbnn` | 1 masing-masing |
| Ensemble NWB (h11, g12, g5, g4a) | `v6p_*` | 2 |
| f2c xgbbin | `v4p_v8f2c_xgbbin` | 2 |
| h1 xgb | `v4p_h1_xgb` | 2 |
| MLP v8 (m2–m6) | `v8p_mens` | 8 |
| c1: MLP listwise, 4 seed | `v8p_c1ens` | 16 |
| wb: MLP BCE kandidat v8w, 4 seed | `v8p_wbens` | 16 |
| x_rank: MLP normalisasi rank-gauss | `v8p_x_ranklw` | 8 |
| **sc: XGB rank, 4 seed** | `v8p_scens` | **40** |

## 7. Cara bikin ulang FINAL8

Kalau cache prediksi masih ada, cukup:
```bash
.venv/bin/python v9_final.py FINAL8_f7_xgbrank4seed_val0.4298 "-w1;v8p_wbens@16;v8p_x_ranklw@8;v8p_scens@40"
```
Skrip ini mengecek dulu rekonstruksi FINAL6. Overlap-nya harus ±1,0.

**Dari nol** (cache tidak ada di GitHub). Cut latih SAS/NWB: 50,53,57,60,64,67,71,74,78,85. Skrip antrean asli ada di `output/logs/*.sh`.
```bash
# 1. v1: python v2_phase0.py (validasi) dan python v1_test_scores.py (test)
# 2. SASRec per cut: python v3_sas_train_all.py   (di sini: SAS_BS=256 SAS_NNEG=2048)
# 3. GBDT v4: E1 tanpa blok tambahan, E3 --blocks ease (xgbbin,xgb), E5 = lgbnn. Detail di EXPERIMENTS §15
# 4. NWB per cut (h11; g12 = xk 300; g5 dan g4a lihat output/logs/*.sh):  python v6_nwb2.py --cut C --exp h11 ...
python v4_exp.py --exp h1 --blocks ease,nwb --models xgbbin,xgb --sub
python v4_exp.py --exp v8f2c --blocks ease,nwb --models xgbbin --cutdecay 0.5 --daywt 1.0 --sub
# 5. kandidat + fitur
python v8_simple.py build $(seq -s, 48 78),85 ;  V8PFX=v8w python v8b.py build 57,60,64,67,71,74,78,85
python v8_extra.py 50,53,57,60,64,67,71,74,78,85 ;  V8PFX=v8w python v8_extra.py 57,60,64,67,71,74,78,85
python v9_te.py <cut> ;  RP_BETA=0.3 python v9_rp3.py feats <cut>      # default kode RP_BETA = 0.5, jadi wajib ditulis
# 6. MLP   (seed 0 = c1 / wb0, seed lain c1s1.. / wb1..)
python v8_simple.py fit --trials 0 --model mlp --tag m2 --epochs 30    # m3–m6: epoch 15 dengan decay/hid/drop berbeda
python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --seed S --val 71,78,85 --tag c1sS
V8PFX=v8w python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --loss bce --seed S --val 71,78,85 --tag wbS
python v8b.py fit --trials 0 --epochs 30 --extra --model mlp --norm rank --val 71,78,85 --tag x_rank
# 7. XGB sc, seed 0–3 (tag sc, scs1, scs2, scs3), lalu gabung RRF jadi v8p_scens
python v9_gbdt.py --algo xgb --obj rank --depth 6 --neg 0.2 --trees 1000 --pfx v8 --addf r,te --seed S --val 71,78,85 --tag scsS
```
`v8b.py`/`v8_simple.py` menambahkan akhiran `lw` ke nama file prediksi (`v8p_{tag}lw_{cut}`).

**Menguji ide baru terhadap FINAL8** (keluar delta + CI90 per cut):
```bash
BASE="-w1;v8p_wbens@16;v8p_x_ranklw@8;v8p_scens@40" CUTS=71,78 .venv/bin/python v9_blend.py "nama:-v8p_scens;v8p_BARU@40"
```
Spec setelah `nama:` diterapkan **di atas BASE**, jadi jangan menulis ulang `-w1` (error KeyError).

## 8. Semua eksperimen

Angka = cut 71 / cut 78. ✅ dipakai, ❌ dibuang.

### 8.1 Laptop, 9–10 Des (v2–v5)
| Uji | Hasil | |
|---|---|---|
| Kandidat v3: 287 → 615/user | cakupan 0,563 → 0,630, skor tetap 0,4108 | pelajaran: **bottleneck di ranking** |
| Blend RRF v1 + v3 | 0,4190 / 0,4093 | ✅ |
| SASRec sebagai fitur | +0,005 tanpa kNN | ✅ |
| User-kNN | dibuang = +0,003 untuk GBDT | ❌ |
| Objektif biner / `lambdarank_norm=False` | 0,4151 / 0,4164 vs 0,4129 | ✅ |
| Paksa slot populer | −0,003 / +0,002 | ❌ |
| **DCN-V2** (fitur v3k, quantile→normal, BCE, **3 epoch**, tanpa embedding ID, 3 seed) | **0,4313 / 0,4193** | ✅ di laptop, **belum pernah di-blend dengan v8/v9** |
| DCN 4–5 cut latih | +0,0005 | ❌ noise |
| ID kategori stabil di lgbnn | 0,4169 vs 0,4164 | ❌ noise |
| Fitur konteks per user (`cx_*`) | DCN −0,0007, lgbnn −0,0013 | ❌ |
| Bagging sampel negatif | −0,0001 s/d −0,0004 | ❌ |

### 8.2 Linux v4–v6, 10–11 Des
| Uji | Hasil | |
|---|---|---|
| E1 v3b + SAS tanpa kNN | 0,4163 / 0,4066 | ✅ |
| E2 transisi kategori, momentum, profil user | 0,4143 / 0,4074 | ❌ arah berlawanan |
| **E3 + fitur EASE** | 0,4158 / 0,4117 | ✅ |
| E4 model khusus explore | 0,4144 / 0,4083 | ❌ |
| NWB-2 sendirian (h11) | 0,3888 / 0,3832; ensemble 4 ±0,394 | ✅ sebagai fitur & anggota blend |
| Hybrid h1 = E3 + skor NWB | blend 0,4174 vs 0,4141 | ✅ |

Kunci NWB-2: loss bantu next-event (`aux_next`) menghentikan kolaps setelah epoch 1. Head target-attention (`xhead`) menambah ±0,005.

### 8.3 v7–v8, 11 Des
| Uji | Hasil | |
|---|---|---|
| Kurva belajar GBDT 1/2/3/5 minggu (cut 78) | 0,4061 / 0,4101 / 0,4099 / 0,4097 | datar setelah 2 minggu |
| Popularitas per segmen | +0,0006 | ❌ noise |
| Bagging 5 seed GBDT | model tunggal +0,002, blend ≤0 | ❌ |
| Linear 2 kepala / + CMA-ES | 0,4028 / 0,4039 rata-rata | ❌ |
| **MLP kecil 2×64 listwise** | 0,4218 / 0,4112 | ✅ setara GBDT 110 fitur |
| **Bobot cut + bobot hari beli (f2c)** untuk GBDT | 0,4203 / 0,4140 | ✅ |
| Bobot yang sama untuk MLP | 0,4190 / 0,4104 | ❌ |
| Cut latih harian untuk MLP (tanpa fitur EASE/SAS/NWB) | 0,4208 / 0,4127 (+0,0015) | lolos kecil, tidak dilanjutkan |
| MLP + attention ke riwayat | 0,4007–0,4149 / 0,4023–0,4056 | ❌ overfit |
| **MLP + skor EASE/SAS/NWB (c1)** | **0,4273 / 0,4201** | ✅ lompatan terbesar |
| Kandidat lebar v8w | cakupan +3,5 poin, skor +0,0005 | ✅ sebagai keragaman |

### 8.4 v9, 11–12 Des (ganti komponen satu per satu)
| Uji | Hasil | |
|---|---|---|
| Loss BCE | 0,4290 / 0,4209 | ✅ dicampur dengan listwise |
| Ganti **semua** MLP ke BCE | blend −0,0022 di 78 | ❌ keragaman loss penting |
| BPR / listwise suhu 0,5 | 0,4253/0,4202 · 0,4265/0,4210 | ❌ |
| Residual MLP / DCN-v2 / Set-MLP di fitur v8 | 0,4189/OOM · 0,3823/0,3244 · 0,4277/0,4198 | ❌ |
| Rank-gauss | 0,4284 / 0,4192 | ✅ di blend |
| Tanpa NWB / SAS / EASE | −0,0011 / −0,0024 / −0,0013 rata-rata | semua berguna |
| XGB binary g1, rank g2 (tanpa r,te) | 0,4194/0,4164 · 0,4200/0,4164 | ✅ di FINAL7, diganti di FINAL8 |
| Optimasi bobot TPE, bobot per segmen, bobot repeat/explore, k per sumber | tidak transfer antar cut | ❌ |
| Stacker LightGBM (2 versi) | −0,0003/−0,0032 · 0,4231/0,4205 | ❌ RRF lebih baik |
| Blend z-score | −0,0009 / −0,0010 | ❌ |
| k global RRF 10/40/80 | 0,4282/0,4283/0,4279 (k20 0,4285) | k = 20 |
| NWB & SAS seed kedua, SAS besar d256 | ≤ +0,0002 | ❌ |
| TLIN (regresi linear temporal) | −0,0002 | ❌ |
| LightGCN sebagai sumber / fitur | −0,0006..−0,0018 · 0 | ❌ |
| Target encoding di MLP | −0,0003 / −0,0004 | ❌ di MLP, dipakai di XGB |
| RP3β di MLP | tunggal 0,4296 / 0,4222, blend ±0; FINAL7A LB turun | ❌ di MLP, dipakai di XGB |
| Target bantu cart, loss campuran, label horizon, label parsial | ≤ +0,0001 | ❌ |
| Sumber tren per kategori / brand / kembaran | presisi ±0,0001 | ❌ |
| Peramal permintaan item | 0,4298 / 0,4213 | ❌ |

### 8.5 DOE besar, 12–14 Des
- **MLP, 32 konfigurasi.** Terbaik 0,4302 / 0,4220 (hid 256, BCE, lr 0,0015, fitur r). Semuanya mengumpul di ±0,422 cut 78 dan tidak menambah di blend. **Konvergen.**
- **XGB tahap 1, 20 konfigurasi** (cut 78). Rank > binary. **Depth 6 > 8 > 10** (0,404). 1.000 pohon > 2.500. Terbaik 0,4230.
- **CatBoost.** Binary terbaik 0,4301 / 0,4230, di blend FINAL8 −0,0001..−0,0007 ❌. Loss ranking (yeti, qsm) sempat error pada feature importance; sudah diperbaiki, **tapi belum ada hasil**.
- **LightGBM "semua fitur"** di CPU: dihentikan setelah ±4 jam tanpa hasil.
- **sc = XGB rank + r,te**, seed 0–3: 0,4308/0,4234 · 0,4315/0,4239 · 0,4308/0,4254 · 0,4313/0,4243. ✅ Masuk FINAL8.
- **XGB tahap 2** (cut 67 / 71 / 78, 1 seed, lihat `output/logs/rdoe_results.tsv`):

| Tag | Depth | Pohon | lr | mcw | pairs | col | Cut latih maks | Neg | Fitur | 67 | 71 | 78 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r00 (= sc) | 6 | 1000 | 0,05 | 20 | 30 | 0,7 | 5 | 0,2 | r,te | 0,4480 | 0,4308 | 0,4234 |
| r01 | 4 | 500 | 0,05 | 20 | 30 | 0,3 | 3 | 0,5 | +fc,g | 0,4462 | 0,4295 | 0,4197 |
| r02 | 5 | 1800 | 0,05 | 100 | 60 | 0,3 | 8 | 0,2 | r,te | 0,4491 | 0,4322 | 0,4249 |
| r03 | 5 | 500 | 0,03 | 20 | 30 | 0,3 | 3 | 0,2 | r,te | 0,4457 | 0,4289 | 0,4192 |
| r04 | 6 | 1000 | 0,03 | 20 | 60 | 0,7 | 5 | 0,5 | r,te | 0,4482 | 0,4301 | 0,4240 |
| r05 | 4 | 1000 | 0,05 | 20 | 30 | 0,7 | 8 | 0,2 | r,te | 0,4490 | 0,4317 | 0,4229 |
| r06 | 6 | 1000 | 0,03 | 20 | 60 | 0,3 | 3 | 0,2 | r,te | 0,4463 | 0,4315 | 0,4220 |
| r07 | 6 | 1000 | 0,05 | 100 | 60 | 0,3 | 8 | 0,5 | +fc,g | 0,4449 | 0,4319 | 0,4251 |
| **r09** | 6 | 1000 | 0,05 | 100 | 30 | 0,3 | 5 | 0,2 | r,te | 0,4488 | 0,4325 | 0,4249 |
| r10 | 6 | 1800 | 0,03 | 100 | 30 | 0,3 | 3 | 0,2 | r,te | 0,4463 | 0,4318 | 0,4228 |
| r11 | 4 | 1800 | 0,03 | 20 | 30 | 0,3 | 5 | 0,5 | r,te | 0,4497 | 0,4307 | terpotong |

  r08 dan r12–r20 sengaja dilewati. Bacaan: 3 cut latih kalah dari 5; regularisasi kuat (mcw 100, col 0,3) terlihat membantu di 1 seed.
- **Blend r02/r09 (1 seed) menggantikan sc (4 seed):** 0,4340/0,4249 dan 0,4337/0,4251, kalah dari FINAL8 di cut 78. Menambah keduanya di atas sc: 0,4342/0,4261, cut 78 tidak bergerak ❌. Perbandingannya belum adil, makanya uji 8 lawan 8 dibuat.
- **Seed yang sudah ada** (cut 78):
  - r09: 0,4249 (s0), 0,4240 (s1), 0,4243 (s2), 0,4249 (s4), 0,4249 (s5) → rata-rata 0,4246
  - sc: 0,4234, 0,4239, 0,4254, 0,4243, 0,4248 (s4), 0,4256 (s5) → rata-rata 0,4246
  - **Sementara setara.** Keunggulan r09 di 1 seed tampaknya cuma keberuntungan.

### 8.6 Pelajaran utama
1. **Blend sudah jenuh.** Model tunggal naik hampir tidak pernah menaikkan blend. Yang membantu adalah model yang **berbeda cara kerjanya**.
2. Lompatan nyata datang dari **sinyal baru** (EASE, SASRec, NWB masuk sebagai fitur), bukan tuning.
3. Menambah kandidat tidak otomatis menaikkan skor.
4. Setelan blend yang dioptimasi di satu cut tidak transfer ke cut lain.
5. Selisih < 0,001 dari 1 seed adalah noise.

## 9. Yang sedang berjalan

Service systemd **`irkaggle`**, skrip `output/logs/resume.sh`, daftar run `output/logs/run_cfg.tsv`. Urutannya:
1. **8 seed r09 vs 8 seed sc** (tag `r09`, `r09s1–s7`, `sc`, `scs1–s7`), cut 78 & 71.
2. **Skala besar** (setelan r09): `m_s1/m_s2/m_s3` = cut latih tiap 1/2/3 hari (sampai 24 cut), `m_s1t3k/m_s2t3k/m_t3k` = 3.000 pohon.
3. `r02s1–s7`.

Setelah itu:
- Gabungkan seed dengan RRF (`L.rrf([...], k=20)` di `v4_lib.py`), simpan sebagai `v8p_{nama}ens_{cut}.parquet`, lalu uji di blend FINAL8 (§7).
- Kalau lolos aturan §2: latih cut 85 untuk semua seed, buat **FINAL9** dengan `v9_final.py`, cek user cocok, 30 ID unik, ID valid.
- CatBoost yeti/qsm belum diantrekan lagi (perintah di `output/logs/cat2_queue.sh`).

**Cut harian tambahan.** `v9_xstale.py` membuat fitur `x` untuk 20 cut baru (51–77) memakai model SAS/NWB/EASE dari cut terdekat sebelumnya (basi ≤3 hari). Bebas bocor. Cek basi 4 hari di cut 71 (recall@30 tiap skor, basi vs segar): EASE 0,2526 vs 0,2627, SAS 0,3358 vs 0,3470, NWB 0,3825 vs 0,3930. Sudah lengkap.

## 10. Ide berikutnya (urut prioritas)

1. **Masukkan DCN-V2 laptop ke blend.** Kode di branch `main` GitHub (`v4_dcn.py`, `v4_ids.py`). Model tunggal 0,4313 / 0,4193 dari fitur v3k yang berbeda, jadi peluang keragamannya besar. Perlu membangun cache v3k di sini (`v3_build.py` + kNN), atau salin `cache/v3k_*` dari laptop.
2. **Ulang DCN di fitur v8 dengan 3 epoch.** Uji lama di sini memakai 30 epoch dan jeblok, sedangkan laptop menemukan DCN overfit setelah epoch 2–3. Dugaan, belum diuji. `v5_nn.py` (DCN + MLP) sudah ditulis, tapi tidak ada catatan pernah dijalankan.
3. Kalau cut harian menaikkan XGB, uji juga untuk MLP c1/wb (dulu +0,0015 tanpa fitur `x`).
4. CatBoost loss ranking.
5. gSASRec (loss gBCE), DOI 10.1145/3604915.3608783. Sisa ide literatur: [IDE_METODE.md](IDE_METODE.md).
6. NWB untuk user berat (riwayat 200, sekarang dipotong 100).
7. Pilih 2 submission akhir: calon sekarang FINAL8 dan FINAL7.

## 11. Operasional dan jebakan

**Mesin:** Linux, RTX A4000 16 GB, RAM 64 GB, 16 core. Python `.venv/bin/python` (3.12). Disk sisa ±286 GB, cache 107 GB.

```bash
systemctl status irkaggle                                   # cek antrean
grep -H "val 0\|exit" output/logs/scale_*.log                # hasil
systemctl stop irkaggle                                     # hentikan semua
systemctl reset-failed irkaggle; systemd-run --unit=irkaggle --working-directory=/root/IR_KaggleComp bash output/logs/resume.sh   # mulai lagi
touch output/logs/throttle.off                              # lepas batas 50% (HANYA kalau Tio bilang temannya selesai)
```
- `resume.sh` melewati run yang lognya sudah `exit 0`. Run yang terpotong diulang dari awal.
- **Proses latar biasa ikut mati saat sesi putus** (13 Des 09:04 UTC). Selalu jalankan job panjang lewat `systemd-run`.
- Service `systemd-run` **tidak** hidup lagi sendiri kalau VPS reboot. Jalankan ulang perintah di atas.
- GPU juga dipakai proses di luar VPS ini yang tidak muncul di daftar proses. Kalau OOM, penyebabnya sering itu.
- Batas waktu satu run ±35–60 menit (dua cut) dengan throttle.

**Jebakan yang pernah terjadi:**
- `cat_id`/`cat1_id`/`brand_id` dari `P.load` (polars Categorical) **berbeda antar proses**. Pakai dense rank teks.
- `pkill -f`/`pgrep -f` bisa mengenai shell sendiri. Pakai PID.
- DCN, attention, dan MLP besar cepat overfit di sini.
- File TSV dengan kolom kosong rusak saat dibaca `read` bash. Isi dengan `-`.
- `te`, `r`, `fc`, dan `g` punya rentang cut berbeda. `v9_gbdt.py` diam-diam membuang cut latih yang file fiturnya tidak lengkap. **Selalu cek daftar `latih [...]` di log.** `fc` dan `g` tidak ada untuk cut 50/53.
- `--ncut N` mengambil N cut terakhir yang tersedia. `--cuts stepK` memakai cut tiap K hari mundur dari v−7.
- MLP kandidat lebar di cut 85 OOM kalau semua data di GPU. Pakai `V8CPU=1`.
- Jangan jalankan dua LightGBM CPU bersamaan.
- Ollama sengaja dimatikan (`systemctl start ollama` untuk menyalakan).

**GitHub:** https://github.com/FarhanWegigP/IR_KaggleComp. Branch VPS = `v4-v9-linux`. Branch `main` = versi laptop (v4 DCN, v5). **Keduanya belum digabung**, dan nama seperti "v4" berarti hal berbeda di tiap branch. `cache/` (107 GB) dan `.venv/` tidak ikut. Repo masih publik per 14 Des; Tio berencana menjadikannya privat.

## 12. Peta file

| File | Isi |
|---|---|
| `v2_pipeline.py` | loader data, target mingguan, pipeline v1 |
| `v3_build.py`, `v3_sasrec.py`, `v3_knn.py`, `v3_exp.py` | kandidat/fitur v3, SASRec, kNN, ablation |
| `v4_lib.py`, `v4_exp.py`, `v4_blocks.py`, `v4_ease.py` | harness GBDT, RRF, EASE |
| `v6_nwb2.py`, `v6_feat.py`, `v6_ens.py` | model NWB-2, skornya sebagai fitur, ensemble |
| `v7_eval.py`, `v7_cmp.py`, `v9_analysis.py` | analisis error |
| `v8_simple.py`, `v8b.py`, `v8_extra.py` | kandidat v8/v8w, MLP, fitur `x` |
| `v9_gbdt.py` | XGB / LightGBM / CatBoost di fitur v8 |
| `v9_te.py`, `v9_rp3.py`, `v9_fc.py`, `v9_xstale.py` | fitur te, r, fc, dan x untuk cut harian |
| `v9_blend.py`, `v9_final.py` | uji blend + CI90, pembuat submission |
| `v9_lgcn.py`, `v9_tlin.py`, `v9_stack*.py`, `v9_segblend.py`, `v9_repblend.py`, `v9_blendopt.py` | ide yang ditolak |
| `bb_*.py` | analisis sesi 9 Des |
| `output/subs/`, `output/logs/` | submission, log dan skrip antrean |
| `PLAN_NWB2.md`, `PLAN_V8.md`, `PLAN_V9.md` | rencana tiap fase |

## 13. Referensi metode yang dipakai

EASE 10.1145/3308558.3313710 · RP3β 10.1145/2955101 dan 10.1145/3298689.3347058 · HSTU 10.48550/arXiv.2402.17152 · TIDE 10.48550/arXiv.2605.00499 · DCN V2 10.1145/3442381.3450078 · TIFU-KNN 10.1145/3397271.3401066 · TREx 10.1145/3626772.3657835 · Next-basket reality check 10.1145/3587153
