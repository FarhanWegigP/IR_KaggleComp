# PLAN v9 — loop eksperimen otomatis (mulai 11 Des 2026)

Aturan: validasi cut 71 + 78, keputusan = naik di kedua cut terhadap FINAL terbaru (CI90 bootstrap per user, `v9_blend.py`).
Tidak submit ke Kaggle, tidak upload tanpa tanya. Satu job GPU sekaligus.

## Temuan v9 (matriks penggantian, patokan c1 = 0,4237)
- Loss BCE 0,4250 (menang); BPR 0,4228; suhu 0,5 0,4238; Set-MLP 0,4238; rank-gauss 0,4238; deep overfit; DCN gagal.
- GBDT di fitur v8 sama: 0,418 sendirian, tapi menambah keragaman di blend.
- Mengganti c1 DAN w1 ke BCE merugikan blend (0,4256): keragaman loss penting.
- Kandidat FINAL7: FINAL6 − w1 + wbens@16 + g1@6 + g2@6 + x_rank@8 = 0,4327 / 0,4243 (0,4285).

## Backlog (urut prioritas)
1. Buat file FINAL7 (tunggu x_rank_85).
2. BCE+rank (rb), GBDT kandidat lebar (gw1/gw2): cek di blend.
3. Keragaman GBDT: LightGBM lambdarank / variasi kedalaman / neg frac / subset fitur di data v8.
4. MLP listwise kandidat lebar + rank-gauss; seed ensemble x_rank.
5. Sumber kandidat baru untuk explore yang tidak masuk kandidat (34% pembelian): item populer baru-naik (trend), co-buy 2-hop.
6. Fitur baru untuk MLP: interaksi waktu (hari sejak interaksi × popularitas terkini), harga relatif ke kategori.

## Log loop (11 Des 2026, setelah FINAL7)
- Ditolak vs FINAL7: GBDT kandidat lebar gw1/gw2, LightGBM lambdarank l1, ensemble seed rank-gauss (noise), loss campuran mx0,
  rank-gauss kandidat lebar wr0, variasi bobot sekitar FINAL7, blend per segmen user (`v9_segblend.py`, tidak transfer antar cut).
- Kesimpulan: variasi model di atas fitur yang sama sudah jenuh. Arah baru = perkuat fitur C terkuat (NWB & SAS) dengan model seed kedua.
- Antrean: NWB h12 (`v9_nwb2_queue.sh`, `--nwb2`), lalu SAS seed b (`v9_sas2_queue.sh`, `SAS_TAG=b`, `--sas2`).
