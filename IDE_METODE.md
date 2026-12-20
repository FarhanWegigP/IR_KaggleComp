# Ide Metode Lain

Hasil riset literatur 10 Des 2026. **Belum ada yang diuji.** Estimasi usaha dan peluang naik di bawah ini hanya perkiraan.

## Titik awal
- Pipeline sekarang: kandidat (co-visitation, popularitas, SASRec, dll.) lalu ranker GBDT (LightGBM/XGBoost). Validasi terbaik 0,4198 (rata-rata cut 71 dan 78).
- **Bottleneck-nya ranking.** Recall kandidat naik 0,562 → 0,630, tapi recall@30 nyaris tidak naik (lihat [EXPERIMENTS.md](EXPERIMENTS.md) §1).
- Repeat sudah kena ±97% dari yang ada di kandidat, jadi ruang naik hampir semuanya di barang baru (explore).

## Ringkasan

| # | Metode | Usaha | Peluang naik |
|---|---|---|---|
| 1 | Neural re-ranker (DCN-V2) | ±3–5 jam | Paling besar |
| 2 | Model khusus explore (ide TREx) | ±2–3 jam | Sedang |
| 3 | gSASRec | ±1 jam + training | Kecil–sedang |
| 4 | Model urutan multi-perilaku (MBHT) | >1 hari | Belum jelas |
| 5 | Graph (Turbo-CF, LightGCL) | Beberapa jam atau lebih | Kecil |

## 1. Neural re-ranker (DCN-V2)
Neural net yang meranking kandidat yang sama dengan fitur yang sama, lalu di-blend (RRF) dengan LightGBM.
- **Alasan:** model dengan cara kerja berbeda cenderung kena di pembelian berbeda. Di data kita, blend v1+v3 konsisten menambah +0,004. Tim-tim atas RecSys Challenge 2024 (rekomendasi berita, jadi belum tentu berlaku di sini) menggabungkan GBDT dengan neural net.
- **Cara uji:** train pada cut yang sama dengan ranker GBDT, bandingkan blend GBDT+NN vs GBDT saja di cut 71 dan 78.
- **Paper:** Wang dkk., *DCN V2*, WWW 2021. DOI: 10.1145/3442381.3450078 (dari ingatan, cek ulang sebelum dikutip).

## 2. Model khusus explore (ide TREx)
Pisahkan model repeat dan model explore, lalu gabungkan hasilnya dengan alokasi slot.
- **Alasan:** satu ranker sekarang mengurus dua masalah yang sinyalnya berbeda.
- **Cara uji:** latih ranker hanya pada kandidat explore, cari jumlah slot repeat vs explore terbaik di validasi.
- **Paper:** Li dkk., SIGIR 2024. DOI: 10.1145/3626772.3657835.

## 3. gSASRec
SASRec dengan loss gBCE untuk mengoreksi *overconfidence* akibat negative sampling.
- **Cara uji:** ganti loss di `v3_sasrec.py`, bandingkan recall explore SASRec sendiri dan skor akhir.
- **Paper:** Petrov & Macdonald, RecSys 2023. DOI: 10.1145/3604915.3608783.

## 4. Model urutan multi-perilaku (MBHT)
Klik, keranjang, dan beli dimodelkan sebagai perilaku yang saling memengaruhi. SASRec kita hanya memakai embedding tipe event.
- **Catatan:** implementasinya paling berat, dan sebagian tujuannya mungkin sudah tercakup `v4_nwb.py`.
- **Paper:** Yang dkk., KDD 2022. DOI: 10.1145/3534678.3539342.

## 5. Graph
Sumber kandidat baru dari graf user–produk.
- **Turbo-CF** (tanpa training): SIGIR 2024. DOI: 10.1145/3626772.3657916.
- **LightGCL:** ICLR 2023. DOI: 10.48550/arXiv.2302.08191.
- **Risiko:** kemungkinan tumpang tindih dengan co-visitation dan EASE.

## Tidak disarankan
LLM berbasis teks: produk tidak punya nama atau deskripsi, hanya kategori, brand, dan harga.

## Urutan yang disarankan
1 → 2 → 3. Nomor 4 dan 5 hanya kalau masih ada waktu.
