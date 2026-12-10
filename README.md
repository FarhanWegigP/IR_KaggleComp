# IR_KaggleComp — e-Commerce Recommendation

## Isi folder
- `ecommerce_recsys_twostage.ipynb`: notebook utama. Buka, lalu **Run All**.
- `data/event_part0..7.parquet`: event.csv (15,4 juta baris) yang sudah dikonversi ke Parquet dan dipecah jadi 8 bagian. Notebook otomatis membaca semuanya.
- `data/item.csv`, `data/sample_submission.csv`: data asli dari kompetisi.
- Zip asli tidak disalin ke sini karena terlalu besar. Notebook tidak membutuhkannya. Kalau butuh `event.csv` mentah, ekstrak zip dari Kaggle ke `data/`.

## Cara menjalankan
1. Install library (sekali saja):
   `pip install -U polars pyarrow pandas numpy lightgbm scikit-learn xgboost matplotlib ipykernel jupyter`
2. Buka notebook dari folder ini (working directory harus folder ini, karena notebook membaca `data/`).
3. Klik Run All. XGBoost otomatis memakai GPU (RTX) kalau terdeteksi; kalau tidak, pakai CPU.
4. Hasil akhir tersimpan di `output/submission.csv`. Upload file itu ke Kaggle.

## Yang perlu dikirim balik ke Claude
Tabel "Recall@30 validasi" di bagian 5, model yang dipilih, dan skor public leaderboard.
