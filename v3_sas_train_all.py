"""Latih SASRec untuk semua cut (urut prioritas), tiap cut di subprocess terpisah (RAM kembali bersih).
python v3_sas_train_all.py [cut ...]"""
import subprocess, sys, time
cuts = [int(c) for c in sys.argv[1:]] or [78, 71, 64, 67, 57, 60, 74, 85]
for cut in cuts:
    t = time.time()
    r = subprocess.run([sys.executable, "-c", f"import v3_sasrec as S; S.train({cut})"])
    print(f"SAS cut {cut} selesai rc={r.returncode} {time.time()-t:.0f}s", flush=True)
