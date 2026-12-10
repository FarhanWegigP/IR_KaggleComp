"""Apakah skala skor SASRec bergeser antar model cut? Sesi bb, 9 Des 2026 (dasar review P3).

Estimasi skala dot product user x item = mean|ln.w| x mean|item| x sqrt(d), dari state dict cache/sas_{cut}.pt (CPU).
Hasil 9 Des: 57 17.87 | 64 18.39 | 67 18.42 | 71 18.67 | 78 19.09 (naik monoton +7%)
-> sas_pair mentah tidak sebanding antar cut; diganti sas_logp (log-softmax) di v3k.
python bb_sas_scale.py
"""
import glob
import re
import torch

for f in sorted(glob.glob("cache/sas_*.pt"), key=lambda s: int(re.findall(r"\d+", s)[0])):
    sd = torch.load(f, map_location="cpu")
    E = sd["item.weight"][1:].float()
    n = E.norm(dim=1)
    lnw = sd["ln.weight"].float(); lnb = sd["ln.bias"].float()
    print(f"{f:20s} items {E.shape[0]:6d} | |item| mean {n.mean():.3f} p50 {n.median():.3f} p99 {n.quantile(.99):.3f} | "
          f"|ln.w| {lnw.norm():.2f} mean|ln.w| {lnw.abs().mean():.3f} |ln.b| {lnb.norm():.2f} | "
          f"est dot scale {(lnw.abs().mean()*n.mean()*E.shape[1]**0.5):.2f}")
