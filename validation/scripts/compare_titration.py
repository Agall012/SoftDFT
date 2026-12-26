#!/usr/bin/env python3
"""Compare titration curves with the topical-review reference data.

Reference summary (no SoftDFT run needed):

    python3 validation/scripts/compare_titration.py --reference

prints, for each grafting density and salt, the pH at half ionization of each
series and the RMS difference in alpha between each iDFT series and GRxMC.

Check a SoftDFT run against a reference curve:

    python3 validation/scripts/compare_titration.py \
        --run pH_sweep/summary_brush_alpha.csv \
        --against validation/data/titration/idft_with_Fch_graft0.1975_salt5mM.csv \
        [--tol 0.02]

The run file is the `summary_brush_alpha.csv` that `pac_continuation` writes
(columns step, pH, brush_height, alpha) or any CSV with pH and alpha columns.
Exits with status 1 when the RMS difference exceeds --tol.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "titration"


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    key_ph = next(k for k in rows[0] if k.strip().lower() == "ph")
    pts = []
    for r in rows:
        try:
            pts.append((float(r[key_ph]), float(r["alpha"])))
        except (ValueError, KeyError):
            continue
    pts = [p for p in pts if math.isfinite(p[0]) and math.isfinite(p[1])]
    return sorted(pts)


def interp(pts, x):
    if x < pts[0][0] or x > pts[-1][0]:
        return None
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


def ph_half(pts):
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if (y0 - 0.5) * (y1 - 0.5) <= 0 and y1 != y0:
            return x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0)
    return None


def rms(test, ref):
    d = [interp(test, x) - y for x, y in ref if interp(test, x) is not None]
    return (math.sqrt(sum(v * v for v in d) / len(d)), len(d)) if d else (None, 0)


def fmt(v, spec=".2f"):
    return "-" if v is None else format(v, spec)


def reference_summary():
    print("graft/nm^2  salt/mM  pH_half: with F^ch  w/o F^ch  GRxMC   RMS vs GRxMC: with  w/o")
    for g in ("0.01975", "0.1975"):
        for s in ("0.01", "0.05", "1", "5", "100", "500"):
            f = {k: DATA / f"{k}_graft{g}_salt{s}mM.csv" for k in ("idft_with_Fch", "idft_without_Fch", "grxmc")}
            c = {k: load(p) for k, p in f.items() if p.exists()}
            if "grxmc" not in c:
                continue
            h = {k: ph_half(v) for k, v in c.items()}
            r_with = rms(c["idft_with_Fch"], c["grxmc"])[0] if "idft_with_Fch" in c else None
            r_wo = rms(c["idft_without_Fch"], c["grxmc"])[0] if "idft_without_Fch" in c else None
            print(f"{float(g) / 0.25:<11.3g} {s:<8} {fmt(h.get('idft_with_Fch')):>17} {fmt(h.get('idft_without_Fch')):>9} "
                  f"{fmt(h.get('grxmc')):>6} {fmt(r_with, '.3f'):>20} {fmt(r_wo, '.3f'):>5}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--run")
    ap.add_argument("--against")
    ap.add_argument("--tol", type=float, default=0.02)
    a = ap.parse_args()
    if a.reference or not a.run:
        reference_summary()
        return 0
    run, ref = load(a.run), load(a.against)
    err, n = rms(run, ref)
    if err is None:
        print("no overlapping pH range")
        return 1
    print(f"pH_half run {fmt(ph_half(run))}, reference {fmt(ph_half(ref))}; RMS alpha {err:.4f} over {n} points (tol {a.tol})")
    return 0 if err <= a.tol else 1


if __name__ == "__main__":
    sys.exit(main())
