#!/usr/bin/env python3
"""Sanity checks on validation/data, cheap enough for CI (no physics is run).

    python3 validation/scripts/check_data.py

Checks that every imported file in manifest.csv exists, that each titration
curve has increasing pH and alpha within [0, 1] (GRxMC within its noise), and
that each density profile integrates to the grafted amount N * rho_graft.
"""
import csv
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
N, L_SC_NM, AVOGADRO_PER_NM3_M = 25, 0.5, 0.6022  # 1 M = 0.6022 per nm^3
fail = []

with open(DATA / "manifest.csv", newline="") as f:
    manifest = [r for r in csv.DictReader(f) if r["status"] == "imported"]
for r in manifest:
    p = DATA / r["imported_as"]
    if not p.exists():
        fail.append(f"missing {p}")
        continue
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    if p.parent.name == "titration":
        ph = [float(x["pH"]) for x in rows]
        a = [float(x["alpha"]) for x in rows]
        if any(b <= c for c, b in zip(ph, ph[1:])):
            fail.append(f"{p.name}: pH not increasing")
        if min(a) < -0.01 or max(a) > 1.02:
            fail.append(f"{p.name}: alpha outside [0, 1]")
    else:
        graft_lsc = float(p.name.split("graft")[1].split("_")[0])
        expected = N * graft_lsc / L_SC_NM**2 / AVOGADRO_PER_NM3_M   # M * nm
        z = [float(x["z_nm"]) for x in rows]
        for col in [c for c in rows[0] if c.startswith("c_seg")]:
            c = [float(x[col]) for x in rows]
            got = sum((z[i + 1] - z[i]) * (c[i] + c[i + 1]) / 2 for i in range(len(z) - 1))
            if abs(got / expected - 1) > 0.06:
                fail.append(f"{p.name} {col}: integral {got:.3f} M nm, expected {expected:.3f}")

print(f"checked {len(manifest)} files")
for msg in fail:
    print("FAIL", msg)
sys.exit(1 if fail else 0)
