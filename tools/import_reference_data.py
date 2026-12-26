#!/usr/bin/env python3
"""Import the brush figure data of the iDFT topical review into validation/data.

    python3 tools/import_reference_data.py <datasets_dir> <density_profiles_dir> <repo>/validation/data

Writes tidy CSV files and a manifest. Files that do not parse (damaged in
transfer) are skipped and listed in manifest.csv with the reason.
"""
import csv
import re
import sys
from pathlib import Path

DATASETS, PROFILES, OUT = (Path(a) for a in sys.argv[1:4])
MC_Z_SCALE, MC_Z_SHIFT = 0.355, -0.355 / 2   # GRxMC length unit (nm) and wall offset, from the plotting notebook
L_SC_NM = 0.5

manifest = []


def parse_rows(path, ncol):
    """Return (rows, bad, na). Header and comment lines are ignored, rows marked NA
    (points where the solver did not converge) are dropped and counted."""
    text = path.read_bytes().decode("latin-1").splitlines()
    rows, bad, na = [], 0, 0
    for line in text:
        line = line.strip()
        if not line or line.startswith("#") or line[0].isalpha():
            continue  # comments, the column header, the per-species height line
        parts = re.split(r"[,\t ]+", line)
        if len(parts) == ncol and any(x.upper() == "NA" for x in parts[1:]):
            na += 1
            continue
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            bad += 1
            continue
        if len(vals) != ncol:
            bad += 1
            continue
        rows.append(vals)
    return rows, bad, na


def well_formed_titration(rows):
    ph = [r[0] for r in rows]
    alpha = [r[-1] for r in rows]
    # GRxMC averages scatter slightly above 1 at high pH, so allow a small tolerance
    return len(rows) >= 5 and all(b > a for a, b in zip(ph, ph[1:])) and all(-0.01 <= x <= 1.02 for x in alpha)


def write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[f"{v:.10g}" for v in r] for r in rows])


def best_source(name):
    """Prefer a copy from the nested archives when the loose file is damaged."""
    candidates = [DATASETS / name] + sorted(DATASETS.glob(f"_*/{name}"))
    return [c for c in candidates if c.exists()]


tit = OUT / "titration"
for path in sorted(DATASETS.glob("*.txt")):
    m = re.match(r"(data_wo|data|mc)_graft_([0-9.]+)_salt_([0-9.]+)(_scdft)?\.txt$", path.name)
    if not m:
        continue
    kind, graft, salt, scdft = m.groups()
    if scdft:
        manifest.append([path.name, "", "skipped", "duplicate label of the iDFT-with-F^ch series"])
        continue
    label = {"data": "idft_with_Fch", "data_wo": "idft_without_Fch", "mc": "grxmc"}[kind]
    ncol = 2 if kind == "mc" else 3
    chosen = None
    for tolerance in (0, 1):  # a clean copy wins over one with a truncated line
        for src in best_source(path.name):
            rows, bad, na = parse_rows(src, ncol)
            if bad <= tolerance and well_formed_titration(rows):
                chosen = (src, rows, bad, na)
                break
        if chosen:
            break
    salt_mM = float(salt)
    graft_lsc = float(graft)
    out = tit / f"{label}_graft{graft}_salt{salt_mM:g}mM.csv"
    if chosen is None:
        # the iDFT-with-F^ch copy can survive under the _scdft name
        alt = DATASETS / path.name.replace(".txt", "_scdft.txt")
        if kind == "data" and alt.exists():
            rows, bad, na = parse_rows(alt, 3)
            if bad <= 1 and well_formed_titration(rows):
                chosen = (alt, rows, bad, na)
    if chosen is None:
        manifest.append([path.name, "", "skipped", "file damaged in transfer: does not parse as a titration curve"])
        continue
    src, rows, bad, na = chosen
    extra = ""
    if na:
        extra += f"; {na} non-converged (NA) points dropped"
    if bad:
        extra += f"; {bad} truncated line dropped (damaged in transfer)"
    header = ["pH", "alpha"] if kind == "mc" else ["pH", "brush_height_lsc", "alpha"]
    write(out, header, rows)
    manifest.append([path.name, out.relative_to(OUT).as_posix(), "imported",
                     f"source {src.relative_to(DATASETS).as_posix()}; graft {graft_lsc} per l_sc^2 = {graft_lsc / L_SC_NM**2:.3g} per nm^2; salt {salt_mM:g} mM{extra}"])

prof = OUT / "profiles"
for name, graft in [("dft_results.txt", "0.01975"), ("dft_results1.txt", "0.1975"),
                    ("mc_results.txt", "0.01975"), ("mc_results1.txt", "0.1975")]:
    rows, bad, _ = parse_rows(PROFILES / name, 6)
    if bad:
        manifest.append([name, "", "skipped", f"{bad} lines did not parse"])
        continue
    is_mc = name.startswith("mc")
    out_rows = []
    for r in rows:
        z = r[0] * MC_Z_SCALE + MC_Z_SHIFT if is_mc else r[0]
        out_rows.append([z, r[1], r[3], r[5]])
    label = "grxmc" if is_mc else "idft_with_Fch"
    out = prof / f"{label}_graft{graft}_salt5mM.csv"
    write(out, ["z_nm", "c_seg_M_pH2.0", "c_seg_M_pH6.5", "c_seg_M_pH11.0"], out_rows)
    manifest.append([name, out.relative_to(OUT).as_posix(), "imported",
                     "total segment concentration (M) at 5.0 mM salt; columns are pH 2.0, 6.5 and 11.0 (review Fig. 7 caption and text; the notebook's Monomer 1-3 labels are placeholders)"
                     + ("; z converted from GRxMC units (x0.355 nm, shifted by -0.1775 nm)" if is_mc else "")])

with (OUT / "manifest.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["original_file", "imported_as", "status", "note"])
    w.writerows(manifest)
print(sum(1 for m in manifest if m[2] == "imported"), "imported,", sum(1 for m in manifest if m[2] == "skipped"), "skipped")
for m in manifest:
    if m[2] == "skipped":
        print("  skipped", m[0], "-", m[3])
