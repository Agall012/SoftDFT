"""Plot the coacervation results written by run_coacervation.jl.

    python validation/coacervation/plot_coacervation.py [data_dir] [--reference points.csv] [--out file.png]

`--reference` overlays reference points from a CSV with columns
panel,series,x,y (panel = strong, twobody, titration, weak_ion, weak_lp).
"""
import argparse, csv, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("data", nargs="?", default=os.path.join(here, "data"))
ap.add_argument("--reference", default=None)
ap.add_argument("--out", default=None)
args = ap.parse_args()
D = args.data


def rows(f):
    with open(f) as fh:
        return list(csv.DictReader(fh))


def col(rs, k):
    return np.array([float(r[k]) for r in rs])


ref = {}
if args.reference:
    for r in rows(args.reference):
        ref.setdefault(r["panel"], []).append((r["series"], float(r["x"]), float(r["y"])))


def overlay(axis, panel, colors=None):
    for i, (series, x, y) in enumerate(ref.get(panel, [])):
        c = (colors or {}).get(series, "k")
        axis.plot(x, y, marker="o", mfc="none", mec=c, ls="none", ms=7)


fig, ax = plt.subplots(2, 3, figsize=(15, 9))

# strong polycation / polyanion binodals
a = ax[0, 0]
for m, c, lab in (("LR", "k", "all pairs (LRmsa)"), ("NN", "tab:red", "neighbours only")):
    f = os.path.join(D, f"strong_{m}.csv")
    if not os.path.exists(f):
        continue
    rs = rows(f)
    xa, ya = 25 * col(rs, "alpha_species_1"), col(rs, "alpha_species_3")
    xb, yb = 25 * col(rs, "beta_species_1"), col(rs, "beta_species_3")
    a.plot(np.concatenate([xb, xa[::-1]]), np.concatenate([yb, ya[::-1]]), c, label=lab)
overlay(a, "strong", {"LR": "k", "NN": "tab:red"})
a.set(xlabel=r"$\rho_{P+}$ (segments, $\sigma^{-3}$)", ylabel=r"$\rho_+$ ($\sigma^{-3}$)",
      xlim=(0, 0.12), ylim=(0.01, 0.07), title="Strong polycation/polyanion, M = 25")
a.legend(fontsize=8)

# two-body intrachain energy
a = ax[0, 1]
f = os.path.join(D, "twobody.csv")
if os.path.exists(f):
    tb = rows(f)
    I = col(tb, "ionic_strength_M")
    a.semilogx(I, col(tb, "seg1_all"), "k", label="segment 1 with 2..M")
    a.semilogx(I, col(tb, "seg1_neighbour"), "tab:red", label="only segment 2")
overlay(a, "twobody", {"LR": "k", "NN": "tab:red"})
a.set(xlabel="Ionic strength (M)", ylabel=r"Two-body contribution ($k_BT$)", title="Two-body intrachain energy, M = 25")
a.legend(fontsize=8)

# titration and segment ionization
a, b = ax[0, 2], ax[1, 0]
cols = {0.1: "0.3", 0.3: "tab:red", 0.5: "tab:blue", 0.7: "tab:green", 0.9: "tab:purple"}
for m, c, lab, ls in (("LR", "k", "all pairs", "-"), ("NN", "tab:red", "neighbours only", "--")):
    f = os.path.join(D, f"titration_{m}.csv")
    if not os.path.exists(f):
        continue
    t = rows(f)
    al = col(t, "alpha")
    a.plot(col(t, "pH"), al, c, label=lab)
    segs = np.array([[float(r[f"alpha_seg{k}"]) for k in range(1, 26)] for r in t])
    for target, cc in cols.items():
        prof = [np.interp(target, al, segs[:, k]) for k in range(25)]
        b.plot(range(1, 26), prof, cc, ls=ls, label=(f"α = {target}" if m == "LR" else None))
overlay(a, "titration", {"LR": "k", "NN": "tab:red"})
a.set(xlabel="pH", ylabel="Degree of ionization", title="Weak polyacid, M = 25, 1 mM salt")
a.legend(fontsize=8)
b.set(xlabel="Segment number", ylabel="Degree of ionization",
      title="Segment ionization (solid: all pairs, dashed: neighbours)")
b.legend(fontsize=8, ncol=2)

# weak coacervate
ae, af = ax[1, 1], ax[1, 2]
files = sorted(glob.glob(os.path.join(D, "weak_pH*.csv")), key=lambda f: float(f.split("pH")[1][:-4]))
cmap = plt.get_cmap("viridis")
for k, f in enumerate(files):
    pH = f.split("pH")[1][:-4]
    p = rows(f)
    x = col(p, "salt_dense_M")
    i = int(np.argmax(x)) + 1                 # up to the largest dense-phase salt
    c = cmap(k / max(len(files) - 1, 1))
    ae.plot(x[:i], col(p, "dense_ionization")[:i], color=c, label=f"pH {pH}")
    ae.plot(x[:i], col(p, "dilute_ionization")[:i], color=c, ls="--")
    af.plot(x[:i], col(p, "dense_lp_polyacid")[:i], color=c, label=f"pH {pH}")
    af.plot(x[:i], col(p, "dilute_lp_polyacid")[:i], color=c, ls="--")
overlay(ae, "weak_ion"); overlay(af, "weak_lp")
ae.set(xlabel="Salt in the polymer-rich phase (M)", ylabel="Degree of ionization of the polyacid",
       title="Polycation + weak polyacid (solid: dense, dashed: dilute)", xlim=(0, 1), ylim=(0.2, 1.02))
ae.legend(fontsize=8)
af.set(xlabel="Salt in the polymer-rich phase (M)", ylabel=r"Polyacid persistence length ($\sigma$)",
       title="Effective persistence length", xlim=(0, 1))
af.legend(fontsize=8)

fig.tight_layout()
out = args.out or os.path.join(D, "coacervation.png")
fig.savefig(out, dpi=130)
print("saved", out)
