# Validation data and scripts

Reference results for checking SoftDFT, with the scripts that read them. Everything here is Python; nothing runs SoftDFT itself.

## What the data are

`data/` holds the curves behind Figures 6 and 7 of the iDFT topical review (Gallegos, Lunkad, Müller and Wu), supplied by the author on Dec 26, 2026 and imported with `tools/import_reference_data.py`. `data/manifest.csv` lists every original file, what it became and any note.

**System.** A weak polyacid brush on an uncharged hard wall: 25 freely jointed tangent segments, segment diameter 0.355 nm (0.71 ``l_sc``, with ``l_sc`` = 0.5 nm), pKa 4.0, in NaCl.

| Folder | Content | Columns |
|---|---|---|
| `data/titration/idft_with_Fch_*` | iDFT with the intrachain term ``F^{ch}`` (TPT1 bond terms) | pH, brush_height_lsc, alpha |
| `data/titration/idft_without_Fch_*` | iDFT without it (MFMT + MSA only) | pH, brush_height_lsc, alpha |
| `data/titration/grxmc_*` | Grand-reaction Monte Carlo with MD (soft repulsion, FENE bonds) | pH, alpha |
| `data/profiles/*_salt5mM.csv` | Total segment concentration at 5.0 mM | z_nm, c_seg_M at pH 2.0, 6.5, 11.0 |

File names carry the grafting density in chains per ``l_sc^2`` (0.01975 and 0.1975, which are 0.079 and 0.79 chains/nm²) and the salt in mM (0.001 to 500; the figures use 0.05, 5.0 and 500).

- `brush_height_lsc` is SoftDFT's `brush_height.txt` value, twice the mean distance of the segments from the wall, in ``l_sc``.
- GRxMC distances were converted to nm as z × 0.355 − 0.1775, as in the plotting notebook.
- The profile columns are pH 2.0, 6.5 and 11.0 according to the review's Fig. 7 caption and text; the notebook's "Monomer 1–3" labels are placeholders. Brush heights from the profiles agree with the titration files at those pH values within about 4%.

**Not reproducible from these files.** Three `_scdft` files are byte copies of the iDFT-with-``F^{ch}`` series and were skipped. One file lost its first row in transfer (noted in the manifest). Points where the solver did not converge were marked NA and dropped. The nested archive `data_files.zip` could not be opened.

## Scripts

| Script | Use |
|---|---|
| `scripts/check_data.py` | Integrity checks (pH increasing, alpha in range, profiles integrate to 25 × grafting density). Runs in CI. |
| `scripts/compare_titration.py --reference` | pH at half ionization of every series, and RMS alpha difference from GRxMC. |
| `scripts/compare_titration.py --run RUN.csv --against REF.csv --tol 0.02` | Compare a SoftDFT titration (`summary_brush_alpha.csv`) with a reference curve; exit 1 above the tolerance. |
| `scripts/make_review_inputs.py validation/inputs` | Regenerate the 12 inputs in `inputs/` (2 grafting densities × 3 salts × with/without ``F^{ch}``). |
| `scripts/plot_reference.py docs/src/assets` | Redraw the two documentation figures. |

The inputs state the review's parameters. Two settings are assumptions and are flagged in each file: small-ion diameters equal to the segment diameter, and a 30 ``l_sc`` box.

## Running one comparison

```julia
include("src/edit_SoftDFT.jl")
pac_continuation("validation/inputs/review_brush_graft0.1975_salt5mM_with_Fch.yaml")
```

```bash
python3 validation/scripts/compare_titration.py \
    --run <output folder>/summary_brush_alpha.csv \
    --against validation/data/titration/idft_with_Fch_graft0.1975_salt5mM.csv
```
