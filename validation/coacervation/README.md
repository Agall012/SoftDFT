# Weak polyelectrolyte complex coacervation

Recomputes the results of the earlier Fortran coacervation code with SoftDFT
(bulk iLST with the `LRmsa` long-range intrachain model). See
`docs/src/guide/coacervation.md` for what is computed.

```bash
julia --project=<env> validation/coacervation/run_coacervation.jl validation/coacervation/data
python validation/coacervation/plot_coacervation.py validation/coacervation/data
```

- `run_coacervation.jl [out_dir] [parts...]`: parts are `strong`, `twobody`,
  `titration`, `weak` (pH 4.75, 5.2, 5.75, 8.0) or `weak=<pH>`.
- `plot_coacervation.py [data_dir] [--reference points.csv] [--out file.png]`:
  `--reference` overlays points from a CSV with columns `panel,series,x,y`.
- `data/`: the output of the script (CSV) and the figure.
