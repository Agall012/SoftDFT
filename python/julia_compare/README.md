# Julia and Python side by side

Scripts that run the same input through Julia SoftDFT and the Python port and
compare the files each writes.

```bash
julia --project=SoftDFT python/julia_compare/run_julia.jl iDFT <input.yaml> out/jl
python3 python/julia_compare/run_python.py iDFT <input.yaml> out/py
python3 python/julia_compare/compare_outputs.py out/jl out/py --rtol 1e-6 --atol 1e-9
```

`procedure` is `iLST` (bulk state, written to `bulk.txt`) or `iDFT` (all analysis
files). The `julia-compare` job in `.github/workflows/Python.yml` runs the bulk state,
the 1D salt slit, a branched chain in a slit and a grafted brush on every pull request
that touches `python/` or `SoftDFT/src/`, so a change on either side that breaks
agreement shows up there. The last two use the inputs in `SoftDFT/test/review_fixes/`
and exercise the grafted-segment and branched-propagator code that the three Julia
fixes of Dec 2026 changed.

## Results (Dec 26, 2026, Julia 1.12.0)

The first rows were run on commit 3ce02ba; the bulk state, the 1D salt slit and the
two rows marked "after the Julia fixes" were rerun on 28d1afb, which has the three
Julia fixes, with the Python switches in `softdft/compat.py` at their new defaults.

| Case | Input | Largest difference | Notes |
|---|---|---|---|
| Bulk state | `SoftDFT/test_input.yaml` | 5e-12 | densities, pressure, mu_ex, lng |
| Salt, charged walls, 1D | `python/tests/data/salt_chargedwalls_1d.yaml` | 7e-11 | every output file |
| Salt, charged walls, 3D | `SoftDFT/input.yaml` ([2, 2, 10]) | 3e-9 | 178k MEP values; Julia stops before writing `restart_fields.txt` (see below) |
| Brush, 25 segments | `SoftDFT/test_input.yaml` | 1e-6 on fields, 3e-7 on grand potential | solver tolerance is 1e-6 |
| Branched chain `A(AAA)A` in a slit (after the Julia fixes) | `SoftDFT/test/review_fixes/inputs/branched_slit.yaml` | 6e-10 | every output file |
| Brush grafted by its last segment (after the Julia fixes) | `SoftDFT/test/review_fixes/inputs/brush_graft_last.yaml` | 2e-9 | every output file |
| Review brush, pH 4 | review input, graft 0.1975, 5 mM, `coul` removed | brush height 7.4e-9, grand potential 1.4e-7 | Julia 281 s, Python 251 s |

Differences in the brush cases are at the solver tolerance (`tole: 1e-6`), since the
two codes take different paths to convergence. `state_fraction_*.txt` can differ by
order one where a segment's density is below about 1e-12 (beyond the chain's reach),
because the fraction is then a ratio of rounding errors; the densities themselves
agree.

Timings on the 4-core machine used here (shared with other runs): the 1D salt slit
takes 32 s in Julia (most of it compilation) and 0.4 s in Python; the 25-segment
brush takes 397 s in Julia and 268 s in Python.

## Against the topical review's titration

`results/review_brush_graft0.1975_salt5mM_with_Fch_python.csv` is a Python
titration of `validation/inputs/review_brush_graft0.1975_salt5mM_with_Fch.yaml`
(with `coul` removed, since no `coul` model exists) from pH 2 to 6, compared with
`validation/data/titration/idft_with_Fch_graft0.1975_salt5mM.csv`:

- alpha: RMS difference 0.0017 (`compare_titration.py`, tolerance 0.02 passes).
- brush height: 2.5 to 2.7% above the reference at every pH (7.143 vs 6.954 at pH 2,
  8.458 vs 8.256 at pH 6).

Julia gives the same brush height as Python at pH 4 (7.25592435 vs 7.25592457), so
the offset comes from the input, not the port. The input file flags two settings as
assumptions (small-ion diameters equal to the segment diameter, and a 30 l_sc box);
one of those, or the code version behind the published curve, is the likely cause.
Points above pH 6 were not finished: each takes over 10 minutes with the input's
mixing settings (damping 0.01), and cold starts at high pH did not converge in over an
hour.

## Julia problems seen in these runs

- 3D runs end with a `BoundsError` in `write_dft_fields`, which indexes `mu_ex_K[i, j]`
  as if the grid were 1D. Every other analysis file is written first; only
  `restart_fields.txt` is missing. The Python version writes the 3D restart file.
- `SoftDFT` does not precompile as a package, because `get_first_of_type` is defined
  twice (in `objective_bulkstate.jl` and `residual_iLST.jl`). Loading with
  `include("src/edit_SoftDFT.jl")` works.
- The Manifest was resolved with Julia 1.12.0; with Julia 1.10 `Pkg.instantiate()`
  fails (OpenSSL_jll), even though `Project.toml` allows 1.10.
