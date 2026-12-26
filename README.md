# SoftDFT and SoftMC

**SoftDFT** is a Julia package for classical density functional theory of soft matter built on **Ising density functional theory (iDFT)**, in which every polymer segment carries an internal state (for example its protonation state) along with its position. **SoftMC** couples iDFT to single-chain Monte Carlo, giving **single-chain-in-Ising-density-functional-theory (SC-iDFT)**.

Documentation: **https://agall012.github.io/SoftDFT/** (theory, code architecture, input reference, examples, validation and roadmap).

## Layout

| Folder | Contents |
|---|---|
| `SoftDFT/` | The Julia package: `molecular_system`, `iLST` (bulk), `geometry`, `iDFT` (inhomogeneous), `NonlinearSolvers`, `phase_equilibria`, and sweep routines |
| `SoftMC/` | Single-chain-in-mean-field Monte Carlo (`scmf/`), which loads SoftDFT's source |
| `python/` | A Python port of SoftDFT and SoftMC (same inputs and output files; NumPy/SciPy, optional CuPy GPU backend). See `python/README.md` |
| `docs/` | Documenter.jl sources for the documentation site |
| `tools/` | A script that builds a single-page HTML preview of the docs with pandoc |

## Quick start

```julia
julia> cd("SoftDFT"); using Pkg; Pkg.activate("."); Pkg.instantiate()
julia> include("src/edit_SoftDFT.jl")
julia> dft = iDFT("src/iDFT/examples/input.yaml")   # weak polyacid brush
```

```julia
julia> include("SoftMC/scmf/scmf.jl")
julia> sc = SCMF("SoftMC/scmf/examples/input_3D.yaml")   # SC-iDFT
```

In Python:

```bash
cd python && pip install -e . && python3 -c "import softdft as S; S.iDFT('../SoftDFT/test_input.yaml')"
```

## Building the documentation

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The `Documentation` workflow builds the site on every push to `main` and deploys it to the `gh-pages` branch.

## Citing

A. Gallegos, G. M. C. Ong and J. Wu, *Ising density functional theory for weak polyelectrolytes with strong coupling of ionization and intrachain correlations*, J. Chem. Phys. **155**, 241102 (2021). See `CITATION.cff` for the software.

## License

MIT (see `LICENSE`).
