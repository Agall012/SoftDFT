# Installation

SoftDFT is a Julia project. It needs **Julia 1.10 or newer** (the `[compat]` entry in `Project.toml`).

## Get the code

```bash
git clone https://github.com/Agall012/SoftDFT.git
cd softdft
```

The repository holds two codes side by side:

| Folder | What it is |
|---|---|
| `SoftDFT/` | The Julia package: molecular system, iLST, geometry, iDFT, nonlinear solvers, phase equilibria |
| `SoftMC/` | Single-chain-in-mean-field (SCMF) Monte Carlo, which gives SC-iDFT. It loads SoftDFT's source directly |
| `docs/` | This documentation (Documenter.jl) |

## Install the dependencies

From the `SoftDFT` folder:

```julia
julia> using Pkg
julia> Pkg.activate(".")
julia> Pkg.instantiate()
```

`Project.toml` declares these dependencies:

| Package | Used for |
|---|---|
| `YAML` | Reading input files |
| `FFTW` | Fourier transforms for convolutions and the Poisson equation |
| `LinearAlgebra`, `IterativeSolvers` | Least-squares step in Anderson mixing (`lsqr!`), dot products |
| `LazyArrays` | Fused, allocation-free reductions in the bulk free energies (`@~`) |
| `LoopVectorization` | Vectorized loops |
| `IterTools`, `UnPack`, `DelimitedFiles`, `Printf` | Utilities and output |

SoftMC also uses `Random` from the standard library.

!!! note "GPU support"
    The present code runs on the CPU through FFTW. A CUDA.jl back end for the FFT convolutions, Poisson solves and dynamic DFT is part of the [Roadmap](../roadmap.md); it is not a dependency yet.

## Load the code

SoftDFT is organised as a module, `src/SoftDFT.jl`, which includes every component in order:

```julia
julia> include("src/SoftDFT.jl")
julia> using .SoftDFT
```

During development it is often simpler to include the files directly, which is what `src/edit_SoftDFT.jl` does:

```julia
julia> include("src/edit_SoftDFT.jl")   # defines molecular_system, iLST, iDFT, ...
```

SoftMC is loaded from its own entry point, which in turn includes `../../SoftDFT/src/iDFT/iDFT.jl` relative to itself:

```julia
julia> include("SoftMC/scmf/scmf.jl")   # defines SCMF(...)
```

## Build these docs locally

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
# open docs/build/index.html
```

The documentation build needs only Documenter.jl; it does not load SoftDFT.
