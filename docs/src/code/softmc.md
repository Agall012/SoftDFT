# SoftMC: the SC-iDFT code

SoftMC implements the [single-chain-in-mean-field algorithm](../theory/scidft.md) on top of SoftDFT. It includes SoftDFT's iDFT source directly (`include("../../SoftDFT/src/iDFT/iDFT.jl")`) and adds the chain sampling and the long-range intrachain functionals.

## Flow

```julia
SCMF(input_file)
  ├─ iLST(dataset)                       # bulk reservoir
  ├─ geometry_system(dataset)
  ├─ setup_iDFT(dataset, bulk, geom)     # iDFT with the polymer as SimulationEval
  ├─ setup_scmf(dataset, dft_system)     # chains, functionals, numerics
  └─ eval_singlechainmeanfield(scmf)     # solver_scmf
```

`solver_scmf` runs `n_equil/p_sample` equilibration cycles and `n_trial/p_sample` production cycles, collecting a sample every ``1/p_{sample}`` cycles and writing the mean squared distances from segment 1 to `end_to_end_data.txt`. Each cycle is `objective_scmf`:

| Step | Function | File |
|---|---|---|
| Converge ions and fields with the polymer fixed | `solver_dft(dft_system)` | SoftDFT `iDFT/evaluation/objective/solver_dft.jl` |
| Field on each segment and state | `get_scmf_fields` (``\lambda=\mu^{ex}+V^{ext}+\Delta\mu^H``) and `eval_two_body_terms!` | `evaluation/objective/functions/get_scmf_fields.jl` |
| Move every chain | `configurationalMC!` → `conformationbiasMC!` or `chemicalstateMC!` | `routines/` |
| Histogram the chains | `rebuild_profiles` | `setup/setup_steps/rebuild_profiles.jl` |
| Restore neutrality | `eval_electroneutrality!` (Newton on the ion prefactor) | `evaluation/objective/functions/eval_electroneutrality.jl` |
| Excess field from the chains | `eval_mu_functional!` | `evaluation/objective/functions/eval_mu_functional.jl` |

## Configurations

Each simulated species holds `num_copies` chains, each a `4 × M` matrix: rows 1–3 the coordinates of every segment and row 4 the index of its state within its state family. `initialize_configs.jl` grows random self-avoiding chains from the tethered segment, respecting the walls (`generate_random_configs`, `walk_recursive`), or loads a previous run or a configuration file. `report_config` writes configurations to `configuration_out.txt`.

## Monte Carlo moves

| Move | Function | Acceptance |
|---|---|---|
| Configurational-bias one-segment move | `move_onebead!` with `get_sphere!`/`get_cone!` trial positions, `select_conform` | Ratio of Rosenbluth weights ``W_{new}/W_{old}`` |
| State flip of one segment | `chemicalstateMC!` | ``\min\{1,\exp[-\beta\Delta\lambda-\beta\Delta E^{LR}]\}`` |
| Rebridging | `rebridging.jl` | Present but commented out in this version |

`pick_segment` chooses the segment to move with weight ``(d+10^{-6})^{0.5}``, ``d`` its distance along the chain from the nearest tethered segment, so free ends move more often. `check_overlap` rejects any intrachain overlap.

## Functionals

| Key | Type | Long-range term |
|---|---|---|
| `TPT1mfmt` | `scTPT1mfmtFunctional` | Hard-sphere contact value, bonded pairs |
| `TPT1msa` | `scTPT1msaFunctional` | MSA bond term, bonded pairs |
| `TPTNmfmt` | `scTPTNmfmtFunctional` | Hard-sphere contact for bonded pairs and an overlap check for all pairs |
| `TPTNmsa` | `scTPTNmsaFunctional` | Screened MSA pair term ``-l_BZ'_iZ'_je^{-\kappa(r-\sigma_{ij})}/r`` for **all** pairs |

Each provides `calculate_E_LR(u, config, dft_system, f)`, the chain's long-range energy used in the Monte Carlo acceptance.

## Structures

| Type | Holds |
|---|---|
| `SingleChainMeanField` | `dft_system`, `configuration`, `densityfield`, `lambda_K`, `functionals`, `solver_temps`, `numerics` |
| `scmfNumerics` | `n_equil`, `n_trial`, `num_copies`, `p_conform`, `p_sample`, `functionals`, `misc` |
| `SolverTemps` | Work arrays for trial configurations and weights |

## Things to check

- `get_scmf_fields` builds the segment field from ``\mu^{ex}``, ``V^{ext}`` and ``\Delta\mu^H`` and does not add ``Z\,e\psi``, which the iDFT one-body potential includes. Whether the mean electrostatic potential reaches the chains by another route is worth confirming.
- The jupyter notebook in `examples/` plots configurations and profiles from the output files.
