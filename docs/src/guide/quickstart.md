# Quick start

Every SoftDFT calculation is driven by one YAML file. The same file feeds every stage of the pipeline: `iLST` reads the species, reactions, monomers, system and model sections; `iDFT` additionally reads `geometry` and `numerical`; `SCMF` additionally reads `simulation`.

## 1. A bulk calculation (iLST)

A 4 M 1:1 electrolyte with square-well attractions, from `src/iLST/examples/input.yaml`:

```yaml
procedure: iLST

species:
  - sequence: "E"
    concentration: 4.0          # mol/L
  - sequence: "c"
    concentration: 4.0
    adjustable: true            # adjusted to keep the bulk neutral

monomers:
  E: {diameter: 1.11, valence: -1.0}
  c: {diameter: 0.64, valence: +1.0}

pairs:
  square_well:
    E, E: {energy: 0.12, lambda: 1.397273605563621}
    E, c: {energy: 0.65, lambda: 1.397273605563621}

system:
  temperature: 298.15
  dielectric_constant: 78.4

model: [ideal, coul, sw, TPT1mfmt, TPT1msa]
```

```julia
julia> include("src/edit_SoftDFT.jl")
julia> bulk = iLST("src/iLST/examples/input.yaml")
julia> bulk.bulk.mu_species      # chemical potential of each species (kT)
julia> bulk.bulk.Pressure[1]     # pressure (kT per l_sc^3)
```

## 2. A weak polyacid brush (iDFT)

A grafted chain of 25 acidic segments `A` that can lose a proton and become `B`, in a salt solution at pH 7, from `src/iDFT/examples/input.yaml`:

```yaml
procedure: iDFT

geometry:
  coordinate_system: Cartesian
  dimensions: [30.0]            # box length in l_sc
  bin_width: [0.01]
  external_field:
    hard_walls:    {dims: [1]}
    charged_walls: {dims: [1], charge: [0.0, -0.0]}

species:
  - sequence: "AAAAAAAAAAAAAAAAAAAAAAAAA"
    density: 0.0
    fixed:                      # grafted: segment 1 tethered at the left wall
      density: 0.2              # grafting density, chains per l_sc^2
      segment: [1]
      position: ["left"]
  - {sequence: "c", density: 0.01, adjustable: true}   # salt cation
  - {sequence: "a", density: 0.01, adjustable: true}   # salt anion
  - {sequence: "Y", pSpecies: 7.0}                     # proton: pH = 7
  - {sequence: "Z"}                                    # hydroxide

reactions:
  - {species: ["A", "Y", "B"], coeffs: [-1, +1, +1], pK: 4.756}   # A ⇌ Y + B
  - {species: ["Y", "Z"],      coeffs: [+1, +1],     pK: 14.0}    # water

monomers:
  A: {diameter: 1.0, valence:  0.0}
  B: {diameter: 1.0, valence: -1.0}
  c: {diameter: 1.0, valence: +1.0}
  a: {diameter: 1.0, valence: -1.0}
  Y: {diameter: 1.0, valence: +1.0}
  Z: {diameter: 1.0, valence: -1.0}

system: {temperature: 298.15, dielectric_constant: 78.4}

numerical: {damping: 0.01, mixing_max: 0.01, tole: 1e-6}

model: [ideal, TPT1mfmt, TPT1msa, coul]
```

```julia
julia> dft = iDFT("src/iDFT/examples/input.yaml")
```

`iDFT` solves the bulk reservoir first, builds the grid and fields, iterates to self-consistency and then writes its analysis files to the working folder:

| File | Contents |
|---|---|
| `grand_potential.txt` | Grand potential of the inhomogeneous system |
| `brush_height.txt` | First-moment brush height, Eq. (S73) |
| `cvt.txt` | Contact-value-theorem check at the walls |
| `rho_beads_K.txt` | Density profile of every monomer type |
| `rho_segments_<sequence>.txt` | Density of every segment in every state |
| `state_fraction_<sequence>.txt` | Local fraction of each segment in each state |
| `total_state_fractions_<sequence>.txt` | Degree of ionization of each segment, Eq. (S71) |
| `MEP.txt` | Mean electrostatic potential |
| `excess_adsorption.txt` | Excess adsorption of each species |
| `restart_fields.txt` | Converged fields, for restarting a nearby calculation |
| `error_log.txt` | Residual at every iteration |

## 3. A titration curve

`routines/adjust_pH.jl` sweeps the proton `pSpecies` and restarts each point from the previous solution; `NonlinearSolvers/continuation/objective_pac.jl` traces the same branch with pseudo-arc-length continuation (`pac_continuation(input_file)`). See [Numerical methods](../theory/numerics.md#Continuation).

## 4. SC-iDFT with SoftMC

Mark the polymer as simulated and add a `simulation` block (from `SoftMC/scmf/examples/input.yaml`):

```yaml
species:
  - sequence: "AAAAAAAAAAAAAAAAAAAAAAAAA"
    density: 0.0
    evaluation: "simulation"    # sample this species by single-chain MC
    fixed: {density: 0.01975, segment: [1], position: ["left"]}

simulation:
  num_copies: 100      # independent chains per species
  n_equil: 1000        # equilibration sweeps (in units of 1/p_sample cycles)
  n_trial: 1000        # production samples
  p_sample: 0.05       # one sample every 1/p_sample cycles
  p_conform: 0.9       # probability that a move is conformational, not a state flip
  functionals: [TPTNmfmt, TPTNmsa]   # long-range intrachain terms (optional)
```

```julia
julia> include("SoftMC/scmf/scmf.jl")
julia> sc = SCMF("SoftMC/scmf/examples/input_3D.yaml")
```

See [Single-chain simulation and SC-iDFT](../theory/scidft.md) for the method and [SoftMC](../code/softmc.md) for the code.
