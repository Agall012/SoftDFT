# Input file reference

A SoftDFT input is a YAML file with the sections below. Lengths are in reduced units of ``l_{sc}`` (0.5 nm unless set under `reduced_units`), energies in ``k_BT``, number densities in ``l_{sc}^{-3}`` and concentrations in mol/L.

## `procedure`

A label for the calculation: `iLST`, `iDFT` or `phase_equilibria`. The function you call (`iLST(...)`, `iDFT(...)`, `phase_equilibria(...)`, `SCMF(...)`) decides what runs; the label documents the intent.

## `reduced_units` (optional)

```yaml
reduced_units:
  l_sc: 0.5      # nm; the length unit of the whole calculation
```

`process_constants` (`molecular_system/setup/core/constants/process_constants.jl`) stores ``l_{sc}`` with ``\varepsilon_0``, ``e``, ``k_B`` and ``N_A`` in a `ConstantsStruct`. Conversions between densities and concentrations are in `molecular_system/setup/core/conversions/conversions.jl`.

## `species`

A list. Each entry defines one species by its segment sequence.

| Key | Meaning |
|---|---|
| `sequence` | Required. Monomer names, one letter per segment. Branches use parentheses and repeats a trailing integer: `"A(BC)2"` is `A` with the branch `BC` repeated twice. See [Architectures](../theory/model.md#Architectures). |
| `density` | Bulk number density, ``l_{sc}^{-3}`` |
| `concentration` | Bulk concentration, mol/L |
| `pSpecies` | Fixes the chemical potential through ``-\log_{10}`` of the activity, as pH does for the proton |
| `adjustable` | `true` lets the solver change this density to keep the bulk electroneutral |
| `role` | Optional tag used when assigning neutralizing partners (default `monomer`) |
| `fixed` | Tethers segments to a wall (brushes). Keys: `density` (grafting density, chains per ``l_{sc}^2``), `segment` (list of segment indices), `position` (`"left"` or `"right"`, one per segment) |
| `evaluation` | `"analytical"` (default: propagators) or `"simulation"` (sampled by SoftMC) |

Rules enforced by `parse_species`: at most one of `density`, `concentration` and `pSpecies`; `pSpecies` cannot be combined with `adjustable`; a species with `fixed` must have zero bulk density. Species with none of these keys are allowed and are resolved through reactions (for example `Z`, the hydroxide, from the water equilibrium).

## `reactions`

```yaml
reactions:
  - species: ["A", "Y", "B"]   # A ⇌ Y + B : acid dissociation
    coeffs:  [-1, +1, +1]
    pK: 4.25
  - species: ["Y", "Z"]        # ∅ ⇌ Y + Z : water autoionization
    coeffs:  [+1, +1]
    pK: 14.0
```

Coefficients must be ``\pm 1`` and charge must balance. A reaction whose reactant and product are monomers of the same polymer builds a **state family** (here `A` and `B` are two states of one segment) and is converted into a free-energy shift ``\Delta\mu^H`` per state (see [Ising charge states](../theory/ising_states.md)). A reaction with no reactants or no products, such as water, fixes the partner's `pSpecies` from the other's.

## `monomers`

```yaml
monomers:
  A: {diameter: 1.0, valence: 0.0}
  B: {diameter: 1.0, valence: -1.0}
```

Each monomer type, including every charge state of an ionizable segment and every small ion, gets a hard-sphere `diameter` (``l_{sc}``) and a `valence`.

## `pairs` (optional)

```yaml
pairs:
  square_well:
    A, A: {energy: -1.0, lambda: 1.5}
```

Square-well parameters for the `sw` model: well depth `energy` (``k_BT``) and range `lambda` in units of the contact distance (default 1.5).

## `system`

```yaml
system:
  temperature: 298.15          # K
  dielectric_constant: 78.4
```

The Bjerrum length ``l_B = e^2/(4\pi\varepsilon_0\varepsilon_r k_BT)`` is computed from these (`get_Bjerrumlength.jl`) and stored in `properties.system[:bjerrum_length]` in units of ``l_{sc}``.

## `model`

The free-energy contributions, by registry key. The same list configures the bulk models (iLST) and, for the keys that have one, the inhomogeneous functionals (iDFT).

| Key | Contribution | Bulk type | iDFT type |
|---|---|---|---|
| `ideal` | Ideal gas | `IdealFreeEnergy` | built into the Euler–Lagrange equations |
| `mfmt` | Hard spheres, modified fundamental measure theory | `MFMTFreeEnergy` | `mfmtFunctional` |
| `TPT1mfmt` | MFMT plus first-order TPT chain connectivity of hard spheres | `TPT1MFMTFreeEnergy` | `TPT1mfmtFunctional` |
| `msa` | Electrostatic correlations, mean spherical approximation | `MSAFreeEnergy` | `msaFunctional` |
| `TPT1msa` | MSA plus its TPT1 bond (cavity) term | `TPT1MSAFreeEnergy` | `TPT1msaFunctional` |
| `bimsa` | Binding MSA with all intrachain pairs, bulk only | `BIMSAFreeEnergy` | none |
| `LRmsa` | Long-range intrachain MSA correlations with a variational persistence length (add to `TPT1mfmt` + `TPT1msa`), bulk only, linear chains | `LRMSAFreeEnergy` | none |
| `sw` | Square-well attraction, mean field | `SquareWellFreeEnergy` | `SquareWellFunctional` |
| `coul` | Mean electrostatic (Galvani/Donnan) potential | `CoulombFreeEnergy` | `CoulombFFT` (Poisson) |

Use `TPT1mfmt` instead of, not in addition to, `mfmt` (it contains it); the same holds for `TPT1msa` and `msa`.

## `geometry` (iDFT and SCMF)

```yaml
geometry:
  coordinate_system: Cartesian
  dimensions: [2.0, 2.0, 70.0]   # box lengths, 1 to 3 entries
  bin_width: [0.1, 0.1, 0.1]
  external_field:
    hard_walls:        {dims: [3]}
    charged_walls:     {dims: [3], charge: [0.1, -0.1]}   # left, right; e per l_sc^2
    pointcharge_walls: {dims: [3], charge: [0.0, 0.0]}
    sw_walls:
      dims: [3]
      monomers:
        B: {energy: [[-3.0, -0.5]], lambda: [[1.5, 1.5]]}
    input_external: {dims: [3], file: external_potential.csv}
```

The number of entries in `dimensions` sets the grid dimensionality (`CartesianZ`, `CartesianYZ`, `CartesianXYZ`). Directions without walls are periodic. A direction with walls is treated by mirroring (see [Numerical methods](../theory/numerics.md#Walls-and-mirroring)), with walls at ``0`` and at the box length.

| Field | Effect |
|---|---|
| `hard_walls` | ``V^{ext}=\infty`` within ``\sigma_i/2`` of each wall |
| `charged_walls` | Fixed surface charge density on each wall plane, entering the Poisson equation |
| `pointcharge_walls` | Point charges on the wall planes |
| `sw_walls` | Square-well wall attraction per monomer type: `energy` and `lambda` per wall |
| `input_external` | Reads ``V^{ext}`` from a CSV file: grid indices then one column per monomer type |

## `numerical` (iDFT)

| Key | Default | Meaning |
|---|---|---|
| `damping` | 0.5 | Mixing numerator; the step is ``a=\min(\texttt{mixing\_max},\,\texttt{damping}/\lVert r\rVert_\infty)`` |
| `mixing_max` | 1.0 | Largest mixing fraction |
| `tole` | ``10^{-6}`` | Converged when the largest residual entry is below this |
| `switch_tole` | ``10^{-2}`` | Picard until the residual falls below this, then Anderson |
| `anderm` | 5 | Anderson memory depth |
| `max_iters` | ``10^6`` | Iteration cap |

## `simulation` (SoftMC)

| Key | Default | Meaning |
|---|---|---|
| `num_copies` | 100 | Independent chains per simulated species |
| `n_equil` | 1000 | Equilibration samples |
| `n_trial` | 1000 | Production samples |
| `p_sample` | 0.1 | One sample every ``1/p_{sample}`` field cycles |
| `p_conform` | 0.1 | Probability that a Monte Carlo move is conformational (otherwise a state flip) |
| `functionals` | none | Long-range intrachain terms: `TPT1mfmt`, `TPT1msa`, `TPTNmfmt`, `TPTNmsa` |
| `misc` | none | Free-form dictionary (for example a seed) |

## `phase_equilibria`

Two-phase coexistence between bulk phases ``\alpha`` and ``\beta`` (see `phase_input.yaml`): `type: two_phase`, `shared_unknowns`, `pressure_equal`, `charge_neutrality_alpha`, `charge_neutrality_beta`, a `numerics` block and an optional `continuation` block. Species may carry `midpoint_rule`, `phase_bias` and per-phase `alpha`/`beta` settings such as `fixed`.

| `numerics` key | Default | Meaning |
|---|---|---|
| `max_iter` | 100 | Newton iterations |
| `tol` | 1e-8 | Convergence on the max-norm of the scaled residual |
| `fd_step` | 1e-6 | Relative finite-difference step of the Jacobian |
| `max_step` | 10 | Largest change of a log density in one Newton step |
| `max_step_psi` | 2 | Largest change of the Galvani potential in one step |
| `homotopy` | true | Residual homotopy when Newton stalls |
| `trivial_tol` | 1e-4 | Separation below which a solution counts as the trivial one |
| `verbose` | 0 | 1 summary, 2 every iteration, 3 every line-search trial |
| `alpha_potential_zero` | false | Put the alpha phase (instead of beta) at zero electrostatic potential; an imposed pH then holds in alpha. `PsiG` is ψ_α − ψ_β either way |

| `continuation` key | Default | Meaning |
|---|---|---|
| `enabled` | true | Trace the binodal after the first point |
| `ds` | 1e-3 | First step of the control density (its sign sets the direction) |
| `nsteps` | 200 | Largest number of points per stage |
| `mode` | `auto` | `auto`, `control` or `separation` |
| `ds_min`, `ds_max` | 1e-7, 5e-2 | Bounds on the control step |
| `separation_switch` | 1.0 | Separation at which `auto` switches to the separation stage |
| `separation_min` | 0.01 | Separation at which the trace stops |
| `separation_ratio` | 0.7 | First ratio between successive separations |

YAML reads a number such as `1e-5` without a decimal point as text; the parser accepts both forms. See [Phase equilibria](../theory/phase_equilibria.md).
