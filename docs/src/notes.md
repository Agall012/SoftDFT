# Reconstruction notes

The text versions of the iDFT letter, the SC-iDFT manuscript and SI, and the proposal lost most equations in conversion. The equations on this site were rebuilt from the PDF of the iDFT SI (checked against its page images), from LaTeX that survived in the topical review, and from the code. This page lists every place where that involved a judgement, so each can be checked against the published versions.

## Equations rebuilt, not copied

| Where | What | Rebuilt from |
|---|---|---|
| [Grand potential](theory/grand_potential.md) | Grand potential and Euler–Lagrange equations (letter Eqs. 1, 4–5) | SC-iDFT SI Eq. S1, review Eqs. 3 and 6, iDFT SI S38 and S56–S60 |
| [Ising states](theory/ising_states.md) | ``\Delta\mu^H`` (letter Eqs. 2–3) | Review Eq. 4 and `assign_delta_muH!` |
| [Comparison](theory/comparison.md) | iDFT, PMFT and PDFT ionization (letter Eqs. 10–12) | Letter text and SI propagators |
| [SC-iDFT](theory/scidft.md) | Hard-sphere contact term and screened MSA pair term for all pairs; long-range energy | `calc_lny_hs` and `calculate_E_LR` in SoftMC |
| [Roadmap](roadmap.md) | Dynamic DFT equation | Proposal text |

## Differences between the printed SI and the code

1. **Propagator sign (S52–S55).** The SI writes ``\exp[-\beta\tau/2+\beta\mu^\infty]`` with ``\tau=+k_BT\,\overline{\ln y}``. The functional derivative (S45) and the code (`exp(lng_K/2)`) give ``\exp[+\tfrac12\overline{\ln y}-\beta\mu^\infty]``. The site follows S45 and the code.
2. **Hard-sphere contact value (S41).** The SI shows two of the three Yu–Wu terms and omits ``(1-n_3)^2`` in the second. The code uses the full contact value; the site does too.
3. **Bond weighted density (S43–S44).** The SI's ``1/(4\pi\sigma^2)`` does not normalize a delta shell of radius ``\sigma/2``, whose area is ``\pi\sigma^2``; S54–S55 and the code use ``1/(\pi\sigma^2)``.

## Theory in the papers that is not in SoftDFT 0.1

- The Gillespie–Valiskó–Boda reference fluid and quadratic expansion for inhomogeneous MSA (S14–S27). The code evaluates bulk MSA on shell-averaged densities.
- The local electric potential correction (S28–S35).
- The rebridging and regrowth moves of SC-iDFT: rebridging is commented out; the active moves are a configurational-bias one-segment move and state flips.
- GPU execution (no CUDA.jl dependency yet).

## Values that could not be recovered

- The intrinsic pK of PAA and of PMA, and the extra nearest-neighbour term for PMA, in the iDFT letter. Candidates from the open-access copy of the Soft Matter 2021 fits are on the [brush page](guide/brush.md) (PAA pK 5.22; PMA pK 4.47 with a racemic pair term of −4.53 ``k_BT``); they still need checking against the letter.
- **Settled since:** the SC-iDFT values written as symbols (PAA pK 4.756, segment diameter 5.0 Å, 0.10 and 1.00 chains/nm², 10 mM) come from that paper's open-access copy, and the topical review's ``\mathrm{p}K_a`` is 4.0, confirmed by its figure data.

## Figure data

The topical review's Figs. 6 and 7 are stored as data in `validation/data/` (see its README). Of the files supplied, three were duplicates, one lost its first row and the nested `data_files.zip` could not be opened. The density-profile columns are taken as pH 2.0, 6.5 and 11.0 at 5.0 mM from the review's caption; the plotting notebook labels them "Monomer 1–3".

## Points in the code worth checking

- `get_scmf_fields` (SoftMC) builds the chain field without the ``Z\,e\psi`` term that the iDFT one-body potential includes.
- The TPT1-MSA bond term in the code is ``-l_BZ'_iZ'_j/\sigma_{ij}``, which equals ``\ln y^{el}-\beta\mu^\infty`` from S39 and S41: the bare Coulomb term cancels, so ``\mu^\infty`` is not applied separately. This is consistent, but it means that turning off `TPT1msa` also removes the nearest-neighbour Coulomb energy.
- The proposal plans GPLv3; `LICENSE` is MIT.
- Bulk thermodynamic consistency (`check_gibbs_duhem`, see [Phase equilibria](theory/phase_equilibria.md)): with `bimsa` the pressure does not satisfy ``dP=\sum\rho\,d\mu`` (relative error 1.0 for the polyampholyte of `new_phase.yaml`); with `TPT1msa` and charge regulation it is off by about 2–3 %, and without charge regulation it is exact to ``10^{-8}``. The missing or extra term in `eval_bulk_pressure` (or in the `bimsa` free energy) has not been identified.

## Items the papers state only in words

The SI equations of the SC-iDFT free energy and its derivative (two-body densities ``\rho_{i\vert j}`` for all pairs, the intermolecular ``\mu^{ch}``) are described on the SC-iDFT page in words and in the code's terms, not as rebuilt formulas.
