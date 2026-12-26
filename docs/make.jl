# Build the SoftDFT documentation with Documenter.jl.
#
#   julia --project=docs -e 'using Pkg; Pkg.instantiate()'
#   julia --project=docs docs/make.jl
#
# The pages are written by hand and do not load the SoftDFT module, so the
# build only needs Documenter. Math uses ``inline`` and ```math blocks.

using Documenter

const PAGES = [
    "Home" => "index.md",
    "Getting started" => [
        "Installation" => "guide/installation.md",
        "Quick start" => "guide/quickstart.md",
        "Input file reference" => "guide/input.md",
    ],
    "Theory" => [
        "Overview and notation" => "theory/overview.md",
        "Molecular model" => "theory/model.md",
        "Grand potential and Euler–Lagrange equations" => "theory/grand_potential.md",
        "Ising charge states" => "theory/ising_states.md",
        "Excess free energy of the monomeric system" => "theory/excess.md",
        "Chain connectivity: TPT1 and cavity correlations" => "theory/tpt.md",
        "Propagators and segment densities" => "theory/propagators.md",
        "Bulk thermodynamics (iLST)" => "theory/ilst.md",
        "Phase equilibria" => "theory/phase_equilibria.md",
        "Long-range intrachain correlations (LRmsa)" => "theory/long_range.md",
        "Observables" => "theory/observables.md",
        "iDFT, PDFT and PMFT compared" => "theory/comparison.md",
        "Single-chain simulation and SC-iDFT" => "theory/scidft.md",
        "Numerical methods" => "theory/numerics.md",
    ],
    "Code" => [
        "Architecture" => "code/architecture.md",
        "Source map and API" => "code/api.md",
        "SoftMC (SC-iDFT)" => "code/softmc.md",
        "Extending SoftDFT" => "code/extending.md",
    ],
    "Examples" => [
        "Weak polyacid brush titration (PAA and PMA)" => "guide/brush.md",
        "Weak polyelectrolyte complex coacervation" => "guide/coacervation.md",
        "Validation against published results" => "guide/validation.md",
    ],
    "Roadmap" => "roadmap.md",
    "Reconstruction notes" => "notes.md",
    "References" => "references.md",
]

makedocs(
    sitename = "SoftDFT",
    authors = "Alejandro Gallegos and contributors",
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", "false") == "true",
        mathengine = Documenter.KaTeX(),
        edit_link = "main",
        assets = String[],
        inventory_version = "0.1.0",
    ),
    pages = PAGES,
    checkdocs = :none,
    warnonly = true,
)

deploydocs(
    repo = "github.com/Agall012/SoftDFT.git",
    devbranch = "main",
    push_preview = false,
)
