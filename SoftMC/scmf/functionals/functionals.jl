# Hard-sphere repulsion
#include("excluded_volume/TPTNmfmt.jl")
#register_functional(:TPTNmsa, TPTNmfmtFunctional)

# Hard-sphere excluded volume (mfmt)
include("excluded_volume/TPT1mfmt.jl")
register_functional(:TPT1mfmt, scTPT1mfmtFunctional)

include("excluded_volume/TPTNmfmt.jl")
register_functional(:TPTNmfmt, scTPTNmfmtFunctional)

# Electrostatic correlations (MSA)
include("electrostaticcorrelations/TPT1msa.jl")
register_functional(:TPT1msa, scTPT1msaFunctional)

include("electrostaticcorrelations/TPTNmsa.jl")
register_functional(:TPTNmsa, scTPTNmsaFunctional)