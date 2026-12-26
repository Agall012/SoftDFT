include("print_array.jl")
include("grand_potential.jl")
include("degree_of_dissociation.jl")
include("brush_height.jl")
include("output_arrays.jl")
include("contact_value_theorem.jl")
include("density_ij.jl")
include("write_dft_fields.jl")

function call_analysis(dft_system :: IsingDFT)

    contact_value_theorem(dft_system)
    write_scalar_value(grand_potential(dft_system), "grand_potential.txt")

    brush_height(dft_system)
    output_arrays(dft_system)

    write_dft_fields(
        dft_system.fields.excess.mu_ex_K,
        dft_system.fields.excess.lng_K,
        dft_system.fields.excess.Psi,
        dft_system.fields.excess.PsiC;
        filename = "restart_fields.txt"
    )
end