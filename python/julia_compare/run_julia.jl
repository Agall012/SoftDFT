# Run a SoftDFT procedure in Julia on one input, writing its output files into a directory.
#
#     julia --project=SoftDFT python/julia_compare/run_julia.jl <procedure> <input.yaml> <output_dir>
#
# procedure: iLST (prints the bulk state) or iDFT (writes the analysis files).
const SRC = joinpath(@__DIR__, "..", "..", "SoftDFT", "src", "edit_SoftDFT.jl")
include(SRC)

procedure, input, outdir = ARGS[1], abspath(ARGS[2]), ARGS[3]
mkpath(outdir)
cd(outdir) do
    t = time()
    if procedure == "iLST"
        b = iLST(input)
        open("bulk.txt", "w") do io
            println(io, "rho_species ", join(b.bulk.rho.species, " "))
            println(io, "Pressure ", b.bulk.Pressure[1])
            println(io, "mu_ex ", join(b.bulk.mu_ex, " "))
            println(io, "lng ", join(b.bulk.lng, " "))
        end
    elseif procedure == "iDFT"
        iDFT(input)
    else
        error("unknown procedure $procedure")
    end
    println("Julia $procedure finished in $(round(time() - t; digits=1)) s")
end
