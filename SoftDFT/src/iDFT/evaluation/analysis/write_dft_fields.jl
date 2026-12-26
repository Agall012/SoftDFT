function read_dft_fields(filename::String)

    # Temporary storage
    mu_data   = Tuple{Int,Int,Float64}[]
    lng_data  = Tuple{Int,Int,Int,Float64}[]
    psi_data  = Tuple{Int,Float64}[]
    psic_data = Tuple{Int,Float64}[]

    open(filename, "r") do io
        for line in eachline(io)

            line = strip(line)

            # Skip blank lines and comments
            if isempty(line) || startswith(line, "#")
                continue
            end

            parts = split(line)

            if parts[1] == "mu_ex_K"

                i   = parse(Int, parts[2])
                j   = parse(Int, parts[3])
                val = parse(Float64, parts[4])

                push!(mu_data, (i, j, val))

            elseif parts[1] == "lng_K"

                i   = parse(Int, parts[2])
                j   = parse(Int, parts[3])
                k   = parse(Int, parts[4])
                val = parse(Float64, parts[5])

                push!(lng_data, (i, j, k, val))

            elseif parts[1] == "Psi"

                i   = parse(Int, parts[2])
                val = parse(Float64, parts[3])

                push!(psi_data, (i, val))

            elseif parts[1] == "PsiC"

                i   = parse(Int, parts[2])
                val = parse(Float64, parts[3])

                push!(psic_data, (i, val))

            else
                error("Unknown field entry: $(parts[1])")
            end
        end
    end

    # --------------------------------------------------
    # Determine dimensions
    # --------------------------------------------------

    mu_n1 = maximum(x[1] for x in mu_data)
    mu_n2 = maximum(x[2] for x in mu_data)

    lng_n1 = maximum(x[1] for x in lng_data)
    lng_n2 = maximum(x[2] for x in lng_data)
    lng_n3 = maximum(x[3] for x in lng_data)

    psi_n  = maximum(x[1] for x in psi_data)
    psic_n = maximum(x[1] for x in psic_data)

    # --------------------------------------------------
    # Allocate arrays
    # --------------------------------------------------

    mu_ex_K = zeros(Float64, mu_n1, mu_n2)
    lng_K   = zeros(Float64, lng_n1, lng_n2, lng_n3)
    Psi     = zeros(Float64, psi_n)
    PsiC    = zeros(Float64, psic_n)

    # --------------------------------------------------
    # Fill arrays
    # --------------------------------------------------

    for (i, j, val) in mu_data
        mu_ex_K[i, j] = val
    end

    for (i, j, k, val) in lng_data
        lng_K[i, j, k] = val
    end

    for (i, val) in psi_data
        Psi[i] = val
    end

    for (i, val) in psic_data
        PsiC[i] = val
    end

    return (
        mu_ex_K = mu_ex_K,
        lng_K   = lng_K,
        Psi     = Psi,
        PsiC    = PsiC
    )
end

function load_dft_fields!(
    dft_system,
    filename::String
)

    saved = read_dft_fields(filename)

    mu_ex_K = dft_system.fields.excess.mu_ex_K
    lng_K   = dft_system.fields.excess.lng_K
    Psi     = dft_system.fields.excess.Psi
    PsiC    = dft_system.fields.excess.PsiC

    # --------------------------------------------------
    # Check dimensions
    # --------------------------------------------------

    size(mu_ex_K) == size(saved.mu_ex_K) ||
        error(
            "mu_ex_K size mismatch: " *
            "system $(size(mu_ex_K)), " *
            "restart $(size(saved.mu_ex_K))"
        )

    size(lng_K) == size(saved.lng_K) ||
        error(
            "lng_K size mismatch: " *
            "system $(size(lng_K)), " *
            "restart $(size(saved.lng_K))"
        )

    size(Psi) == size(saved.Psi) ||
        error(
            "Psi size mismatch: " *
            "system $(size(Psi)), " *
            "restart $(size(saved.Psi))"
        )

    size(PsiC) == size(saved.PsiC) ||
        error(
            "PsiC size mismatch: " *
            "system $(size(PsiC)), " *
            "restart $(size(saved.PsiC))"
        )

    # --------------------------------------------------
    # Load restart
    # --------------------------------------------------

    mu_ex_K .= saved.mu_ex_K
    lng_K   .= saved.lng_K
    Psi     .= saved.Psi
    PsiC    .= saved.PsiC

    println("Loaded DFT restart fields from: $filename")

    return nothing
end

function write_dft_fields(
    mu_ex_K,
    lng_K,
    Psi,
    PsiC;
    filename="dft_fields.txt"
)

    open(filename, "w") do io

        println(io, "# mu_ex_K")
        println(io, "# size = ", size(mu_ex_K))
        for i in axes(mu_ex_K, 1)
            for j in axes(mu_ex_K, 2)
                println(io, "mu_ex_K $i $j ", mu_ex_K[i, j])
            end
        end

        println(io)
        println(io, "# lng_K")
        println(io, "# size = ", size(lng_K))
        for i in axes(lng_K, 1)
            for j in axes(lng_K, 2)
                for k in axes(lng_K, 3)
                    println(io, "lng_K $i $j $k ", lng_K[i, j, k])
                end
            end
        end

        println(io)
        println(io, "# Psi")
        println(io, "# size = ", size(Psi))
        for i in eachindex(Psi)
            println(io, "Psi $i ", Psi[i])
        end

        println(io)
        println(io, "# PsiC")
        println(io, "# size = ", size(PsiC))
        for i in eachindex(PsiC)
            println(io, "PsiC $i ", PsiC[i])
        end
    end

    return nothing
end