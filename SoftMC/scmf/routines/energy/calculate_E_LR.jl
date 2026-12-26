# === Base case ===
@inline function calculate_E_LR(
    ::Int, ::Any, ::Any, ::Tuple{}
)
    return 0.0
end


# === Recursive case ===
@inline function calculate_E_LR(
    u, config, dft_system, functionals::Tuple
)
    return calculate_E_LR(u, config, dft_system, first(functionals)) +
           calculate_E_LR(u, config, dft_system, Base.tail(functionals))
end
