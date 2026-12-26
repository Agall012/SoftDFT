@inline function eval_mu_functional!(
    dft_system::IsingDFT,
    configuration,
    functionals::Tuple
)
    @unpack bulk_system, geometry, fields = dft_system
    @unpack mu_sim_hat = fields.fourier

    @. mu_sim_hat = 0.0

    eval_mu_functional!(bulk_system, fields, geometry, configuration, functionals)
end

# === Base case: empty tuple ===
@inline function eval_mu_functional!(
    bulk_system::IsingLST,
    fields::SpatialFields,
    geometry::CoordSystem,
    configuration,
    ::Tuple{},
)
    return
end

# === Recursive case: unpack one functional at a time ===
@inline function eval_mu_functional!(
    bulk_system::IsingLST,
    fields::SpatialFields,
    geometry::CoordSystem,
    configuration,
    functionals::Tuple,
)

    eval_mu_functional!(bulk_system, fields, geometry, configuration, functionals[1])
    eval_mu_functional!(bulk_system, fields, geometry, configuration, Base.tail(functionals))
end
