
using Printf


# ============================================================
# Generic continuation parameter
# ============================================================

struct ContinuationParameter
    name::Symbol
    getter::Function
    setter!::Function

    lower::Float64
    upper::Float64
end


mutable struct ContinuationResults
    directory::String
    records::Vector{Any}
end

# ============================================================
# Model-specific adapter:
# define which arrays are continuation solution variables
# ============================================================

function get_dft_solution_variables(dft_system)

    fields = dft_system.fields

    return (
        fields.excess.mu_ex_K,
        fields.excess.lng_K,
        fields.excess.Psi,
        fields.excess.PsiC
    )
end


# ============================================================
# Copy solution variables between compatible DFT systems
# ============================================================

function copy_dft_solution!(
    new_system,
    old_system
)

    new_vars =
        get_dft_solution_variables(
            new_system
        )

    old_vars =
        get_dft_solution_variables(
            old_system
        )

    length(new_vars) == length(old_vars) ||
        error(
            "Number of solution-variable blocks changed."
        )

    for (new, old) in zip(
        new_vars,
        old_vars
    )

        size(new) == size(old) ||
            error(
                "Solution-variable size mismatch: " *
                "$(size(old)) -> $(size(new))"
            )

        new .= old
    end

    return nothing
end


# ============================================================
# Flatten solution variables + continuation parameter
#
# X = [solution variables ; λ]
# ============================================================
function flatten_continuation_state!(
    X,
    solution_variables,
    λ
)

    n_fields = length(X) - 1

    temp =
        zeros(
            Float64,
            n_fields
        )

    flatten_solution!(
        temp,
        solution_variables
    )

    X[1:n_fields] .= temp

    X[end] = λ

    return nothing
end


function apply_continuation_state!(
    solution_variables,
    λ_ref,
    X
)

    n_fields = length(X) - 1

    temp =
        collect(
            X[1:n_fields]
        )

    apply_flat_solution!(
        solution_variables,
        temp
    )

    λ_ref[] = X[end]

    return nothing
end

# ============================================================
# Solve ordinary DFT problem at one continuation value
# ============================================================

function solve_continuation_point(
    dataset,
    parameter::ContinuationParameter,
    λ;
    restart=nothing
)

    # Work with a fresh copy
    data =
        deepcopy(dataset)

    # Set continuation parameter
    parameter.setter!(
        data,
        λ
    )

    # Build new DFT system
    bulk_system =
        iLST(data)

    geometry =
        geometry_system(data)

    dft_system =
        setup_iDFT(
            data,
            bulk_system,
            geometry
        )

    # Optional restart from previous point
    if restart !== nothing

        copy_dft_solution!(
            dft_system,
            restart
        )

    end

    # Solve normally
    solver_dft(
        dft_system
    )

    update_dft_state!(dft_system)
    
    return data, dft_system
end


# ============================================================
# Initialize continuation using two ordinary converged points
# ============================================================

function initialize_continuation(
    dataset,
    parameter::ContinuationParameter;
    λ0=nothing,
    parameter_step=0.05,
    direction=1
)

    # --------------------------------------------------------
    # Direction
    # --------------------------------------------------------

    direction =
        sign(direction)

    direction == 0 &&
        error(
            "Continuation direction cannot be zero."
        )


    # --------------------------------------------------------
    # First parameter value
    # --------------------------------------------------------

    if λ0 === nothing

        λ0 =
            parameter.getter(
                dataset
            )

    end


    parameter.lower <= λ0 <= parameter.upper ||
        error(
            "Initial continuation value $λ0 is outside " *
            "[$(parameter.lower), $(parameter.upper)]."
        )


    # --------------------------------------------------------
    # Second parameter value
    # --------------------------------------------------------

    λ1 =
        λ0 +
        direction * parameter_step

    λ1 =
        clamp(
            λ1,
            parameter.lower,
            parameter.upper
        )

    λ1 == λ0 &&
        error(
            "Cannot construct second continuation point."
        )


    # ========================================================
    # First converged state
    # ========================================================

    println()
    println("Initial continuation point:")
    println("  $(parameter.name) = $λ0")

    data0, system0 =
        solve_continuation_point(
            dataset,
            parameter,
            λ0
        )


    # ========================================================
    # Second converged state
    # ========================================================

    println()
    println("Second continuation point:")
    println("  $(parameter.name) = $λ1")

    data1, system1 =
        solve_continuation_point(
            dataset,
            parameter,
            λ1;
            restart=system0
        )


    # ========================================================
    # Extract continuation variables
    # ========================================================

    vars0 =
        get_dft_solution_variables(
            system0
        )

    vars1 =
        get_dft_solution_variables(
            system1
        )


    # Check compatibility
    length(vars0) == length(vars1) ||
        error(
            "Number of solution-variable blocks changed."
        )

    for (x0, x1) in zip(
        vars0,
        vars1
    )

        size(x0) == size(x1) ||
            error(
                "Solution-variable dimensions changed: " *
                "$(size(x0)) -> $(size(x1))"
            )

    end


    # ========================================================
    # Flatten augmented states
    # ========================================================

    n_fields =
        sum(
            count_total_entries,
            vars0
        )

    X0 =
        zeros(
            Float64,
            n_fields + 1
        )

    X1 =
        zeros(
            Float64,
            n_fields + 1
        )


    flatten_continuation_state!(
        X0,
        vars0,
        λ0
    )

    flatten_continuation_state!(
        X1,
        vars1,
        λ1
    )


    # ========================================================
    # Initial secant
    # ========================================================

    secant =
        X1 .- X0

    secant_norm =
        norm(secant)

    secant_norm > 0.0 ||
        error(
            "Initial continuation states are identical."
        )

    tangent =
        secant ./ secant_norm


    # Make tangent point in requested λ direction
    if sign(tangent[end]) != direction
        tangent .*= -1.0
    end


    # ========================================================
    # Diagnostics
    # ========================================================

    println()
    println("Continuation initialization complete:")
    println("  λ0          = $λ0")
    println("  λ1          = $λ1")
    println("  secant norm = $secant_norm")
    println("  tangent λ   = $(tangent[end])")
    println("  total size  = $(length(X1))")


    return (
        X0=X0,
        X1=X1,
        tangent=tangent,
        secant_norm=secant_norm,

        λ0=λ0,
        λ1=λ1,

        system0=system0,
        system1=system1,

        data0=data0,
        data1=data1
    )
end

function make_salt_parameter(
    dataset;
    cation_sequence="c",
    anion_sequence="a",
    lower=-5.0,
    upper=0.0
)

    getter = function(data)

        idx_c = findfirst(
            sp -> get(sp, "sequence", nothing) == cation_sequence,
            data["species"]
        )

        idx_a = findfirst(
            sp -> get(sp, "sequence", nothing) == anion_sequence,
            data["species"]
        )

        idx_c === nothing &&
            error("Could not find salt cation: $cation_sequence")

        idx_a === nothing &&
            error("Could not find salt anion: $anion_sequence")

        c_cation =
            data["species"][idx_c]["concentration"]

        c_anion =
            data["species"][idx_a]["concentration"]

        isapprox(
            c_cation,
            c_anion;
            rtol=1e-10,
            atol=1e-14
        ) || error(
            "Salt ion concentrations are inconsistent: " *
            "$cation_sequence = $c_cation, " *
            "$anion_sequence = $c_anion"
        )

        c_cation > 0.0 ||
            error(
                "Salt concentration must be positive " *
                "for log10 continuation."
            )

        return log10(c_cation)
    end


    setter! = function(data, λ)

        idx_c = findfirst(
            sp -> get(sp, "sequence", nothing) == cation_sequence,
            data["species"]
        )

        idx_a = findfirst(
            sp -> get(sp, "sequence", nothing) == anion_sequence,
            data["species"]
        )

        idx_c === nothing &&
            error("Could not find salt cation: $cation_sequence")

        idx_a === nothing &&
            error("Could not find salt anion: $anion_sequence")

        concentration =
            10.0^λ

        data["species"][idx_c]["concentration"] =
            concentration

        data["species"][idx_a]["concentration"] =
            concentration

        return nothing
    end


    return ContinuationParameter(
        :log10_salt,
        getter,
        setter!,
        lower,
        upper
    )
end


function predict_continuation_state(
    X0,
    X1;
    ds=nothing
)

    secant =
        X1 .- X0

    secant_norm =
        norm(secant)

    secant_norm > 0.0 ||
        error(
            "Cannot construct tangent from identical states."
        )

    tangent =
        secant ./ secant_norm

    if ds === nothing
        ds = secant_norm
    end

    X_pred =
        X1 .+
        ds .* tangent

    return (
        X_pred=X_pred,
        tangent=tangent,
        ds=ds
    )
end


function initialize_pac_guess(
    dataset,
    parameter::ContinuationParameter,
    X_pred
)

    λ_pred =
        X_pred[end]

    data =
        deepcopy(dataset)

    parameter.setter!(
        data,
        λ_pred
    )

    bulk_system =
        iLST(data)

    geometry =
        geometry_system(data)

    dft_system =
        setup_iDFT(
            data,
            bulk_system,
            geometry
        )

    solution_variables =
        get_dft_solution_variables(
            dft_system
        )

    field_vector =
        collect(
            X_pred[1:end-1]
        )

    apply_flat_solution!(
        solution_variables,
        field_vector
    )

    # Mutable one-element array so solver_function
    # can treat lambda as another unknown block.
    cont_var =
        [λ_pred]

    return (
        data=data,
        dft_system=dft_system,
        cont_var=cont_var
    )
end

function objective_pac(problem_data::Tuple)

    (
        current_system,
        base_dataset,
        parameter,
        cont_var,
        X_k,
        tangent,
        ds
    ) = problem_data

    # ----------------------------------------
    # Current continuation variable
    # ----------------------------------------

    λ = cont_var[1]

    # ----------------------------------------
    # Rebuild system at current λ
    # ----------------------------------------

    data =
        deepcopy(base_dataset)

    parameter.setter!(
        data,
        λ
    )

    bulk_system =
        iLST(data)

    geometry =
        geometry_system(data)

    new_system =
        setup_iDFT(
            data,
            bulk_system,
            geometry
        )

    # ----------------------------------------
    # Transfer CURRENT nonlinear iterate
    # ----------------------------------------

    copy_dft_solution!(
        new_system,
        current_system
    )

    # ----------------------------------------
    # One DFT fixed-point evaluation
    # ----------------------------------------

    updated_vars =
        objective_dft(
            new_system.bulk_system,
            new_system.geometry,
            new_system.fields,
            new_system.functionals,
            new_system.coulomb
        )

    # ----------------------------------------
    # Flatten updated DFT variables
    # ----------------------------------------

    n_fields =
        length(X_k) - 1

    X_out =
        zeros(
            Float64,
            n_fields
        )

    flatten_solution!(
        X_out,
        updated_vars
    )

    # ----------------------------------------
    # PAC equation
    # ----------------------------------------

    t_fields =
        tangent[1:end-1]

    t_lambda =
        tangent[end]

    abs(t_lambda) > 1e-12 ||
        error(
            "PAC tangent has nearly zero parameter component."
        )

    field_projection =
        dot(
            t_fields,
            X_out .- X_k[1:end-1]
        )

    updated_lambda =
        X_k[end] +
        (
            ds -
            field_projection
        ) /
        t_lambda

    return (
        updated_vars...,
        [updated_lambda]
    )
end

function solve_pac_step(
    dataset,
    parameter::ContinuationParameter,
    X0,
    X1;
    ds=nothing
)

    # ========================================
    # Predictor
    # ========================================

    pred =
        predict_continuation_state(
            X0,
            X1;
            ds=ds
        )

    X_pred =
        pred.X_pred

    tangent =
        pred.tangent

    ds =
        pred.ds

    println()
    println("PAC predictor:")
    println("  lambda current   = ", X1[end])
    println("  lambda predicted = ", X_pred[end])
    println("  ds               = ", ds)


    # ========================================
    # Build predicted system
    # ========================================

    guess =
        initialize_pac_guess(
            dataset,
            parameter,
            X_pred
        )

    dft_system =
        guess.dft_system

    cont_var =
        guess.cont_var


    # ========================================
    # Unknowns for Anderson
    # ========================================

    solution_variables =
        get_dft_solution_variables(
            dft_system
        )

    cont_solution =
        (
            solution_variables...,
            cont_var
        )


    # ========================================
    # Plain Tuple, because solver_function
    # requires problem_data::Tuple
    # ========================================

    problem_data = (
        dft_system,
        dataset,
        parameter,
        cont_var,
        X1,
        tangent,
        ds
    )


    # ========================================
    # Solve augmented PAC problem
    # ========================================

    solver_function(
        AndersonMixing(),
        problem_data,
        objective_pac,
        cont_solution,
        dft_system.numerics
    )


    # ========================================
    # Extract corrected solution
    # ========================================

    corrected_vars =
        get_dft_solution_variables(
            dft_system
        )

    X_new =
        zeros(
            Float64,
            length(X1)
        )

    flatten_continuation_state!(
        X_new,
        corrected_vars,
        cont_var[1]
    )

    println()
    println("PAC corrected point:")
    println("  lambda = ", X_new[end])

    # ========================================
    # Rebuild final physical system at the
    # corrected continuation parameter
    # ========================================

    λ_corrected =
        cont_var[1]

    final_data =
        deepcopy(dataset)

    parameter.setter!(
        final_data,
        λ_corrected
    )

    final_bulk_system =
        iLST(final_data)

    final_geometry =
        geometry_system(final_data)

    final_system =
        setup_iDFT(
            final_data,
            final_bulk_system,
            final_geometry
        )

    # ========================================================
    # Copy converged PAC fields
    # ========================================================

    copy_dft_solution!(
        final_system,
        dft_system
    )


    # ========================================================
    # IMPORTANT:
    # Reconstruct densities and derived spatial quantities
    # from the converged PAC fields
    # ========================================================

    update_dft_state!(
        final_system
    )

    corrected_vars =
    get_dft_solution_variables(
        final_system
    )

    X_new =
        zeros(
            Float64,
            length(X1)
        )

    flatten_continuation_state!(
        X_new,
        corrected_vars,
        λ_corrected
    )

    return (
        X=X_new,
        system=final_system,
        dataset=final_data,
        tangent=tangent,
        ds=ds
    )
end


function record_continuation_result!(
    tracker::ContinuationResults,
    dft_system;
    step,
    λ,
    pac_residual=NaN,
    step_norm=NaN,
    tangent_lambda=NaN
)

    # --------------------------------------------------------
    # Unique directory for this accepted point
    # --------------------------------------------------------

    folder_name =
        @sprintf(
            "step_%04d_lambda_%+.8f",
            step,
            λ
        )

    step_directory =
        joinpath(
            tracker.directory,
            folder_name
        )

    mkpath(step_directory)


    # --------------------------------------------------------
    # Run normal SoftDFT analysis/output in this directory
    # --------------------------------------------------------

    cd(step_directory) do

        call_analysis(
            dft_system
        )

    end


    # --------------------------------------------------------
    # Store only lightweight continuation metadata
    # --------------------------------------------------------

    push!(
        tracker.records,
        (
            step=step,
            lambda=λ,
            pac_residual=pac_residual,
            step_norm=step_norm,
            tangent_lambda=tangent_lambda,
            directory=step_directory
        )
    )

    return nothing
end




function initialize_continuation_results(
    parameter::ContinuationParameter;
    base_directory="continuation_results"
)

    directory =
        joinpath(
            base_directory,
            string(parameter.name)
        )

    mkpath(directory)

    return ContinuationResults(
        directory,
        Any[]
    )
end

function run_pac_continuation(
    dataset,
    parameter::ContinuationParameter,
    cont;
    nsteps=5,
    ds=cont.secant_norm,
    base_directory="continuation_results"
)

    # ========================================================
    # Only two full continuation states are retained
    # ========================================================

    X_prev =
        copy(cont.X0)

    X_curr =
        copy(cont.X1)


    # ========================================================
    # Results tracker
    # ========================================================

    tracker =
        initialize_continuation_results(
            parameter;
            base_directory=base_directory
        )


    println()
    println(
        "Continuation results directory:"
    )
    println(
        tracker.directory
    )


    # ========================================================
    # Store the two initial converged solutions
    # ========================================================

    record_continuation_result!(
        tracker,
        cont.system0;
        step=0,
        λ=cont.λ0
    )

    record_continuation_result!(
        tracker,
        cont.system1;
        step=1,
        λ=cont.λ1,
        step_norm=cont.secant_norm,
        tangent_lambda=cont.tangent[end]
    )


    # ========================================================
    # PAC continuation
    # ========================================================

    for step in 2:(nsteps + 1)

        pac =
            solve_pac_step(
                dataset,
                parameter,
                X_prev,
                X_curr;
                ds=ds
            )

        X_new =
            pac.X


        # ----------------------------------------------------
        # Diagnostics
        # ----------------------------------------------------

        pac_residual =
            dot(
                pac.tangent,
                X_new .- X_curr
            ) - pac.ds

        actual_step =
            norm(
                X_new .- X_curr
            )

        λ =
            X_new[end]


        println()
        println(
            "========================================"
        )
        println(
            "PAC step $step"
        )
        println(
            "========================================"
        )

        println(
            "lambda            = ",
            λ
        )

        println(
            "PAC residual      = ",
            pac_residual
        )

        println(
            "actual step norm  = ",
            actual_step
        )


        # ----------------------------------------------------
        # Analyze and write accepted point
        # ----------------------------------------------------

        record_continuation_result!(
            tracker,
            pac.system;
            step=step,
            λ=λ,
            pac_residual=pac_residual,
            step_norm=actual_step,
            tangent_lambda=pac.tangent[end]
        )


        # ----------------------------------------------------
        # Advance continuation history
        #
        # Full DFT systems from old points are NOT retained.
        # ----------------------------------------------------

        X_prev =
            X_curr

        X_curr =
            X_new
    end

    write_continuation_summary(
        tracker
    )

    return tracker
end


function write_continuation_summary(
    tracker::ContinuationResults
)

    filename =
        joinpath(
            tracker.directory,
            "continuation_summary.csv"
        )

    open(filename, "w") do io

        println(
            io,
            "step,lambda,pac_residual,step_norm,tangent_lambda,directory"
        )

        for record in tracker.records

            println(
                io,
                record.step, ",",
                record.lambda, ",",
                record.pac_residual, ",",
                record.step_norm, ",",
                record.tangent_lambda, ",",
                record.directory
            )

        end

    end

    return nothing
end


function update_dft_state!(
    dft_system
)

    @unpack bulk_system,
            geometry,
            fields = dft_system

    eval_spatial_density!(
        bulk_system,
        geometry,
        fields
    )

    update_spatial_structures!(
        bulk_system,
        geometry,
        fields
    )

    eval_rho_hat!(
        bulk_system,
        geometry,
        fields
    )

    return nothing
end