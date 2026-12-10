using BlockSQP2, BlockSQP2.NLPlayouts
using ForwardDiff, Optimization
using SparseArrays

# At t = 12 the first two populations carry over and a third enters at 0.5.
# Integrating the running cost separately on each interval is equivalent to
# carrying an accumulated cost state through the transition.
function lotka_multistage_rhs(state, control)
    prey, predator = state
    fishing = control[1]
    dx = prey * (1 - predator - 0.4fishing)
    dy = predator * (-1 + prey - 0.2fishing)
    length(state) == 2 && return [dx, dy]
    third = state[3]
    return [dx, dy, third * (predator - third - 0.3fishing)]
end

lotka_multistage_cost(state) = sum(x -> abs2(x - 1), state)
lotka_multistage_transition(state) = [state[1], state[2], oftype(state[1], 0.5)]

function lotka_multistage_interval(state, control, step, substeps)
    cost = zero(eltype(state))
    for _ in 1:substeps
        k1 = lotka_multistage_rhs(state, control)
        midpoint1 = state + step / 2 * k1
        k2 = lotka_multistage_rhs(midpoint1, control)
        midpoint2 = state + step / 2 * k2
        k3 = lotka_multistage_rhs(midpoint2, control)
        endpoint = state + step * k3
        k4 = lotka_multistage_rhs(endpoint, control)
        cost += step / 6 * (
            lotka_multistage_cost(state) + 2lotka_multistage_cost(midpoint1) +
                2lotka_multistage_cost(midpoint2) + lotka_multistage_cost(endpoint)
        )
        state += step / 6 * (k1 + 2k2 + 2k3 + k4)
    end
    return state, cost
end

function lotka_multistage_problem(; intervals = 20, substeps = 6)
    @assert intervals >= 2 && substeps >= 1
    matchings = BlockDescriptor{nlpMultiStageMatchings}(tag = :matchings)
    system = BlockDescriptor{nlpMultiStage}(tag = :fishery, matchings = matchings)
    transition = BlockDescriptor{nlpMultiStageMatching}(parent = matchings, tag = :introduce_species)
    stages, rows = PreTupleBD[], PreTupleBD[]
    states, controls = BlockDescriptor[], BlockDescriptor[]
    for (stage, populations) in enumerate((2, 3))
        continuity = BlockDescriptor{nlpMatchings}(parent = matchings, tag = Symbol(:continuity_, stage))
        shooting = BlockDescriptor{nlpShootingStages}(parent = system, tag = Symbol(:stage_, stage), matchings = continuity)
        hessians, boundary_rows = PreTupleBD[], PreTupleBD[]
        for interval in 1:intervals
            suffix = Symbol(stage, :_, interval)
            hessian = BlockDescriptor{nlpHess}(parent = shooting, tag = Symbol(:h_, suffix))
            control = BlockDescriptor{nlpFree}(parent = hessian, tag = Symbol(:fishing_, suffix))
            children = PreTupleBD[]
            if stage > 1 || interval > 1
                state = BlockDescriptor{nlpDependent}(parent = hessian, tag = Symbol(:state_, suffix))
                push!(children, (state, populations))
                push!(states, state)
            end
            push!(children, (control, 1))
            push!(controls, control)
            push!(hessians, (hessian, children))
            if interval > 1
                boundary = BlockDescriptor{nlpMatching}(parent = continuity, tag = Symbol(:boundary_, suffix))
                push!(boundary_rows, (boundary, populations))
            end
        end
        push!(stages, (shooting, hessians))
        stage == 2 && push!(rows, (transition, populations))
        push!(rows, (continuity, boundary_rows))
    end

    layout = NLPlayout(
        Layout(to_UR(PreTupleBD[(system, stages)])),
        Layout(to_UR(PreTupleBD[(matchings, rows)]))
    )
    state_indices = vcat([1:0], [subrange(state, layout.vLayout) for state in states])
    control_indices = [subrange(control, layout.vLayout) for control in controls]
    constraint_indices = [subrange(block, layout.cLayout) for block in simple_blocks(layout.cLayout)]
    step = 12 / (intervals * substeps)
    advance(state, control) = lotka_multistage_interval(state, control, step, substeps)
    initial_state = [0.5, 0.7]
    function objective(x, _)
        return sum(eachindex(control_indices)) do i
            state = i == 1 ? initial_state : x[state_indices[i]]
            return last(advance(state, x[control_indices[i]]))
        end
    end
    function shooting_constraints!(res, x, _)
        for i in eachindex(constraint_indices)
            state = i == 1 ? initial_state : x[state_indices[i]]
            endpoint, _ = advance(state, x[control_indices[i]])
            incoming = i == intervals ? lotka_multistage_transition(endpoint) : endpoint
            res[constraint_indices[i]] .= x[state_indices[i + 1]] .- incoming
        end
        return nothing
    end

    nvar = axlength(layout.vLayout.ax)
    ncon = axlength(layout.cLayout.ax)
    x0 = zeros(nvar)
    upper = fill(Inf, nvar)
    state = initial_state
    for i in eachindex(control_indices)
        i > 1 && (x0[state_indices[i]] .= state)
        upper[control_indices[i]] .= 1
        state, _ = advance(state, x0[control_indices[i]])
        i == intervals && (state = lotka_multistage_transition(state))
    end
    jac_rows, jac_columns = Int[], Int[]
    for (i, rows) in enumerate(constraint_indices)
        previous_columns = vcat(state_indices[i], control_indices[i])
        for column in previous_columns
            append!(jac_rows, rows)
            append!(jac_columns, fill(column, length(rows)))
        end
        append!(jac_rows, rows)
        append!(jac_columns, state_indices[i + 1])
    end
    prototype = spzeros(Float64, jac_rows, jac_columns, ncon, nvar)
    f = OptimizationFunction(
        objective, AutoForwardDiff(); cons = shooting_constraints!,
        cons_jac_prototype = prototype
    )
    problem = OptimizationProblem(f, x0; lb = zeros(nvar), ub = upper, lcons = zeros(ncon), ucons = zeros(ncon))
    return (; problem, layout, transition, control_indices)
end

function solve_lotka_multistage(model; sparse = false, kwargs...)
    options = BlockSQP2.Options(; sparse, print_level = 0)
    return solve(
        model.problem, BlockSQP2.Optimizer();
        blockIdx = hessBlockIndexZeroBased(model.layout), options, maxiters = 200, kwargs...
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    model = lotka_multistage_problem()
    solution = solve_lotka_multistage(
        model; sparse = true, layout = model.layout,
        condenser = BlockSQP2.Condenser(model.layout)
    )
    println("Return code = ", solution.retcode, ", objective = ", solution.objective)
end
