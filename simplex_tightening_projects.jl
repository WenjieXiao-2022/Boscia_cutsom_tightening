# Mini-Project: reduced-cost propagation in Boscia
# =======================================================
# Reference: Bajgiran, Cire, Rousseau (2017),
# "A First Look at Picking Dual Variables for Maximizing Reduced Cost Fixing".
#
# Project 1 (ProbabilitySimplexLMO):
#   minimize    f(x) = (1/2) * ||A*x - b||_2^2
#   subject to  sum(x) == k,  x[i] in {0, 1}.
#
# Project 2 (UnitSimplexLMO):
#   minimize    f(x) = (1/2) * ||A*x - b||_2^2
#   subject to  sum(x) <= k,  x[i] in {0, 1}.
#
# Both continuous relaxations have explicit caps 0 <= x[i] <= 1.
#
# Task: implement ONE of the two post_propagate_bounds_*! functions.
#
# All oracle management, objective/gradient evaluation, and callback plumbing
# are supplied. No JuMP, SCIP, or new LMO implementation is required.
#
# Algorithm: DICG + Secant, no lazification, no warm starts.
# This starter uses the original custom Boscia post-propagation hook, without
# changing branching or node-completion logic.
#
# Run with the environment containing your custom Boscia checkout:
#   julia --project=/path/to/your/environment simplex_tightening_projects.jl
# Check that pathof(Boscia) points to custom_tightenging_Boscia/src/Boscia.jl.
# The starter does not activate an environment or install/change packages.

using Boscia
using FrankWolfe
using LinearAlgebra
using Random
using Printf

struct SimplexInstance
    A::Matrix{Float64}
    b::Vector{Float64}
    k::Int
    sense::Symbol                 # :equality or :inequality
    start_solution::Vector{Float64}
end

"""
    make_instance(sense; n=12, m=8, k=4, seed=1, noise=0.1, planted_count=k)

Generate a reproducible binary least-squares instance and a feasible initial
solution. `sense` is :equality (exactly k) or :inequality (at most k).
For inequality experiments, vary planted_count between k and a smaller value
to explore different budget regimes. This does not guarantee that the continuous
relaxation's budget is active/inactive: check its solution and dual conditions.
The planted solution is a starting incumbent, not a certified optimum.
"""
function make_instance(sense::Symbol; n=12, m=8, k=4, seed=1,
                       noise=0.1, planted_count=k)
    sense in (:equality, :inequality) || throw(ArgumentError("Invalid sense."))
    n > 0 && m > 0 || throw(ArgumentError("n and m must be positive."))
    1 <= k < n || throw(ArgumentError("Choose an integer budget 1 <= k < n."))
    0 <= planted_count <= k || throw(ArgumentError("Invalid planted_count."))
    sense == :equality && planted_count != k &&
        throw(ArgumentError("The equality problem needs planted_count == k."))
    noise >= 0 || throw(ArgumentError("noise must be nonnegative."))
    rng = MersenneTwister(seed)
    A = randn(rng, m, n) / sqrt(m)
    x_start = zeros(n)
    x_start[randperm(rng, n)[1:planted_count]] .= 1.0
    b = A * x_start + noise * randn(rng, m)
    return SimplexInstance(A, b, k, sense, x_start)
end

"""Objective and in-place gradient required by Boscia.solve."""
function objective_functions(instance::SimplexInstance)
    A, b = instance.A, instance.b
    f(x) = sum(abs2, A * x - b) / 2
    function grad!(storage, x)
        mul!(storage, transpose(A), A * x - b)
        return storage
    end
    return f, grad!
end

"""Use an existing Boscia-managed simplex oracle; all variables are integer."""
function build_lmo(instance::SimplexInstance)
    n = size(instance.A, 2)
    simplex = instance.sense == :equality ?
        FrankWolfe.ProbabilitySimplexLMO(Float64(instance.k)) :
        FrankWolfe.UnitSimplexLMO(Float64(instance.k))
    return Boscia.ManagedLMO(simplex, zeros(n), ones(n), collect(1:n), n)
end

# These are effective bounds, combining original bounds, global tightenings,
# and bounds inherited from the current node. No separate fixed-variable list
# is necessary: lower[i] == upper[i] identifies a fixed variable and its value.
function current_bounds(tree)
    original = tree.root.problem.integer_variable_bounds
    global_bounds = tree.root.global_tightenings
    return original, global_bounds
end

function effective_bounds(tree, node, n)
    original, global_bounds = current_bounds(tree)
    lower = [max(get(original.lower_bounds, i, 0.0),
                 get(global_bounds.lower_bounds, i, 0.0),
                 get(node.local_bounds.lower_bounds, i, 0.0)) for i in 1:n]
    upper = [min(get(original.upper_bounds, i, 1.0),
                 get(global_bounds.upper_bounds, i, 1.0),
                 get(node.local_bounds.upper_bounds, i, 1.0)) for i in 1:n]
    return lower, upper
end

"""
    post_propagate_bounds_equality!(data)

STUDENT 1 IMPLEMENTATION: exactly k binary selections.

Inputs in `data`:
  lower, upper       Mutable effective bound vectors; edit ONLY these fields.
  gradient           c = gradient of f at the current FW iterate.
  x                  Copy of the current FW iterate; read only.
  budget             k in sum(x) == k (includes variables already fixed to 1).
  sense              :equality.
  incumbent          Current global feasible objective U; can be Inf.
  objective_value    f(x).
  tangent_constant   f(x) - dot(c, x).
  lmo_value          min dot(c, z) over the CURRENT node relaxation.
  fw_lower_bound     tangent_constant + lmo_value.
  node_lower_bound   Boscia's supplied node lower bound, for reference.
  safety_tolerance   Conservative absolute margin for fixing comparisons.

Return nothing. The wrapper writes changed bounds into node.local_bounds.
There is no need to access Boscia's tree, change the LMO, or track old fixings.

Tasks:
  1. Derive a dual of the bounded equality-simplex LMO.
  2. Obtain reduced-cost certificates and implement valid binary fixings.
  3. Search alternative optimal dual prices to maximize the number of NEW
     certified fixings for this gradient, incumbent, and node region.
  4. Compare a default optimal price against the selected price.

Use the FW linearization bound with its matching dual certificate. Do not
automatically add reduced costs to a stronger, unrelated node lower bound.
Account for current bounds when finding optimal dual prices. If U is Inf,
incumbent-based reduced-cost tests cannot fix variables.
Use a conservative margin, e.g. conditional_bound > U + safety_tolerance.
"""
function post_propagate_bounds_equality!(data)
    # TODO: student 1. An unchanged pair of bound vectors is a valid no-op.
    return nothing
end

"""
    post_propagate_bounds_inequality!(data)

STUDENT 2 IMPLEMENTATION: at most k binary selections.

The interface is identical to post_propagate_bounds_equality!, except that
data.sense == :inequality and the budget constraint is sum(x) <= k.

Derive the appropriate dual multiplier sign and complementary-slackness
conditions. Handle both active and inactive budgets. Implement ordinary
reduced-cost fixing, then select among optimal prices to maximize NEW fixings.
An optimal multiplier need not have useful selection freedom at every node.
Only edit data.lower and data.upper, and return nothing.
"""
function post_propagate_bounds_inequality!(data)
    # TODO: student 2.
    return nothing
end

default_rule(sense) = sense == :equality ?
    post_propagate_bounds_equality! : post_propagate_bounds_inequality!

Base.@kwdef mutable struct PropagationStats
    calls::Int = 0
    new_fixings::Int = 0          # Sum of fixing events across visited nodes.
    seconds::Float64 = 0.0       # Includes context preparation and extra LMO call.
end

# Boscia's actual hook signature is (tree, node, x, lower_bound).
# This adapter gives students a simpler, documented interface of plain arrays
# and scalar values. It adds one exact LMO call per callback to obtain a matching
# linearization bound, without relying on the node bound's provenance.
function make_post_propagate_bounds(instance, rule!, stats; safety_tolerance=1e-8)
    n = size(instance.A, 2)
    return function post_propagate_bounds(tree, node, x, lower_bound)
        started = time_ns()
        stats.calls += 1
        lower, upper = effective_bounds(tree, node, n)
        old_lower, old_upper = copy(lower), copy(upper)
        c = similar(x)
        tree.root.problem.g(c, x)
        f_x = tree.root.problem.f(x)
        v = Boscia.compute_extreme_point(tree.root.problem.tlmo, c)
        tangent_constant = f_x - dot(c, x)
        lmo_value = dot(c, v)
        data = (
            lower=lower, upper=upper, gradient=c, x=copy(x),
            budget=instance.k, sense=instance.sense,
            incumbent=tree.incumbent, objective_value=f_x,
            tangent_constant=tangent_constant, lmo_value=lmo_value,
            fw_lower_bound=tangent_constant + lmo_value,
            node_lower_bound=lower_bound, safety_tolerance=safety_tolerance,
        )
        rule!(data)
        # Validate all proposals before changing the node. This checks the API
        # contract; students must prove mathematical validity of their fixings.
        for i in 1:n
            lower[i] in (0.0, 1.0) && upper[i] in (0.0, 1.0) ||
                throw(ArgumentError("Bounds must remain binary (index $i)."))
            old_lower[i] <= lower[i] <= upper[i] <= old_upper[i] ||
                throw(ArgumentError("Only consistent bound tightenings are accepted (index $i)."))
        end
        for i in 1:n
            if lower[i] > old_lower[i]
                node.local_bounds[i, :greaterthan] = lower[i]
            end
            if upper[i] < old_upper[i]
                node.local_bounds[i, :lessthan] = upper[i]
            end
            if old_lower[i] < old_upper[i] && lower[i] == upper[i]
                stats.new_fixings += 1
            end
        end
        stats.seconds += (time_ns() - started) / 1e9
        return nothing
    end
end

"""
    run_project(instance; propagation_rule! = default_rule(instance.sense), ...)

Run the selected project. Set propagation_rule! = nothing for the baseline
without the custom callback. The default student functions are currently no-ops.
Use a fresh LMO and settings for every run, since Boscia mutates oracle bounds.
"""
function run_project(instance::SimplexInstance;
                     propagation_rule! = default_rule(instance.sense),
                     time_limit=60.0, max_fw_iter=5000, verbose=false)
    f, grad! = objective_functions(instance)
    lmo = build_lmo(instance)
    stats = PropagationStats()
    settings = Boscia.create_default_settings()
    haskey(settings.tightening, :post_propagate_bounds) || error(
        "Load the custom Boscia checkout containing post_propagate_bounds. Loaded: $(pathof(Boscia))",
    )
    settings.frank_wolfe[:variant] = Boscia.DecompositionInvariantConditionalGradient(
        use_warm_start=false, use_strong_warm_start=false, use_strong_lazy=false,
    )
    settings.frank_wolfe[:line_search] = FrankWolfe.Secant()
    settings.frank_wolfe[:lazy] = false
    settings.frank_wolfe[:max_fw_iter] = max_fw_iter
    settings.branch_and_bound[:start_solution] = copy(instance.start_solution)
    settings.branch_and_bound[:time_limit] = time_limit
    settings.branch_and_bound[:verbose] = verbose
    settings.tolerances[:fw_epsilon] = 1e-7
    settings.tolerances[:min_node_fw_epsilon] = 1e-8
    settings.tolerances[:dual_gap] = 1e-6
    settings.tolerances[:rel_dual_gap] = 0.0
    # Isolate the students' contribution from Boscia's existing tightenings.
    settings.tightening[:dual_tightening] = false
    settings.tightening[:global_dual_tightening] = false
    settings.tightening[:propagate_bounds] = nothing
    settings.tightening[:custom_tightening] = nothing
    settings.postprocessing[:use_postsolve] = false  # All variables are binary.
    if propagation_rule! !== nothing
        settings.tightening[:post_propagate_bounds] = make_post_propagate_bounds(
            instance, propagation_rule!, stats,
        )
    end
    x, _, result = Boscia.solve(f, grad!, lmo; settings=settings)
    return (; x, result, stats, instance)
end

function run_demo()
    println("Boscia source: ", pathof(Boscia))
    println("Student callbacks are templates; initially they perform no fixings.")
    for sense in (:equality, :inequality)
        instance = make_instance(sense)
        output = run_project(instance)
        @printf("\n%s: objective=%.8g, nodes=%d, callback calls=%d, fixing events=%d\n",
                string(sense), output.result[:primal_objective],
                output.result[:number_nodes], output.stats.calls,
                output.stats.new_fixings)
        println("Status: ", output.result[:status])
        println("x = ", output.x)
    end
end

# Interactive examples:
#   include("simplex_tightening_projects.jl")
#   p = make_instance(:equality; n=16, k=5, seed=10)
#   baseline = run_project(p; propagation_rule! = nothing)
#   student  = run_project(p)  # Uses post_propagate_bounds_equality!.
#
#   q = make_instance(:inequality; n=16, k=5, seed=10, planted_count=2)
#   output = run_project(q)   # Uses post_propagate_bounds_inequality!.
#
# Benchmark with a short untimed warm-up first; compare identical instances and
# seeds. Report objective correctness, fixing events, nodes, total runtime, and
# propagation overhead. The extra LMO/context cost is part of the overhead.
if abspath(PROGRAM_FILE) == @__FILE__
    run_demo()
end
