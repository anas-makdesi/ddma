# ddma <-> IntervalMDP.jl bridge (ddma.tools.probabilistic.intervalmdp).
#
# One JSON request per line on stdin, one JSON answer per line on stdout (ddma skips lines
# that do not start with "{"); logs go to stderr. Requests:
#   {"cmd": "solve", "dir": ..., "states": n, "actions": m, "transitions": nnz,
#    "property": "reachability" | "reach-avoid" | "safety", "reach": [...], "avoid": [...],
#    "horizon": K or null, "eps": e, "max_iterations": N,
#    "satisfaction": "pessimistic" | "optimistic", "objective": "maximize" | "minimize",
#    "strategy": true | false}
#   {"cmd": "quit"}
# The directory holds the bounds as raw little-endian arrays, one column per state and action
# (state by state, the m actions of a state together), numbered from 0: colptr.bin and
# rowval.bin (Int64), lower.bin and upper.bin (Float64). The answers are written next to
# them: value.bin and, with "strategy", strategy.bin (Int64 actions from 0; states times 1,
# or times K for a finite horizon, first step first) and strategy_value.bin (the value
# IntervalMDP.jl computes when that strategy is fixed; missing when that iteration did not
# end within "max_iterations").
import JSON
using IntervalMDP, SparseArrays

function read_array(dir, name, T, n)
    path = joinpath(dir, name)
    filesize(path) == n * sizeof(T) || error("$name does not hold $n numbers")
    return ltoh.(read!(path, Vector{T}(undef, n)))
end

write_array(dir, name, a) = open(io -> write(io, htol.(a)), joinpath(dir, name), "w")

function property(req)
    kind = req["property"]
    reach = Int[s + 1 for s in req["reach"]]
    avoid = Int[s + 1 for s in req["avoid"]]
    K = req["horizon"]
    if K === nothing
        eps = Float64(req["eps"])
        kind == "reachability" && return InfiniteTimeReachability(reach, eps)
        kind == "reach-avoid" && return InfiniteTimeReachAvoid(reach, avoid, eps)
        kind == "safety" && return InfiniteTimeSafety(avoid, eps)
    else
        kind == "reachability" && return FiniteTimeReachability(reach, Int(K))
        kind == "reach-avoid" && return FiniteTimeReachAvoid(reach, avoid, Int(K))
        kind == "safety" && return FiniteTimeSafety(avoid, Int(K))
    end
    error("unknown property $kind")
end

# The bounds as sparse columns; a function of its own, so the raw arrays can be freed.
function ambiguity_sets(dir, n, columns, nnz)
    colptr = Int32.(read_array(dir, "colptr.bin", Int64, columns + 1) .+ 1)
    rowval = Int32.(read_array(dir, "rowval.bin", Int64, nnz) .+ 1)
    lower = read_array(dir, "lower.bin", Float64, nnz)
    upper = read_array(dir, "upper.bin", Float64, nnz)
    return IntervalAmbiguitySets(;
        lower = SparseMatrixCSC(n, columns, colptr, rowval, lower),
        upper = SparseMatrixCSC(n, columns, copy(colptr), copy(rowval), upper),
    )
end

actions(s::StationaryStrategy) = Int64[a[1] - 1 for a in s.strategy]
actions(s::TimeVaryingStrategy) = Int64[a[1] - 1 for step in s.strategy for a in step]

struct NoConvergence <: Exception
    limit::Int
end
Base.showerror(io::IO, e::NoConvergence) =
    print(io, "no convergence within $(e.limit) iterations")

function solve_request(req)
    dir = String(req["dir"])
    n, m = Int(req["states"]), Int(req["actions"])
    mdp = IntervalMarkovDecisionProcess(
        ambiguity_sets(dir, n, n * m, Int(req["transitions"])),
        m,
    )
    spec = Specification(
        property(req),
        req["satisfaction"] == "pessimistic" ? Pessimistic : Optimistic,
        req["objective"] == "maximize" ? Maximize : Minimize,
    )
    limit = Int(req["max_iterations"])
    stop = (V, k) -> k > limit && throw(NoConvergence(limit))
    synthesis = Bool(req["strategy"])
    problem = synthesis ? ControlSynthesisProblem(mdp, spec) : VerificationProblem(mdp, spec)
    seconds = @elapsed solution = solve(problem; callback = stop)
    write_array(dir, "value.bin", Float64.(value_function(solution)))
    if synthesis
        chosen = strategy(solution)
        write_array(dir, "strategy.bin", actions(chosen))
        try
            fixed = solve(VerificationProblem(mdp, spec, chosen); callback = stop)
            write_array(dir, "strategy_value.bin", Float64.(value_function(fixed)))
        catch err
            err isa NoConvergence || rethrow()
        end
    end
    return Dict(
        "iterations" => num_iterations(solution),
        "residual" => maximum(abs, residual(solution)),
        "seconds" => seconds,
    )
end

function main()
    reply(answer) = (println(stdout, JSON.json(answer)); flush(stdout))
    reply(Dict("version" => string(pkgversion(IntervalMDP)), "julia" => string(VERSION)))
    for line in eachline(stdin)
        isempty(strip(line)) && continue
        req = JSON.parse(line)
        req["cmd"] == "quit" && break
        reply(try
            solve_request(req)
        catch err
            Dict("error" => sprint(showerror, err))
        end)
    end
end

main()
