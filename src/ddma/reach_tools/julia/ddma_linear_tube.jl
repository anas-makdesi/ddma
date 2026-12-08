# ddma <-> JuliaReach: output tube of a linear system (ddma.reach_tools.tubes).
#
#   julia ddma_linear_tube.jl in.json out.json
#
# Request: row-major A (n x n), B (n x m), C (p x n); boxes x0lo/x0hi, ulo/uhi; horizon T;
# options delta (time step), sparse, cache. Solves x' = A x + B u, x(0) in X0, u(t) in U
# (time-varying) on [0, T] with LGG09 (support functions, Le Guernic and Girard 2010) whose
# template directions are the output rows +C_i and -C_i, and writes for every reach set its
# time interval and the bounds -rho(-C_i), rho(C_i): t0, t1 (K values), lo, hi (K x p,
# row-major), plus ok, msg, version, time.
import JSON
using ReachabilityAnalysis
const RA = ReachabilityAnalysis

function rowmajor(v, r, c)
    return permutedims(reshape(Float64.(v), c, r))
end

function tube(req)
    n, m, p = Int(req["n"]), Int(req["m"]), Int(req["p"])
    A = rowmajor(req["A"], n, n)
    B = rowmajor(req["B"], n, m)
    C = rowmajor(req["C"], p, n)
    X0 = Hyperrectangle(; low=Float64.(req["x0lo"]), high=Float64.(req["x0hi"]))
    U = Hyperrectangle(; low=Float64.(req["ulo"]), high=Float64.(req["uhi"]))
    o = req["options"]
    sys = ConstrainedLinearControlContinuousSystem(A, B, Universe(n), U)
    prob = IVP(sys, X0)
    dirs = CustomDirections([[Vector(C[i, :]) for i in 1:p]; [Vector(-C[i, :]) for i in 1:p]])
    alg = LGG09(; δ=Float64(o["delta"]), template=dirs, sparse=Bool(o["sparse"]),
                cache=Bool(o["cache"]))
    T = Float64(req["T"])
    t = @elapsed sol = solve(prob; T=T, alg=alg)
    fp = flowpipe(sol)
    K = length(fp)
    t0, t1 = zeros(K), zeros(K)
    lo, hi = zeros(K, p), zeros(K, p)
    # LGG09 keeps one matrix of support function values (directions x steps) and every
    # reach set refers to it; column k belongs to set k (checked against rho(d, R) for the
    # first and the last set below)
    M = Matrix(RA.support_function_matrix(first(fp)))
    size(M) == (2p, K) || error("support function matrix of size $(size(M)), expected ($(2p), $K)")
    for (k, R) in enumerate(fp)
        t0[k], t1[k] = RA.tstart(R), RA.tend(R)
        hi[k, :] = M[1:p, k]
        lo[k, :] = -M[(p + 1):(2p), k]
    end
    for k in unique([1, K])
        R = fp[k]
        for (i, d) in enumerate(dirs)
            r = ρ(d, R)
            isapprox(r, M[i, k]; rtol=1e-9, atol=1e-12) ||
                error("set $k: rho(d$i, R) = $r but the matrix holds $(M[i, k])")
        end
    end
    return Dict("ok" => true, "msg" => "", "t0" => t0, "t1" => t1,
                "lo" => vec(permutedims(lo)), "hi" => vec(permutedims(hi)), "time" => t)
end

function main(infile, outfile)
    version = string(pkgversion(ReachabilityAnalysis))
    answer = try
        tube(JSON.parsefile(infile))
    catch err
        Dict("ok" => false, "msg" => sprint(showerror, err))
    end
    answer["version"] = version
    open(outfile, "w") do io
        JSON.print(io, answer)
    end
end

main(ARGS[1], ARGS[2])
