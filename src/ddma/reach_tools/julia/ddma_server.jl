# ddma <-> JuliaReach bridge (ddma.reach_tools.JuliaReachOracle).
#
# One JSON request per line on stdin, one JSON answer per line on stdout; every log goes to
# stderr. Requests:
#   {"cmd": "define", "name": ..., "code": ..., "dim": N, "taylorize": true}
#   {"cmd": "boxes", "name": ..., "n": n, "tau": tau, "lo": [[...]], "hi": [[...]],
#    "options": {"orderT": .., "orderQ": .., "abstol": .., "maxsteps": .., "adaptive": ..}}
#   {"cmd": "quit"}
# For each row, TMJets (Taylor models, ReachabilityAnalysis.jl) solves z' = f(z) from the box
# [lo, hi] (state, input and disturbance stacked; the last two have derivative zero) over
# [0, tau], and the answer is the box of the first n components of the Taylor model at the
# time point tau (overapproximate with Δt = [tau, tau]).
import JSON
using ReachabilityAnalysis
const RA = ReachabilityAnalysis

const FIELDS = Dict{String,Tuple{Any,Int,Bool}}()

# Collects the warnings logged while one problem is solved. TaylorModels.jl logs a warning
# and still commits the step when it cannot validate it ("It cannot prove existence and
# unicity of the solution", "Minimum absolute tolerance reached"), and a step limit is also
# only a warning, so ANY warning makes ddma reject the row (no claim for that cell).
import Base.CoreLogging as CL
struct WarnCatcher <: CL.AbstractLogger
    msgs::Vector{String}
end
CL.min_enabled_level(::WarnCatcher) = CL.Warn
CL.shouldlog(::WarnCatcher, args...) = true
CL.catch_exceptions(::WarnCatcher) = false
function CL.handle_message(l::WarnCatcher, level, msg, _module, group, id, file, line; kw...)
    level >= CL.Warn && push!(l.msgs, string(msg))
    return nothing
end

function define(req)
    name = String(req["name"])
    if !haskey(FIELDS, name)
        code = String(req["code"])
        taylorized = false
        if get(req, "taylorize", true)
            try
                Core.eval(Main, Meta.parse("@taylorize " * code))
                taylorized = true
            catch err
                @warn "@taylorize failed; using the plain function" exception = err
                Core.eval(Main, Meta.parse(code))
            end
        else
            Core.eval(Main, Meta.parse(code))
        end
        FIELDS[name] = (getfield(Main, Symbol(name)), Int(req["dim"]), taylorized)
    end
    return Dict("ok" => true, "taylorized" => FIELDS[name][3])
end

function one_box(sys, lo, hi, n, tau, alg)
    X0 = Hyperrectangle(; low=lo, high=hi)
    catcher = WarnCatcher(String[])
    sol = CL.with_logger(catcher) do
        Base.invokelatest(solve, IVP(sys, X0); T=tau, alg=alg)
    end
    isempty(catcher.msgs) || error("TMJets warned (step not validated?): " * first(catcher.msgs))
    R = sol[end]
    te = RA.tend(R)
    abs(te - tau) <= 1e-9 * max(1.0, tau) || error("the flowpipe ends at $te, not at $tau")
    # a ReachSet holding the Hyperrectangle of the Taylor model at the time point te
    B = RA.set(overapproximate(R, Hyperrectangle; Δt=RA.TimeInterval(te, te)))
    return collect(low(B))[1:n], collect(high(B))[1:n]
end

function boxes(req)
    f, N, _ = FIELDS[String(req["name"])]
    n = Int(req["n"])
    tau = Float64(req["tau"])
    o = req["options"]
    alg = TMJets(; orderT=Int(o["orderT"]), orderQ=Int(o["orderQ"]),
                 abstol=Float64(o["abstol"]), maxsteps=Int(o["maxsteps"]),
                 adaptive=Bool(o["adaptive"]))
    sys = BlackBoxContinuousSystem(f, N)
    lo, hi = req["lo"], req["hi"]
    K = length(lo)
    ylo = [zeros(n) for _ in 1:K]
    yhi = [zeros(n) for _ in 1:K]
    ok = fill(true, K)
    errors = String[]
    for k in 1:K
        try
            ylo[k], yhi[k] = one_box(sys, Float64.(lo[k]), Float64.(hi[k]), n, tau, alg)
            all(isfinite, ylo[k]) && all(isfinite, yhi[k]) || error("non-finite box")
        catch err
            ok[k] = false
            ylo[k], yhi[k] = zeros(n), zeros(n)
            length(errors) < 5 && push!(errors, sprint(showerror, err))
        end
    end
    return Dict("lo" => ylo, "hi" => yhi, "ok" => ok, "errors" => errors)
end

function main()
    version = string(pkgversion(ReachabilityAnalysis))
    println(JSON.json(Dict("ready" => true, "version" => version, "julia" => string(VERSION))))
    flush(stdout)
    for line in eachline(stdin)
        isempty(strip(line)) && continue
        req = nothing
        answer = try
            req = JSON.parse(line)
            cmd = req["cmd"]
            cmd == "quit" && break
            cmd == "define" ? define(req) :
            cmd == "boxes" ? boxes(req) : error("unknown command $cmd")
        catch err
            Dict("error" => sprint(showerror, err))
        end
        println(JSON.json(answer))
        flush(stdout)
    end
end

main()
