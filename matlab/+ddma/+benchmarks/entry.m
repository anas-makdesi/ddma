function b = entry(id)
%ENTRY Benchmark entry ID as a struct (same fields as Python's ddma.benchmarks.get(id)).
%   b = ddma.benchmarks.entry('lorenz_tac')
%   Fields: id, catalogue_id, title, system, sets, noise, spec, tags, source, setup,
%   reported, status, notes. b.system.dynamics(X, U, W) evaluates the dynamics on a batch
%   (one row per sample); sets are structs with fields lo, hi (ddma.benchmarks.box) or, for
%   finite sets such as the modes of a switched system, a field points
%   (ddma.benchmarks.finite_set). Continuous-time entries (system.time = 'continuous')
%   give the vector field.
known = ddma.benchmarks.ids();
if ~any(strcmp(known, id))
    error('ddma:benchmarks:unknown', 'unknown benchmark ''%s''; known: %s', id, strjoin(known, ', '));
end
b = feval(['ddma.benchmarks.' id]);
end
