function b = entry(id)
%ENTRY Benchmark entry ID as a struct (same fields as Python's ddma.benchmarks.get(id)).
%   b = ddma.benchmarks.entry('lorenz_tac')
%   Fields: id, catalogue_id, title, system, sets, noise, spec, tags, source, setup,
%   reported, status, notes. b.system.dynamics(X, U, W) evaluates the dynamics on a batch
%   (one row per sample); sets are structs with fields lo, hi (see ddma.benchmarks.box).
known = ddma.benchmarks.ids();
if ~any(strcmp(known, id))
    error('ddma:benchmarks:unknown', 'unknown benchmark ''%s''; known: %s', id, strjoin(known, ', '));
end
b = feval(['ddma.benchmarks.' id]);
end
