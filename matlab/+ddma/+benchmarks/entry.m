function b = entry(id)
%ENTRY Benchmark entry ID as a struct (same fields as Python's ddma.benchmarks.get(id)).
%   b = ddma.benchmarks.entry('lorenz_tac')
%   Fields: id, catalogue_id, title, system, sets, noise, spec, tags, source, setup,
%   reported, status, notes. Since roadmap M1.5 b.system is a core struct:
%   ddma.discrete_time_system (b.system.step(X, U, W), one row per sample), ddma.linear_system,
%   ddma.continuous_time_system (b.system.rhs(X, U, W), the vector field; the source's
%   sampling period in b.setup.tau) or, for a static map, ddma.set_valued_map
%   (b.system.evaluate(Z, W)). b.sets.X, b.sets.U (b.sets.Z for a map) are the system's
%   sets; sets are ddma.box structs or, for finite sets such as the modes of a switched
%   system, ddma.finite_set structs. b.noise is ddma.benchmarks.noise_view of the system.
%   b.sets.X0 (not for a static map) is the system's initial set: the one the source states,
%   or X where it states none (b.setup.X0_source says where the source states it). Only
%   entry(id) adds b.sets.X0: call it rather than an entry's constructor.
known = ddma.benchmarks.ids();
if ~any(strcmp(known, id))
    error('ddma:benchmarks:unknown', 'unknown benchmark ''%s''; known: %s', id, strjoin(known, ', '));
end
b = feval(['ddma.benchmarks.' id]);
if isfield(b.system, 'initial')
    if isfield(b.sets, 'X0') && ~isequal(b.sets.X0, b.system.initial)
        error('ddma:benchmarks:X0', 'sets.X0 of ''%s'' differs from the system''s initial set', id);
    end
    b.sets.X0 = b.system.initial;
end
end
