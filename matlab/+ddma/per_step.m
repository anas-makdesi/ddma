function p = per_step(values)
%PER_STEP Precision value per step k = 0, ..., N (a cell array: scalars, vectors or
%   ddma.deviation_range structs, all of one kind). Python ddma.core.PerStep. Read at a step
%   by the output match 'at_step'; Python only: systems with a step counter
%   (ddma.core.with_step_counter).
if ~iscell(values) || isempty(values)
    error('ddma:precision', 'a per-step precision needs a non-empty cell array of values');
end
isr = cellfun(@(v) isstruct(v) && strcmp(v.type, 'error_range'), values);
nv = cellfun(@(v) ~isstruct(v) && ~isscalar(v), values);
if (any(isr) && ~all(isr)) || (any(nv) && ~all(nv | isr))
    error('ddma:precision', 'all steps must have the same kind of value');
end
for k = 1:numel(values)
    v = values{k};
    if isstruct(v)
        if ~strcmp(v.type, 'error_range')
            error('ddma:precision', 'a per-step value cannot contain per-step values');
        end
    elseif any(v(:) < 0) || any(~isfinite(v(:)))
        error('ddma:precision', 'epsilon must be finite and non-negative');
    end
end
sz = cellfun(@(v) size_of(v), values);
if any(sz ~= sz(1)), error('ddma:precision', 'all steps must have one output size'); end
p = struct('type', 'per_step', 'values', {values}, 'horizon', numel(values) - 1);
end

function n = size_of(v)
if isstruct(v), n = numel(v.lo); else, n = numel(v); end
end
