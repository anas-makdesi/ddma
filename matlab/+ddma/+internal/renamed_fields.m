function S = renamed_fields(S, kind)
%RENAMED_FIELDS Struct fields renamed to the notation table (roadmap M1.6, internal).
%   S = ddma.internal.renamed_fields(S, kind) for kind 'model' (maps from ddma.fit,
%   ddma.bd_fit, ddma.growth_map, ddma.msm_dynamics, and the per-output components
%   S.raw{i} of ddma.bd_fit) or 'monitor' (ddma.monitor). New names: w_lo, w_hi
%   (disturbance, before: d_lo, d_hi), J_lo, J_hi (Jacobian bounds, before: g_lo, g_hi),
%   R (data targets, before: Y; models only). ddma writes both names for at least one
%   release, so old code that reads S.d_lo keeps working. Reading a struct that has only
%   an old name, or whose old field was changed so that it differs from the new one, warns
%   ('ddma:deprecated'); with only the old name it is used, with both the new one wins.
%   On return both names hold the same value. Each old name warns once per session.
%   Writing an old field therefore has no effect (the new one wins): change values through
%   the new names. Python: ddma._deprecation.
if nargin < 2, kind = 'model'; end
switch kind
    case 'model'
        P = {'d_lo', 'w_lo'; 'd_hi', 'w_hi'; 'g_lo', 'J_lo'; 'g_hi', 'J_hi'; 'Y', 'R'};
    case 'monitor'
        P = {'d_lo', 'w_lo'; 'd_hi', 'w_hi'};
    otherwise
        error('ddma:renamed_fields', 'kind must be ''model'' or ''monitor''');
end
persistent warned
if isempty(warned) || (ischar(S) && strcmp(S, 'reset')), warned = struct(); end
if ~isstruct(S), return, end   % ('reset'): warn again (tests)
for k = 1:size(P, 1)
    old = P{k, 1}; new = P{k, 2};
    if ~isfield(S, old)
        continue
    end
    if ~isfield(S, new)
        if ~isfield(warned, old)
            warning('ddma:deprecated', ['struct field ''%s'' is deprecated, use ''%s'' ' ...
                '(Concepts page, notation table; roadmap M1.6)'], old, new);
            warned.(old) = true;
        end
        S.(new) = S.(old);
    elseif ~isequaln(S.(old), S.(new))
        if ~isfield(warned, [old '_differs'])
            warning('ddma:deprecated', ['struct fields ''%s'' (deprecated) and ''%s'' ' ...
                'differ; using ''%s'' (change values through the new name)'], old, new, new);
            warned.([old '_differs']) = true;
        end
    end
    S.(old) = S.(new);
end
end
