function out = kind_registry(action, arg)
%KIND_REGISTRY The relation-kind registry (internal): ('get', key), ('add', kind), ('all').
%   Built-in kinds are read once from relation_kinds.json, the table Python reads too.
persistent R
if isempty(R)
    here = fileparts(fileparts(mfilename('fullpath')));
    txt = fileread(fullfile(here, 'relation_kinds.json'));
    T = jsondecode(txt);
    K = T.kinds;
    R = struct();
    for k = 1:numel(K)
        if iscell(K), e = K{k}; else, e = K(k); end
        R.(e.key) = normalize(e);
    end
end
switch action
    case 'get'
        if ~isfield(R, arg)
            error('ddma:relation_kind', 'unknown relation kind ''%s''', arg);
        end
        out = R.(arg);
    case 'add'
        R.(arg.key) = normalize(arg);
        out = R.(arg.key);
    case 'all'
        out = R;
end
end

function e = normalize(e)
e.type = 'relation_kind';
for s = {'concrete', 'abstract'}
    if ~isfield(e.transfers, s{1}), e.transfers.(s{1}) = {}; end
    v = e.transfers.(s{1});
    if ischar(v), v = {v}; end
    if isempty(v), v = {}; end
    e.transfers.(s{1}) = reshape(cellstr(v), 1, []);
end
if ~isfield(e, 'stochastic'), e.stochastic = false; end
e.stochastic = logical(e.stochastic);
if ~isfield(e, 'partial'), e.partial = false; end
e.partial = logical(e.partial);
e.sources = as_cell(e.sources);
if ~isfield(e, 'results'), e.results = {}; end
e.results = ddma.internal.result_ids(e.results);
if isstruct(e.compose)
    e.compose.sources = as_cell(e.compose.sources);
    if ~isfield(e.compose, 'results'), e.compose.results = {}; end
    e.compose.results = ddma.internal.result_ids(e.compose.results);
end
end

function c = as_cell(s)
if iscell(s), c = reshape(s, 1, []); return, end
c = cell(1, numel(s));
for k = 1:numel(s), c{k} = s(k); end
end
