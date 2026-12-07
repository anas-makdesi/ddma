function A = hoa_read(source)
%HOA_READ Read one automaton in the HOA v1 format (babiak2015hanoi; roadmap MS.1).
%   A = ddma.hoa_read(source): source is the text of the automaton (it starts with 'HOA:')
%   or the name of a file.
%   Reads the whole grammar of the format document (https://adl.github.io/hoaf/): nested
%   comments, aliases, implicit, state and transition labels, state and transition
%   acceptance, universal branching. As in the format, acceptance is transition based: a
%   state's acceptance sets and label move to its outgoing edges. Struct fields:
%     n_states          number of states
%     initial           cell array of initial states (row vectors; several = conjunction)
%     aps               cell row of proposition names, in file order
%     n_sets            number of acceptance sets
%     acceptance        the condition as text, e.g. 'Fin(0) & Inf(1)' (canonical spacing)
%     acceptance_tree   the condition as a tree (fields op, set, negated, args)
%     acceptance_kind   'all', 'none', 'buchi', 'co_buchi', 'generalized_buchi',
%                       'generalized_co_buchi', 'parity_min_odd', ..., else 'generic'
%     edges             struct array: src, guard (a formula as from ddma.ltl_parse, over the
%                       proposition names), dst (row), acc (row of acceptance sets, sorted)
%     acc_name, name, tool, properties, state_names, headers   the rest of the file
%   STATES ARE 1-BASED here (state k of the file is k + 1); acceptance sets keep the file's
%   0-based numbers. Unknown header items starting with a lower-case letter are kept as text;
%   unknown upper-case ones are refused, as the format document asks. Same as the Python
%   ddma.core.read_hoa (Automaton.to_dict, with states shifted by one).
if ~ischar(source), error('ddma:hoa_read', 'source must be text or a file name'); end
if ~strncmp(strtrim(source), 'HOA:', 4)   % not HOA text: a file name
    if exist(source, 'file') ~= 2
        error('ddma:hoa_read', 'no HOA file ''%s''', source);
    end
    source = fileread(source);
end
t = ddma.internal.hoa_tokens(source);
k = 1;
[k] = expect(t, k, 'head', 'HOA');
if k > size(t, 1) || ~strcmp(t{k, 2}, 'v1')
    error('ddma:hoa_read', 'HOA: only version v1 is supported');
end
k = k + 1;
n_states = []; initial = {}; aps = {}; aliases = struct('name', {}, 'f', {});
n_sets = []; acc = []; acc_name = {}; name = ''; tool = {}; props = {}; headers = cell(0, 2);
seen = {};
while ~at(t, k, 'mark', '--BODY--')
    if at(t, k, 'mark', '--ABORT--'), error('ddma:hoa_read', 'HOA: the automaton was aborted (--ABORT--)'); end
    if k > size(t, 1) || ~strcmp(t{k, 1}, 'head'), error('ddma:hoa_read', 'HOA: expected a header item'); end
    key = t{k, 2}; k = k + 1;
    if any(strcmp(key, seen)) && ~any(strcmp(key, {'Start', 'Alias', 'properties'}))
        error('ddma:hoa_read', 'HOA: header %s: given twice', key);
    end
    seen{end + 1} = key; %#ok<AGROW>
    switch key
        case 'States'
            [n_states, k] = int_of(t, k);
        case 'Start'
            [s, k] = state_conj(t, k);
            initial{end + 1} = s + 1; %#ok<AGROW>
        case 'AP'
            [m, k] = int_of(t, k);
            aps = {};
            while at(t, k, 'str'), aps{end + 1} = t{k, 2}; k = k + 1; end %#ok<AGROW>
            if numel(aps) ~= m
                error('ddma:hoa_read', 'HOA: AP: declares %d propositions, lists %d', m, numel(aps));
            end
        case 'Alias'
            if ~at(t, k, 'alias'), error('ddma:hoa_read', 'HOA: expected an alias name'); end
            an = t{k, 2}; k = k + 1;
            if any(strcmp(an, {aliases.name})), error('ddma:hoa_read', 'HOA: alias %s defined twice', an); end
            [f, k] = label_or(t, k, aps, aliases);
            aliases(end + 1) = struct('name', an, 'f', f); %#ok<AGROW>
        case 'Acceptance'
            [n_sets, k] = int_of(t, k);
            [acc, k] = acc_or(t, k);
        case 'acc-name'
            [acc_name, k] = values(t, k);
        case 'name'
            if ~at(t, k, 'str'), error('ddma:hoa_read', 'HOA: name: needs a string'); end
            name = t{k, 2}; k = k + 1;
        case 'tool'
            tool = {};
            while numel(tool) < 2 && at(t, k, 'str'), tool{end + 1} = t{k, 2}; k = k + 1; end %#ok<AGROW>
        case 'properties'
            [p, k] = values(t, k);
            props = [props, p]; %#ok<AGROW>
        otherwise
            if upper(key(1)) == key(1) && isletter(key(1))
                error('ddma:hoa_read', 'HOA: header %s: changes the meaning of the automaton and is not supported', key);
            end
            [v, k] = values(t, k);
            headers(end + 1, :) = {key, strjoin_(v)}; %#ok<AGROW>
    end
end
k = k + 1;
if isempty(acc), error('ddma:hoa_read', 'HOA: the Acceptance: header is missing'); end
% body
E = struct('src', {}, 'guard', {}, 'dst', {}, 'acc', {});
names = {}; declared = [];
while ~at(t, k, 'mark', '--END--')
    if at(t, k, 'mark', '--ABORT--'), error('ddma:hoa_read', 'HOA: the automaton was aborted (--ABORT--)'); end
    k = expect(t, k, 'head', 'State');
    slabel = [];
    if at(t, k, 'punct', '[')
        [slabel, k] = label_or(t, k + 1, aps, aliases);
        k = expect(t, k, 'punct', ']');
    end
    [s, k] = int_of(t, k);
    if any(declared == s), error('ddma:hoa_read', 'HOA: state %d listed twice', s); end
    declared(end + 1) = s; %#ok<AGROW>
    if at(t, k, 'str'), names{s + 1} = t{k, 2}; k = k + 1; end %#ok<AGROW>
    [sacc, k] = acc_sig(t, k);
    edges = struct('label', {}, 'dst', {}, 'acc', {});
    while ~(at(t, k, 'head', 'State') || at(t, k, 'mark'))
        lab = [];
        if at(t, k, 'punct', '[')
            if ~isempty(slabel), error('ddma:hoa_read', 'HOA: state %d has a label, so its edges may not', s); end
            [lab, k] = label_or(t, k + 1, aps, aliases);
            k = expect(t, k, 'punct', ']');
        end
        [d, k] = state_conj(t, k);
        [a, k] = acc_sig(t, k);
        edges(end + 1) = struct('label', lab, 'dst', d, 'acc', unique([a, sacc])); %#ok<AGROW>
    end
    labelled = arrayfun(@(e) ~isempty(e.label), edges);
    if any(labelled) && ~all(labelled)
        error('ddma:hoa_read', 'HOA: state %d mixes labelled and unlabelled edges', s);
    end
    if ~isempty(edges) && ~any(labelled) && isempty(slabel)
        if numel(edges) ~= 2 ^ numel(aps)
            error('ddma:hoa_read', 'HOA: state %d has %d unlabelled edges; implicit labels need 2^%d', ...
                s, numel(edges), numel(aps));
        end
        for i = 1:numel(edges), edges(i).label = implicit_label(i - 1, aps); end
    end
    for i = 1:numel(edges)
        g = slabel;
        if isempty(g), g = edges(i).label; end
        E(end + 1) = struct('src', s + 1, 'guard', g, 'dst', edges(i).dst + 1, ...
            'acc', reshape(sort(edges(i).acc), 1, [])); %#ok<AGROW>
    end
end
k = k + 1;
if k <= size(t, 1), error('ddma:hoa_read', 'HOA: text after --END-- (read one automaton per call)'); end
used = [declared + 1, 0];
for i = 1:numel(E), used = [used, E(i).dst]; end %#ok<AGROW>
for i = 1:numel(initial), used = [used, initial{i}]; end %#ok<AGROW>
highest = max(used);
if isempty(n_states)
    n_states = highest;
elseif highest > n_states
    error('ddma:hoa_read', 'HOA: state %d used, but States: %d', highest - 1, n_states);
end
for i = 1:numel(E)
    if any(E(i).acc >= n_sets), error('ddma:hoa_read', 'HOA: edge acceptance set out of range'); end
end
if any(acc_sets(acc) >= n_sets), error('ddma:hoa_read', 'HOA: the acceptance condition uses an undeclared set'); end
state_names = {};
if ~isempty(names)
    state_names = cell(1, n_states);
    state_names(1:numel(names)) = names;
end
A = struct('n_states', n_states, 'aps', {aps}, 'n_sets', n_sets, ...
    'acceptance', acc_text(acc, true), 'acceptance_kind', acc_kind(acc, n_sets), ...
    'acc_name', {acc_name}, 'name', name, 'tool', {tool}, 'properties', {props}, ...
    'state_names', {state_names}, 'headers', {headers});
A.initial = initial;
A.acceptance_tree = acc;
A.edges = E;
end

% ------------------------------------------------------------------ token helpers
function tf = at(t, k, kind, value)
tf = k <= size(t, 1) && strcmp(t{k, 1}, kind) && (nargin < 4 || strcmp(t{k, 2}, value));
end

function k = expect(t, k, kind, value)
if ~at(t, k, kind, value)
    got = 'end of file';
    if k <= size(t, 1), got = t{k, 2}; end
    error('ddma:hoa_read', 'HOA: expected %s, got ''%s''', value, got);
end
k = k + 1;
end

function [v, k] = int_of(t, k)
if ~at(t, k, 'int'), error('ddma:hoa_read', 'HOA: expected a number'); end
v = str2double(t{k, 2}); k = k + 1;
end

function [s, k] = state_conj(t, k)
[s, k] = int_of(t, k);
while at(t, k, 'punct', '&')
    [x, k] = int_of(t, k + 1);
    s(end + 1) = x; %#ok<AGROW>
end
end

function [a, k] = acc_sig(t, k)
a = zeros(1, 0);
if ~at(t, k, 'punct', '{'), return, end
k = k + 1;
while at(t, k, 'int'), [x, k] = int_of(t, k); a(end + 1) = x; end %#ok<AGROW>
k = expect(t, k, 'punct', '}');
end

function [v, k] = values(t, k)
v = {};
while k <= size(t, 1) && any(strcmp(t{k, 1}, {'bool', 'int', 'str', 'ident'}))
    if strcmp(t{k, 1}, 'str')
        v{end + 1} = ['"' strrep(strrep(t{k, 2}, '\', '\\'), '"', '\"') '"']; %#ok<AGROW>
    else
        v{end + 1} = t{k, 2}; %#ok<AGROW>
    end
    k = k + 1;
end
end

function s = strjoin_(c)
s = '';
for i = 1:numel(c)
    if i > 1, s = [s ' ']; end %#ok<AGROW>
    s = [s c{i}]; %#ok<AGROW>
end
end

% ------------------------------------------------------------------ labels
function [f, k] = label_or(t, k, aps, aliases)
[f, k] = label_and(t, k, aps, aliases);
while at(t, k, 'punct', '|')
    [g, k] = label_and(t, k + 1, aps, aliases);
    f = node('or', {f, g});
end
end

function [f, k] = label_and(t, k, aps, aliases)
[f, k] = label_unary(t, k, aps, aliases);
while at(t, k, 'punct', '&')
    [g, k] = label_unary(t, k + 1, aps, aliases);
    f = node('and', {f, g});
end
end

function [f, k] = label_unary(t, k, aps, aliases)
if at(t, k, 'punct', '!')
    [g, k] = label_unary(t, k + 1, aps, aliases);
    f = node('not', {g});
elseif at(t, k, 'punct', '(')
    [f, k] = label_or(t, k + 1, aps, aliases);
    k = expect(t, k, 'punct', ')');
elseif at(t, k, 'bool')
    if strcmp(t{k, 2}, 't'), f = node('true', {}); else, f = node('false', {}); end
    k = k + 1;
elseif at(t, k, 'int')
    [j, k] = int_of(t, k);
    if j >= numel(aps), error('ddma:hoa_read', 'HOA: proposition %d is not declared on the AP: line', j); end
    f = node('ap', {}, aps{j + 1});
elseif at(t, k, 'alias')
    i = find(strcmp(t{k, 2}, {aliases.name}), 1);
    if isempty(i), error('ddma:hoa_read', 'HOA: alias %s used before its definition', t{k, 2}); end
    f = aliases(i).f; k = k + 1;
else
    got = 'end of file';
    if k <= size(t, 1), got = t{k, 2}; end
    error('ddma:hoa_read', 'HOA: unexpected ''%s'' in a label', got);
end
end

function f = implicit_label(i, aps)
if isempty(aps), f = node('true', {}); return, end
f = [];
for j = 1:numel(aps)
    a = node('ap', {}, aps{j});
    if ~bitand(i, 2 ^ (j - 1)), a = node('not', {a}); end
    if isempty(f), f = a; else, f = node('and', {f, a}); end
end
end

function f = node(op, args, name)
if nargin < 3, name = ''; end
f = struct('op', op, 'name', name);
f.args = args;
end

% ------------------------------------------------------------------ acceptance
function [a, k] = acc_or(t, k)
[a, k] = acc_and(t, k);
while at(t, k, 'punct', '|')
    [b, k] = acc_and(t, k + 1);
    a = anode('or', {a, b});
end
end

function [a, k] = acc_and(t, k)
[a, k] = acc_atom(t, k);
while at(t, k, 'punct', '&')
    [b, k] = acc_atom(t, k + 1);
    a = anode('and', {a, b});
end
end

function [a, k] = acc_atom(t, k)
if at(t, k, 'bool')
    a = anode(t{k, 2}, {}); k = k + 1;
elseif at(t, k, 'punct', '(')
    [a, k] = acc_or(t, k + 1);
    k = expect(t, k, 'punct', ')');
elseif at(t, k, 'ident', 'Inf') || at(t, k, 'ident', 'Fin')
    op = t{k, 2};
    k = expect(t, k + 1, 'punct', '(');
    neg = at(t, k, 'punct', '!');
    if neg, k = k + 1; end
    [s, k] = int_of(t, k);
    k = expect(t, k, 'punct', ')');
    a = anode(op, {}, s, neg);
else
    error('ddma:hoa_read', 'HOA: unexpected token in the acceptance condition');
end
end

function a = anode(op, args, s, neg)
if nargin < 3, s = []; neg = false; end
a = struct('op', op, 'set', s, 'negated', neg);
a.args = args;
end

function s = acc_sets(a)
if any(strcmp(a.op, {'Inf', 'Fin'})), s = a.set; return, end
s = [];
for i = 1:numel(a.args), s = [s, acc_sets(a.args{i})]; end %#ok<AGROW>
end

function s = acc_text(a, ~)
switch a.op
    case {'t', 'f'}, s = a.op;
    case {'Inf', 'Fin'}
        neg = '';
        if a.negated, neg = '!'; end
        s = sprintf('%s(%s%d)', a.op, neg, a.set);
    otherwise
        sym = '&';
        if strcmp(a.op, 'or'), sym = '|'; end
        p = cell(1, 2);
        for i = 1:2
            b = a.args{i};
            p{i} = acc_text(b);
            if any(strcmp(b.op, {'and', 'or'})) && ~strcmp(b.op, a.op), p{i} = ['(' p{i} ')']; end
        end
        s = [p{1} ' ' sym ' ' p{2}];
end
end

function kind = acc_kind(a, n)
if strcmp(a.op, 't'), kind = 'all'; return, end
if strcmp(a.op, 'f'), kind = 'none'; return, end
cases = {'and', 'Inf', 'buchi'; 'or', 'Fin', 'co_buchi'};
for c = 1:2
    parts = flat(a, cases{c, 1});
    ok = all(cellfun(@(p) strcmp(p.op, cases{c, 2}) && ~p.negated, parts));
    if ok
        sets = cellfun(@(p) p.set, parts);
        if numel(unique(sets)) == numel(sets)
            if numel(parts) == 1, kind = cases{c, 3}; else, kind = ['generalized_' cases{c, 3}]; end
            return
        end
    end
end
txt = acc_text(a);
kinds = {'min', 'odd'; 'min', 'even'; 'max', 'odd'; 'max', 'even'};
for c = 1:4
    if strcmp(txt, parity_text(kinds{c, 1}, kinds{c, 2}, n))
        kind = ['parity_' kinds{c, 1} '_' kinds{c, 2}]; return
    end
end
kind = 'generic';
end

function p = flat(a, op)
if strcmp(a.op, op)
    p = [flat(a.args{1}, op), flat(a.args{2}, op)];
else
    p = {a};
end
end

function s = parity_text(order, parity, n)
% canonical parity conditions of the format document ("Parity automata")
if n == 0
    if (strcmp(order, 'min') && strcmp(parity, 'even')) || (strcmp(order, 'max') && strcmp(parity, 'odd'))
        s = 't';
    else
        s = 'f';
    end
    return
end
if strcmp(order, 'min'), idx = 0:n - 1; else, idx = n - 1:-1:0; end
s = build(idx, strcmp(parity, 'even'));
end

function s = build(idx, even)
i = idx(1);
good = (mod(i, 2) == 0) == even;
if good, leaf = sprintf('Inf(%d)', i); op = '|'; else, leaf = sprintf('Fin(%d)', i); op = '&'; end
if numel(idx) == 1, s = leaf; return, end
rest = build(idx(2:end), even);
if numel(idx) > 2, rest = ['(' rest ')']; end
s = [leaf ' ' op ' ' rest];
end
