function text = hoa_write(A, file)
%HOA_WRITE The automaton A (from ddma.hoa_read) as HOA v1 text (roadmap MS.1).
%   text = ddma.hoa_write(A) writes explicit transition labels and transition acceptance
%   (guards use the proposition numbers of A.aps; states are written 0-based, as in the
%   file format). Properties that describe how a body is written (state-labels,
%   implicit-labels, state-acc, colored, ...) are replaced by 'trans-labels explicit-labels
%   trans-acc'. ddma.hoa_write(A, file) also writes the text to file. ddma.hoa_read reads it
%   back to the same automaton, up to those properties. Same text as the Python
%   Automaton.to_hoa.
nl = sprintf('\n');
L = {'HOA: v1'};
if ~isempty(A.name), L{end + 1} = ['name: ' q(A.name)]; end
if ~isempty(A.tool), L{end + 1} = ['tool: ' join_(cellfun(@q, A.tool, 'UniformOutput', false))]; end
L{end + 1} = sprintf('States: %d', A.n_states);
for i = 1:numel(A.initial)
    L{end + 1} = ['Start: ' join_(arrayfun(@(s) sprintf('%d', s - 1), A.initial{i}, ...
        'UniformOutput', false), ' & ')]; %#ok<AGROW>
end
ap = sprintf('AP: %d', numel(A.aps));
for j = 1:numel(A.aps), ap = [ap ' ' q(A.aps{j})]; end %#ok<AGROW>
L{end + 1} = ap;
if ~isempty(A.acc_name), L{end + 1} = ['acc-name: ' join_(A.acc_name)]; end
L{end + 1} = sprintf('Acceptance: %d %s', A.n_sets, A.acceptance);
style = {'implicit-labels', 'explicit-labels', 'state-labels', 'trans-labels', 'state-acc', ...
    'trans-acc', 'colored'};   % how a body is written: replaced by the style written here
props = A.properties(~ismember(A.properties, style));
L{end + 1} = ['properties: ' join_([props(:)', {'trans-labels', 'explicit-labels', 'trans-acc'}])];
for i = 1:size(A.headers, 1), L{end + 1} = [A.headers{i, 1} ': ' A.headers{i, 2}]; end %#ok<AGROW>
L{end + 1} = '--BODY--';
for s = 1:A.n_states
    line = sprintf('State: %d', s - 1);
    if ~isempty(A.state_names) && ~isempty(A.state_names{s}), line = [line ' ' q(A.state_names{s})]; end %#ok<AGROW>
    L{end + 1} = line; %#ok<AGROW>
    for e = A.edges([A.edges.src] == s)
        acc = '';
        if ~isempty(e.acc)
            acc = [' {' join_(arrayfun(@(x) sprintf('%d', x), e.acc, 'UniformOutput', false)) '}'];
        end
        dst = join_(arrayfun(@(x) sprintf('%d', x - 1), e.dst, 'UniformOutput', false), ' & ');
        L{end + 1} = ['  [' guard_text(e.guard, A.aps, 0) '] ' dst acc]; %#ok<AGROW>
    end
end
L{end + 1} = '--END--';
text = [join_(L, nl) nl];
if nargin > 1
    fid = fopen(file, 'w');
    if fid < 0, error('ddma:hoa_write', 'cannot open %s', file); end
    fprintf(fid, '%s', text);
    fclose(fid);
end
end

function s = q(x)
s = ['"' strrep(strrep(x, '\', '\\'), '"', '\"') '"'];
end

function s = join_(c, sep)
if nargin < 2, sep = ' '; end
s = '';
for i = 1:numel(c)
    if i > 1, s = [s sep]; end %#ok<AGROW>
    s = [s c{i}]; %#ok<AGROW>
end
end

function s = guard_text(g, aps, parent)
switch g.op
    case 'true', s = 't';
    case 'false', s = 'f';
    case 'ap', s = sprintf('%d', find(strcmp(g.name, aps), 1) - 1);
    case 'not', s = ['!' guard_text(g.args{1}, aps, 3)];
    case {'and', 'or'}
        sym = ' & ';
        if strcmp(g.op, 'or'), sym = ' | '; end
        s = [guard_text(g.args{1}, aps, 1) sym guard_text(g.args{2}, aps, 1)];
        if parent > 0, s = ['(' s ')']; end
    otherwise   % implies, equiv, xor: HOA labels have only ! & |
        a = g.args{1}; b = g.args{2};
        if strcmp(g.op, 'implies')
            e = node('or', {node('not', {a}), b});
        else
            e = node('or', {node('and', {a, b}), node('and', {node('not', {a}), node('not', {b})})});
            if strcmp(g.op, 'xor'), e = node('not', {e}); end
        end
        s = guard_text(e, aps, parent);
end
end

function f = node(op, args)
f = struct('op', op, 'name', ''); f.args = args;
end
