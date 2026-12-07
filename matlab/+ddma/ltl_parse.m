function f = ltl_parse(text)
%LTL_PARSE Read an LTL formula written in Spot's syntax (roadmap MS.1).
%   f = ddma.ltl_parse(text) returns the formula as a tree of structs with fields op, name
%   and args (a cell array of sub-formulas). op is one of 'true', 'false', 'ap' (name holds
%   the proposition), 'not', 'and', 'or', 'implies', 'equiv', 'xor', 'X', 'F', 'G', 'U',
%   'R', 'W', 'M'. Spellings and priorities are those of Spot (duretlutz2026spot,
%   Sec. 2.1-2.4 and 3.1):
%   lowest -> and <-> (right associative), xor, |, & (left), U W M R (right), then the
%   prefix operators F G X !. Also read: ~ && || /\ \/ => --> <=> <--> ^ [] <> V, the
%   constants true/false/1/0, and double-quoted names. An identifier starting with F, G or
%   X not followed by a digit is that operator applied to the rest ('GFa' is G F a).
%   Same as the Python ddma.core.parse_ltl (Formula.to_dict gives the same tree).
if ~ischar(text) || isempty(strtrim(text))
    error('ddma:ltl_parse', 'an LTL formula must be a non-empty string');
end
tok = ddma.internal.ltl_tokens(text);
[f, k] = parse_impl(tok, 1);
if k <= numel(tok)
    error('ddma:ltl_parse', 'unexpected ''%s'' after a complete formula', tok{k}{2});
end
end

function [f, k] = parse_impl(t, k)
[left, k] = parse_xor(t, k);
if k <= numel(t) && strcmp(t{k}{1}, 'op') && any(strcmp(t{k}{2}, {'implies', 'equiv'}))
    op = t{k}{2};
    [right, k] = parse_impl(t, k + 1);
    f = node(op, {left, right});
else
    f = left;
end
end

function [f, k] = parse_xor(t, k)
[f, k] = parse_left(t, k, 'xor', @parse_or);
end

function [f, k] = parse_or(t, k)
[f, k] = parse_left(t, k, 'or', @parse_and);
end

function [f, k] = parse_and(t, k)
[f, k] = parse_left(t, k, 'and', @parse_temporal);
end

function [f, k] = parse_left(t, k, op, sub)
[f, k] = sub(t, k);
while k <= numel(t) && strcmp(t{k}{1}, 'op') && strcmp(t{k}{2}, op)
    [g, k] = sub(t, k + 1);
    f = node(op, {f, g});
end
end

function [f, k] = parse_temporal(t, k)
[left, k] = parse_prefix(t, k);
if k <= numel(t) && strcmp(t{k}{1}, 'op') && any(strcmp(t{k}{2}, {'U', 'R', 'W', 'M'}))
    op = t{k}{2};
    [right, k] = parse_temporal(t, k + 1);
    f = node(op, {left, right});
else
    f = left;
end
end

function [f, k] = parse_prefix(t, k)
if k <= numel(t) && strcmp(t{k}{1}, 'op') && any(strcmp(t{k}{2}, {'not', 'X', 'F', 'G'}))
    op = t{k}{2};
    [g, k] = parse_prefix(t, k + 1);
    f = node(op, {g});
else
    [f, k] = parse_atom(t, k);
end
end

function [f, k] = parse_atom(t, k)
if k > numel(t), error('ddma:ltl_parse', 'unexpected end of the formula'); end
kind = t{k}{1}; v = t{k}{2};
if strcmp(kind, 'ap')
    f = node('ap', {}, v); k = k + 1;
elseif strcmp(kind, 'const')
    f = node(v, {}); k = k + 1;
elseif strcmp(v, '(')
    [f, k] = parse_impl(t, k + 1);
    if k > numel(t) || ~strcmp(t{k}{2}, ')') || ~strcmp(t{k}{1}, 'op')
        error('ddma:ltl_parse', 'expected '')''');
    end
    k = k + 1;
else
    error('ddma:ltl_parse', 'unexpected ''%s''', v);
end
end

function f = node(op, args, name)
if nargin < 3, name = ''; end
f = struct('op', op, 'name', name);
f.args = args;
end
