function s = ltl_string(f)
%LTL_STRING The formula as text in Spot's syntax (roadmap MS.1).
%   s = ddma.ltl_string(f), f from ddma.ltl_parse. Constants are written 1 and 0, every
%   nested binary operator is bracketed, and names that are not plain identifiers are
%   double-quoted; ddma.ltl_parse reads the text back to the same tree. Same text as the
%   Python Formula.to_spot.
s = text_of(f, 0);
end

function s = text_of(f, parent)
switch f.op
    case 'true', s = '1';
    case 'false', s = '0';
    case 'ap', s = name_text(f.name);
    case 'not', s = ['!' text_of(f.args{1}, 10)];
    case {'X', 'F', 'G'}, s = [f.op ' ' text_of(f.args{1}, 10)];
    otherwise
        sym = struct('and', '&', 'or', '|', 'implies', '->', 'equiv', '<->', 'xor', 'xor', ...
            'U', 'U', 'R', 'R', 'W', 'W', 'M', 'M');
        s = [text_of(f.args{1}, 1) ' ' sym.(f.op) ' ' text_of(f.args{2}, 1)];
        if parent > 0, s = ['(' s ')']; end
end
end

function s = name_text(name)
reserved = {'true', 'false', 'xor', 'F', 'G', 'M', 'R', 'U', 'V', 'W', 'X'};
plain = ~isempty(regexp(name, '^[a-zA-Z_][a-zA-Z0-9_]*$', 'once')) && ...
    ~any(strcmpi(name, {'true', 'false'})) && ~any(strcmp(name, reserved)) && ...
    ~(any(name(1) == 'FGX') && ~(numel(name) > 1 && any(name(2) == '0123456789')));
if plain
    s = name;
else
    s = ['"' strrep(strrep(name, '\', '\\'), '"', '\"') '"'];
end
end
