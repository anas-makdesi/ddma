function tok = ltl_tokens(text)
%LTL_TOKENS Tokens of an LTL formula in Spot's syntax (internal; see ddma.ltl_parse).
%   tok{k} = {kind, value}: kind 'op' (value an operator name or a bracket), 'ap' (a
%   proposition name) or 'const' ('true' or 'false'). Same as ddma.core.goal.ltl._tokenize.
syms = {'<-->', 'equiv'; '<->', 'equiv'; '<=>', 'equiv'; '-->', 'implies'; ...
        '->', 'implies'; '=>', 'implies'; '&&', 'and'; '||', 'or'; '/\', 'and'; ...
        '\/', 'or'; '[]', 'G'; '<>', 'F'; '!', 'not'; '~', 'not'; '&', 'and'; ...
        '|', 'or'; '^', 'xor'; '(', '('; ')', ')'};
keywords = {'xor', 'xor'; 'U', 'U'; 'R', 'R'; 'V', 'R'; 'W', 'W'; 'M', 'M'};
tok = {};
text = deblank(text);
n = numel(text); i = 1;
while i <= n
    c = text(i);
    if any(c == sprintf(' \t\n\r'))
        i = i + 1; continue
    end
    if c == '"'
        j = i + 1; s = '';
        while j <= n && text(j) ~= '"'
            if text(j) == '\' && j < n, j = j + 1; end
            s(end + 1) = text(j); %#ok<AGROW>
            j = j + 1;
        end
        if j > n, error('ddma:ltl_parse', 'unterminated quoted name'); end
        tok{end + 1} = {'ap', s}; %#ok<AGROW>
        i = j + 1; continue
    end
    hit = false;
    for k = 1:size(syms, 1)
        s = syms{k, 1};
        if i + numel(s) - 1 <= n && strcmp(text(i:i + numel(s) - 1), s)
            tok{end + 1} = {'op', syms{k, 2}}; %#ok<AGROW>
            i = i + numel(s); hit = true; break
        end
    end
    if hit, continue, end
    if asc(c) || c == '_'
        j = i;
        while j < n && (asc(text(j + 1)) || any(text(j + 1) == '0123456789_'))
            j = j + 1;
        end
        id = text(i:j); i = j + 1;
        if any(strcmpi(id, {'true', 'false'}))
            tok{end + 1} = {'const', lower(id)}; %#ok<AGROW>
            continue
        end
        while any(id(1) == 'FGX') && numel(id) > 1 && ~any(id(2) == '0123456789')
            tok{end + 1} = {'op', id(1)}; %#ok<AGROW>
            id = id(2:end);
        end
        if any(strcmpi(id, {'true', 'false'}))
            tok{end + 1} = {'const', lower(id)}; %#ok<AGROW>
        elseif any(strcmp(id, {'F', 'G', 'X'}))
            tok{end + 1} = {'op', id}; %#ok<AGROW>
        elseif any(strcmp(id, keywords(:, 1)))
            tok{end + 1} = {'op', keywords{strcmp(id, keywords(:, 1)), 2}}; %#ok<AGROW>
        else
            tok{end + 1} = {'ap', id}; %#ok<AGROW>
        end
        continue
    end
    if any(c == '01') && (i == n || ~(asc(text(i + 1)) || any(text(i + 1) == '0123456789_')))
        if c == '1', tok{end + 1} = {'const', 'true'}; else, tok{end + 1} = {'const', 'false'}; end %#ok<AGROW>
        i = i + 1; continue
    end
    error('ddma:ltl_parse', 'cannot read the formula at position %d: ''%s''', i - 1, ...
        text(i:min(n, i + 9)));
end
end

function tf = asc(c)
% an ASCII letter (as the Python reader)
tf = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
end
