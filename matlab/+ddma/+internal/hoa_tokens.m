function tok = hoa_tokens(text)
%HOA_TOKENS Tokens of an HOA v1 file (internal; see ddma.hoa_read).
%   tok is an n x 2 cell array {kind, value}; kinds: 'head' (header name without ':'),
%   'mark' (--BODY--, --END--, --ABORT--), 'int', 'ident', 'bool' (t or f), 'alias', 'str'
%   (unescaped), 'punct'. Comments /* ... */ (nested) and whitespace are dropped.
tok = cell(0, 2);
n = numel(text); i = 1;
asc = @(c) (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
idstart = @(c) asc(c) || c == '_';
idchar = @(c) asc(c) || any(c == '0123456789_-');
while i <= n
    c = text(i);
    if any(c == sprintf(' \t\n\r')), i = i + 1; continue, end
    if c == '/' && i < n && text(i + 1) == '*'
        depth = 1; i = i + 2;
        while depth > 0
            if i > n, error('ddma:hoa_read', 'HOA: unterminated comment'); end
            if i < n && strcmp(text(i:i + 1), '/*'), depth = depth + 1; i = i + 2;
            elseif i < n && strcmp(text(i:i + 1), '*/'), depth = depth - 1; i = i + 2;
            else, i = i + 1;
            end
        end
        continue
    end
    if c == '"'
        j = i + 1; s = '';
        while j <= n && text(j) ~= '"'
            if text(j) == '\' && j < n, j = j + 1; end
            s(end + 1) = text(j); %#ok<AGROW>
            j = j + 1;
        end
        if j > n, error('ddma:hoa_read', 'HOA: unterminated string'); end
        tok(end + 1, :) = {'str', s}; %#ok<AGROW>
        i = j + 1; continue
    end
    if c == '-'
        marks = {'--BODY--', '--END--', '--ABORT--'};
        hit = false;
        for k = 1:3
            m = marks{k};
            if i + numel(m) - 1 <= n && strcmp(text(i:i + numel(m) - 1), m)
                tok(end + 1, :) = {'mark', m}; %#ok<AGROW>
                i = i + numel(m); hit = true; break
            end
        end
        if hit, continue, end
    end
    if any(c == '0123456789')
        j = i;
        if c ~= '0'
            while j < n && any(text(j + 1) == '0123456789'), j = j + 1; end
        end
        tok(end + 1, :) = {'int', text(i:j)}; %#ok<AGROW>
        i = j + 1; continue
    end
    if idstart(c)
        j = i;
        while j < n && idchar(text(j + 1)), j = j + 1; end
        id = text(i:j);
        if j < n && text(j + 1) == ':'
            tok(end + 1, :) = {'head', id}; %#ok<AGROW>
            i = j + 2; continue
        end
        if any(strcmp(id, {'t', 'f'}))
            tok(end + 1, :) = {'bool', id}; %#ok<AGROW>
        else
            tok(end + 1, :) = {'ident', id}; %#ok<AGROW>
        end
        i = j + 1; continue
    end
    if c == '@'
        j = i;
        while j < n && idchar(text(j + 1)), j = j + 1; end
        if j == i, error('ddma:hoa_read', 'HOA: empty alias name'); end
        tok(end + 1, :) = {'alias', text(i:j)}; %#ok<AGROW>
        i = j + 1; continue
    end
    if any(c == '!&|()[]{}')
        tok(end + 1, :) = {'punct', c}; %#ok<AGROW>
        i = i + 1; continue
    end
    error('ddma:hoa_read', 'HOA: cannot read at position %d: ''%s''', i - 1, text(i:min(n, i + 19)));
end
end
