function c = result_ids(v)
%RESULT_IDS Theory-register IDs as a 1-by-n cell of 'R-0002'-style strings (internal).
%   Accepts a char, a cell of chars, a string array or empty; raises on any other form.
%   docs/theory/index.md lists the IDs. Python ddma.core.guarantee.guarantees._results.
if isempty(v), c = {}; return, end
if ischar(v) || isstring(v), v = cellstr(v); end
c = reshape(v, 1, []);
for k = 1:numel(c)
    if ~ischar(c{k}) || isempty(regexp(c{k}, '^R-\d{4}$', 'once'))
        error('ddma:results', 'results must be theory-register IDs like ''R-0002''');
    end
end
end
