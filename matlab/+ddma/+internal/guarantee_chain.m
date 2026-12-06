function [G, A] = guarantee_chain(g)
%GUARANTEE_CHAIN The guarantee g and all it depends on (G), and their assumptions (A),
%   each once (internal). Repeats are found by isequal; Python finds them by identity, which
%   gives the same result for records built by ddma.
G = {g};
for k = 1:numel(g.depends_on)
    Gk = ddma.internal.guarantee_chain(g.depends_on{k});
    for j = 1:numel(Gk)
        if ~any(cellfun(@(x) isequal(x, Gk{j}), G)), G{end + 1} = Gk{j}; end %#ok<AGROW>
    end
end
A = {};
for k = 1:numel(G)
    for j = 1:numel(G{k}.assumptions)
        a = G{k}.assumptions{j};
        if ~any(cellfun(@(x) isequal(x, a), A)), A{end + 1} = a; end %#ok<AGROW>
    end
end
end
