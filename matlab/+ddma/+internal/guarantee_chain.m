function [G, A] = guarantee_chain(g)
%GUARANTEE_CHAIN The guarantee g and all it depends on (G), and their assumptions (A),
%   each once (internal). Repeats are found by the record id (copies keep it), as Python
%   finds them by identity.
G = {g};
for k = 1:numel(g.depends_on)
    Gk = ddma.internal.guarantee_chain(g.depends_on{k});
    for j = 1:numel(Gk)
        if ~any(cellfun(@(x) x.id == Gk{j}.id, G)), G{end + 1} = Gk{j}; end %#ok<AGROW>
    end
end
A = {};
for k = 1:numel(G)
    for j = 1:numel(G{k}.assumptions)
        a = G{k}.assumptions{j};
        if ~any(cellfun(@(x) x.id == a.id, A)), A{end + 1} = a; end %#ok<AGROW>
    end
end
end
