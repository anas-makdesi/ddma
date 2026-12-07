function P = automaton_properties(A)
%AUTOMATON_PROPERTIES Structural properties of an automaton from ddma.hoa_read (MS.1).
%   P = ddma.automaton_properties(A): struct with
%     alternating    some edge or initial state is a conjunction of states,
%     deterministic  at most one initial state and, from every state, at most one edge for
%                    each valuation of the propositions,
%     complete       at least one state and an initial state, and from every state at least
%                    one edge for each valuation.
%   Valuations are enumerated (2^|AP|, up to 16 propositions). Same as the Python
%   Automaton.is_alternating, is_deterministic and is_complete.
na = numel(A.aps);
if na > 16, error('ddma:automaton_properties', 'more than 16 propositions'); end
alt = any(arrayfun(@(e) numel(e.dst) > 1, A.edges)) || any(cellfun(@numel, A.initial) > 1);
det = numel(A.initial) <= 1 && ~alt;
comp = A.n_states > 0 && ~isempty(A.initial);
for s = 1:A.n_states
    out = A.edges([A.edges.src] == s);
    for bits = 0:2 ^ na - 1
        val = A.aps(logical(bitand(bits, 2 .^ (0:na - 1))));
        m = 0;
        for e = out, m = m + ddma.ltl_evaluate(e.guard, val); end
        if m > 1, det = false; end
        if m == 0, comp = false; end
    end
end
P = struct('alternating', alt, 'deterministic', det, 'complete', comp);
end
