function idx = automaton_step(A, state, letters, mode)
%AUTOMATON_STEP Edges an automaton may take from a state (roadmap MS.1).
%   idx = ddma.automaton_step(A, state, valuation) returns the indices into A.edges of the
%   edges from state (1-based) whose guard holds when exactly the propositions in the cell
%   array valuation are true. ddma.automaton_step(A, state, literals, 'conservative') reads
%   letters as literals ('a', '!a') and keeps the edges whose guard holds for every
%   valuation consistent with them (ddma.ltl_holds): the moves on a cell with conservative
%   labels (ddma.cell_labels). Same as the Python Automaton.step and step_conservative.
if nargin < 4, mode = 'exact'; end
idx = zeros(1, 0);
for i = find([A.edges.src] == state)
    g = A.edges(i).guard;
    switch mode
        case 'exact', ok = ddma.ltl_evaluate(g, letters);
        case 'conservative', ok = ddma.ltl_holds(g, letters);
        otherwise, error('ddma:automaton_step', 'mode must be ''exact'' or ''conservative''');
    end
    if ok, idx(end + 1) = i; end %#ok<AGROW>
end
end
