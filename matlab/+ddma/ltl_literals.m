function lits = ltl_literals(f)
%LTL_LITERALS Sorted literals ('a', '!a') of a formula in negation normal form (MS.1).
%   lits = ddma.ltl_literals(ddma.ltl_nnf(f)): each literal is a label of its own on an
%   abstraction ('a' on cells inside the set of a, '!a' on cells disjoint from it; see
%   ddma.cell_labels). Raises ddma:ltl_literals if f is not in negation normal form. Same as
%   the Python sorted(Formula.literals()).
if ~ddma.internal.ltl_is_nnf(f)
    error('ddma:ltl_literals', 'literals need a formula in negation normal form (ddma.ltl_nnf)');
end
lits = unique(collect(f));
lits = lits(:)';
end

function c = collect(f)
if strcmp(f.op, 'ap'), c = {f.name}; return, end
if strcmp(f.op, 'not'), c = {['!' f.args{1}.name]}; return, end
c = {};
for k = 1:numel(f.args), c = [c, collect(f.args{k})]; end %#ok<AGROW>
end
