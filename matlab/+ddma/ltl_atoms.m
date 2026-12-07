function names = ltl_atoms(f)
%LTL_ATOMS Sorted names of the propositions of a formula (roadmap MS.1).
%   names = ddma.ltl_atoms(f), f from ddma.ltl_parse or text; a cell row of names. Same as
%   the Python sorted(Formula.atoms()).
if ischar(f), f = ddma.ltl_parse(f); end
names = unique(collect(f));
names = names(:)';
end

function c = collect(f)
if strcmp(f.op, 'ap'), c = {f.name}; return, end
c = {};
for k = 1:numel(f.args), c = [c, collect(f.args{k})]; end %#ok<AGROW>
end
