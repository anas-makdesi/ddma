function c = overall_confidence(g)
%OVERALL_CONFIDENCE Confidence of a guarantee chain by the union bound, [] if conditional.
%   1 - sum of beta = 1 - confidence over every guarantee in the chain and every assumption
%   in it (each once), floored at 0 (Boole's inequality, as in Kazemi et al. 2024, Cor. 1).
%   g may be an abstraction record: all its guarantees together. Python
%   Guarantee.overall_confidence().
if strcmp(g.type, 'abstraction')
    if numel(g.guarantees) == 1, c = ddma.overall_confidence(g.guarantees{1}); return, end
    g = ddma.guarantee(g.guarantees{1}.claim, 'depends_on', g.guarantees);
end
if ddma.is_conditional(g), c = []; return, end
[G, A] = ddma.internal.guarantee_chain(g);
beta = sum(cellfun(@(x) 1 - x.confidence, G)) + sum(cellfun(@(x) 1 - x.confidence, A));
c = max(0, 1 - beta);
end
