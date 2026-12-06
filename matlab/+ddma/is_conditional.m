function tf = is_conditional(g)
%IS_CONDITIONAL True if any assumption in the chain of guarantee g is not certified.
%   g may also be an abstraction record (any of its guarantees). Python
%   Guarantee.conditional().
if strcmp(g.type, 'abstraction')
    tf = any(cellfun(@ddma.is_conditional, g.guarantees)); return
end
[~, A] = ddma.internal.guarantee_chain(g);
tf = any(cellfun(@(a) ~a.certified, A));
end
