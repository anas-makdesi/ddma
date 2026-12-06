function g = controller_guarantee(A, S, spec)
%CONTROLLER_GUARANTEE What a symbolic controller is worth (roadmap M1.1).
%   g = ddma.controller_guarantee(A, S, spec), spec = 'safety' (ddma.safety: thesis Def. 12,
%   Algorithm 2) or 'reach_avoid' (ddma.reach_avoid: Tabuada 2009, Thm. 6.10), refined
%   through the alternating simulation of ddma.as_abstraction(A, S) (thesis Thm. 3;
%   Tabuada 2009, Prop. 8.7). Static: the proof of thesis Thm. 3 holds for every u in U_p,
%   so any u in an allowed input cell works [elementary]. Theory register: R-0002, R-0004,
%   R-0005 (safety); reach-avoid also R-0006 and new, unproven (R-0014).
%   Python Controller.guarantee.
THESIS = 'makdesi2023thesis'; TAB = 'tabuada2009verification';
chain = ddma.as_abstraction(A, S);
note = ['static refinement through the cell q(x): any u in an allowed input cell of the cell ' ...
    'of x; the proof of thesis Thm. 3 (third condition) holds for every u in U_p, so every ' ...
    'such u is enabled and its successors lie in cells of Delta_symb(q, p) [elementary]'];
if strcmp(spec, 'safety')
    synth = ddma.citation(THESIS, 'Def. 12, Algorithm 2'); st = ''; ids = {'R-0005'};
elseif strcmp(spec, 'reach_avoid')
    synth = ddma.citation(TAB, 'Thm. 6.10, avoid states removed'); st = 'new_unproven';
    note = [note '; reach-avoid controllers transfer to the real system: new, unproven ' ...
        '(R-0014)'];
    ids = {'R-0006', 'R-0014'};
else
    error('ddma:controller_guarantee', 'spec must be ''safety'' or ''reach_avoid''');
end
g = ddma.guarantee(ddma.claim('specification_satisfied', 'specification', spec), ...
    'sources', {ddma.citation(THESIS, 'Thm. 3 and its proof'), ddma.citation(TAB, 'Prop. 8.7'), ...
    synth}, 'depends_on', chain.guarantees, 'status', st, 'note', note, ...
    'results', [{'R-0002', 'R-0004'}, ids]);
end
