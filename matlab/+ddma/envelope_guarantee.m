function g = envelope_guarantee(E)
%ENVELOPE_GUARANTEE What a safe envelope is worth (roadmap M1.1): 'specification_satisfied'
%   with specification 'safety' (one claim key for every safety result).
%   For ddma.monotone_envelope: IFAC 2026 controlled invariant sets, Thm. 1 with Prop. 3.
%   For ddma.embedding_envelope: IFAC 2026 embeddings, Props. 1-3, Prop. 6; with a
%   disturbance (E.disturbed) it is a ddma extension of the source, new, unproven (R-0018).
%   A monotone envelope with a sign other than +1 is new, unproven (R-0022).
%   Python MonotoneEnvelope.guarantee, BoxEnvelope.guarantee.
c = ddma.claim('specification_satisfied', 'specification', 'safety');
w = ddma.assumption('disturbance_bounds', 'statement', 'w in W = [w_lo, w_hi] at every step');
if strcmp(E.kind, 'monotone')
    m = ddma.assumption('monotone', 'statement', ...
        ['state_signs * f is monotone increasing in (state_signs * x, input_signs * u) ' ...
         '(monotone with respect to an orthant)'], ...
        'parameters', struct('state_signs', E.state_signs, 'input_signs', E.input_signs, ...
        'u_lo', E.u_lo, 'u_hi', E.u_hi));
    src = {ddma.citation('makdesi2026synthesis', 'Thm. 1, Prop. 3')};
    note = ''; ids = {}; st = '';
    if any([E.state_signs(:); E.input_signs(:)] ~= 1)
        note = ['new, unproven (R-0022): a system monotone with respect to an orthant, by ' ...
            'the diagonal change of coordinates of states and inputs'];
        ids = {'R-0022'}; st = 'new_unproven';
    end
    g = ddma.guarantee(c, 'assumptions', {m, w}, 'sources', src, 'status', st, ...
        'note', note, 'results', ids);
    return
end
j = ddma.assumption('jacobian_bounds', 'statement', 'J_lo <= df/d(x, u) <= J_hi');
if isfield(E, 'disturbed') && E.disturbed
    g = ddma.guarantee(c, 'assumptions', {j, w}, 'status', 'new_unproven', 'results', ...
        {'R-0018'}, 'note', ['new, unproven (R-0018): gridless envelopes with ' ...
        'disturbances, a ddma extension of makdesi2026embeddings, Props. 1-3, Prop. 6, ' ...
        'which has none']);
else
    g = ddma.guarantee(c, 'assumptions', {j}, ...
        'sources', {ddma.citation('makdesi2026embeddings', 'Props. 1-3, Prop. 6, Sec. 6.2')});
end
end
