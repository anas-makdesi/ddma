function g = envelope_guarantee(E)
%ENVELOPE_GUARANTEE What a safe envelope is worth (roadmap M1.1): 'controlled_invariance'.
%   For ddma.monotone_envelope: IFAC 2026 controlled invariant sets, Thm. 1 with Prop. 3.
%   For ddma.embedding_envelope: IFAC 2026 embeddings, Props. 1-3, Prop. 6; with a
%   disturbance (E.disturbed) it is a ddma extension of the source, new, unproven (R-0018).
%   A monotone envelope with a sign other than +1 also cites R-0019 (thesis Sec. 2.4).
%   Python MonotoneEnvelope.guarantee, BoxEnvelope.guarantee.
c = ddma.claim('controlled_invariance');
w = ddma.assumption('disturbance_bounds', 'statement', 'w in W = [w_lo, w_hi] at every step');
if strcmp(E.kind, 'monotone')
    m = ddma.assumption('monotone', 'statement', ...
        'f is monotone with the coordinate flips state_signs, input_signs', ...
        'parameters', struct('state_signs', E.state_signs, 'input_signs', E.input_signs, ...
        'u_lo', E.u_lo, 'u_hi', E.u_hi));
    src = {ddma.citation('makdesi2026synthesis', 'Thm. 1, Prop. 3')};
    note = ''; ids = {};
    if any([E.state_signs(:); E.input_signs(:)] ~= 1)
        src{end + 1} = ddma.citation('makdesi2023thesis', 'Sec. 2.4');
        note = ddma.internal.sign_flips_note(); ids = {'R-0019'};
    end
    g = ddma.guarantee(c, 'assumptions', {m, w}, 'sources', src, 'note', note, 'results', ids);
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
