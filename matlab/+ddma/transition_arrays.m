function [X, U, Xnext] = transition_arrays(D)
%TRANSITION_ARRAYS The arrays X, U, Xnext of a ddma.transition_data struct (roadmap M1.4).
%   Errors for output-only data (no exact states): no ddma method learns from it yet
%   (roadmap M4). Same as the Python TransitionData.arrays().
if ~isstruct(D) || ~isfield(D, 'type') || ~strcmp(D.type, 'transition_data')
    error('ddma:transition_arrays', 'expected a ddma.transition_data struct');
end
if ~D.has_states
    error('ddma:transition_arrays', ['these transitions hold measured outputs only ' ...
        '(output-only data, no exact states); no ddma method learns from them yet (roadmap M4)']);
end
X = D.states; U = D.inputs; Xnext = D.successors;
end
