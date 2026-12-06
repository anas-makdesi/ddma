function S = box_dynamics(successor_box, name)
%BOX_DYNAMICS A model of the model contract (roadmap M1.2), box form.
%   S = ddma.box_dynamics(@(xlo, xhi, ulo, uhi) ...) wraps a handle that returns, for k
%   rows of box pairs, [lo, hi] (k x nx) containing every successor x+ of every x in
%   [xlo, xhi] under every u in [ulo, uhi] (the known part g and the disturbance
%   included). S can be passed to ddma.abstraction in place of a fitted map: the boxes are
%   evaluated in MATLAB and clipped to the state partition (the generic path). ddma does
%   not know why the boxes contain the successors, so ddma.model_guarantee(S) is
%   new_unproven. name: optional label. Python: any object with successor_box
%   (ddma.core.BoxDynamics).
if nargin < 2 || isempty(name), name = 'user'; end
if ~isa(successor_box, 'function_handle')
    error('ddma:box_dynamics', 'successor_box must be a function handle');
end
S = struct('model', name, 'successor_box', successor_box);
end
