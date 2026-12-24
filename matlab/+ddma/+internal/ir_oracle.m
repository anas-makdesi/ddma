function O = ir_oracle(name, sources, box_image, asm)
%IR_ORACLE A successor oracle struct (internal; Python ddma.oracles.SuccessorOracle).
%   Fields type 'successor_oracle', name, sources, box_image(lo, hi, u) -> [ylo, yhi] (k x n
%   rows), successor_box(xlo, xhi, ulo, uhi) (the input box must be a point), assumption and
%   guarantee: model containment of one answer under the assumption (Python
%   oracle_guarantee).
O = struct('type', 'successor_oracle', 'name', name, 'sources', {sources});
O.box_image = box_image;
O.margin = 1e-12;   % every box is widened by it (ir_util 'widen'; Python MARGIN)
O.successor_box = @(varargin) point_input(box_image, varargin{:});
O.assumption = asm;
O.guarantee = ddma.guarantee(ddma.claim('model_containment'), 'assumptions', {asm}, ...
    'sources', sources, 'note', ...
    sprintf('successor oracle %s; floating point, not outward-rounded', name));
end

function [ylo, yhi] = point_input(box_image, xlo, xhi, ulo, uhi)
if nargin < 5, uhi = []; end
if nargin >= 5 && ~isempty(ulo) && ~isempty(uhi) && any(ulo(:) ~= uhi(:))
    error('ddma:successor_oracle', ['the control input must be a point (u_lo == u_hi); ' ...
          'put uncertain inputs in the disturbance box W']);
end
if nargin < 4, ulo = []; end
[ylo, yhi] = box_image(xlo, xhi, ulo);
end
