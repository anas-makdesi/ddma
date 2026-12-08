function S = box_image(G, B)
%BOX_IMAGE The image {G x : x in B} of a box B under a k x n matrix G (a set record).
%   S = ddma.box_image(G, B): the abstract initial set W' X0 of a reduced model
%   (ddma.balanced_truncation). Fields type 'box_image', G, box, dim (k); handles
%   box_hull() (the smallest box containing the image: interval arithmetic, exact for one
%   matrix), contains(x, tol) (one logical per row: a linear feasibility problem,
%   |G x0 - x| <= tol + 1e-5 |x| with x0 in B, as Python's allclose; tol default 1e-9;
%   needs an LP solver: Octave's glpk or MATLAB's linprog, Optimization Toolbox) and sample(n) (images of uniform
%   points of B). Python ddma.reduction.BoxImage.
if ~(isstruct(B) && strcmp(B.type, 'box')), error('ddma:box_image', 'B must be a ddma.box'); end
if size(G, 2) ~= B.dim, error('ddma:box_image', 'G must have %d columns', B.dim); end
S = struct('type', 'box_image', 'G', double(G), 'box', B, 'dim', size(G, 1));
S.box_hull = @() hull(G, B);
S.contains = @(x, varargin) contains_rows(G, B, x, varargin{:});
S.sample = @(n) B.sample(n) * G';
end

function H = hull(G, B)
c = (B.lo + B.hi) / 2; r = (B.hi - B.lo) / 2;
mid = c * G'; rad = r * abs(G)';
H = ddma.box(mid - rad, mid + rad);
end

function tf = contains_rows(G, B, x, tol)
if nargin < 4, tol = 1e-9; end
if size(x, 2) ~= size(G, 1)
    error('ddma:box_image', 'points must have %d coordinates', size(G, 1));
end
tf = false(size(x, 1), 1);
c = zeros(size(G, 2), 1);
for i = 1:size(x, 1)
    y = x(i, :)';
    slack = tol + 1e-12 * abs(y);  % near-equality, as Python's A_eq
    [x0, ok] = ddma.internal.lp_solve(c, [G; -G], [y + slack; -y + slack], B.lo', B.hi');
    % as Python's np.allclose(G x0, y, atol=tol): absolute tol plus 1e-5 relative
    tf(i) = ok && all(abs(G * x0 - y) <= tol + 1e-5 * abs(y)) && all(x0' >= B.lo - tol) && ...
        all(x0' <= B.hi + tol);
end
end
