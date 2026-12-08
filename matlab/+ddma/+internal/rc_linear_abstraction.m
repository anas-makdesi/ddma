function A = rc_linear_abstraction(Am, Bm, c, w_lo, w_hi, edges, inputs, origin)
%RC_LINEAR_ABSTRACTION Grid abstraction of x+ = A x + B u + c + [w_lo, w_hi] with the exact
%   Jacobian, 2 points per axis (internal; Python reduced_control._linear_image with
%   build_jacobian_bound_abstraction).
c = double(c(:)');
f = @(x, u) bsxfun(@plus, x * Am' + u * Bm', c);
A = ddma.build_jacobian_bound_abstraction(f, Am, Am, edges, double(inputs), 'w_lo', w_lo, ...
    'w_hi', w_hi, 'points_per_axis', 2, 'origin', origin, 'certified', true);
end
