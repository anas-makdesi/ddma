function c = emb_center(z_lo, z_hi, center)
%EMB_CENTER The centre of each box row: the midpoint, or a given point that must lie in it
%   (internal; Harapanahalli et al., ADHS 2024, Props. 5, 7).
if isempty(center)
    c = 0.5 * (z_lo + z_hi);
    return
end
c = repmat(double(center(:)'), size(z_lo, 1), 1);
if size(c, 2) ~= size(z_lo, 2)
    error('ddma:inclusion', 'the centre must have %d entries', size(z_lo, 2));
end
if any(c(:) < z_lo(:)) || any(c(:) > z_hi(:))
    error('ddma:inclusion', 'the centre must lie in the box (Prop. 5, 7)');
end
end
