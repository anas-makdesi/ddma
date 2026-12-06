function B = box(lo, hi)
%BOX The closed box [lo, hi] as a core set record (roadmap M1.1).
%   B = ddma.box(lo, hi): struct with type 'box', row vectors lo and hi, and handles
%   contains(x) (one logical per row of x), sample(n) (n uniform points) and box_hull().
%   Same as the Python ddma.core.Box (to_dict: type, lo, hi).
lo = double(lo(:)'); hi = double(hi(:)');
if numel(lo) ~= numel(hi), error('ddma:box', 'lo and hi must have the same size'); end
if any(lo > hi), error('ddma:box', 'box bounds must satisfy lo <= hi'); end
B = struct('type', 'box', 'lo', lo, 'hi', hi, 'dim', numel(lo));
B.contains = @(x) all(bsxfun(@ge, x, lo) & bsxfun(@le, x, hi), 2);
B.sample = @(n) bsxfun(@plus, lo, bsxfun(@times, rand(n, numel(lo)), hi - lo));
B.box_hull = @() ddma.box(lo, hi);
end
