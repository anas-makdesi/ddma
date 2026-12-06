function S = index_set(n)
%INDEX_SET The finite set {0, ..., n-1} of cell indices as a core set record (M1.1).
%   S = ddma.index_set(n): struct with type 'index_set' and n. Indices are 0-based, as the
%   flat cell indices of the Python ddma.core.IndexSet (C order); MATLAB abstractions number
%   cells 1-based in column-major order, so the record fixes the count; its handles
%   contains(q) and sample(k) (k x 1) work on the 1-based indices 1..n.
S = struct('type', 'index_set', 'n', double(n));
% capabilities on MATLAB's 1-based indices 1..n (M1.1b)
S.contains = @(q) q >= 1 & q <= n & q == round(q);
S.sample = @(k) ddma.internal.rand_int(1, n, k, 1);
end
