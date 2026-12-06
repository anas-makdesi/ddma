function S = index_set(n)
%INDEX_SET The finite set {0, ..., n-1} of cell indices as a core set record (M1.1).
%   S = ddma.index_set(n): struct with type 'index_set' and n. Indices are 0-based, as the
%   flat cell indices of the Python ddma.core.IndexSet (C order); MATLAB abstractions number
%   cells 1-based in column-major order, so the record only fixes the count.
S = struct('type', 'index_set', 'n', double(n));
end
