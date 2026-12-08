function sigma = emb_permutation(permutation, d)
%EMB_PERMUTATION The order sigma of the coordinates (1-based; default 1:d) (internal).
if isempty(permutation), sigma = 1:d; return, end
sigma = double(permutation(:)');
if ~isequal(sort(sigma), 1:d)
    error('ddma:inclusion', 'the permutation must order 1..%d, got %s', d, mat2str(sigma));
end
end
