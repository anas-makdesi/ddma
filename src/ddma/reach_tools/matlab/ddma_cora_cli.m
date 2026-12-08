function ddma_cora_cli(infile, outfile)
% ddma_cora_cli - file interface of ddma_cora_box_images for `matlab -batch` (used by
%    ddma.reach_tools.CORAOracle when the MATLAB Engine for Python is not available).
%    The request holds row-major flattened arrays lo, hi (k x n) and ulo, uhi (k x m).
req = jsondecode(fileread(infile));
if isfield(req, 'cora') && ~isempty(req.cora)
    addpath(genpath(req.cora));
end
k = double(req.k); n = double(req.n); m = double(req.m);
lo = reshape(double(req.lo), n, k)'; hi = reshape(double(req.hi), n, k)';
ulo = reshape(double(req.ulo), m, k)'; uhi = reshape(double(req.uhi), m, k)';
opts = req.options;
if isempty(opts)
    opts = struct();
end
[ylo, yhi, ok, msg] = ddma_cora_box_images(req.name, req.fun, n, m, lo, hi, ulo, uhi, ...
    double(req.tau), opts);
yloT = ylo'; yhiT = yhi';
out = struct('lo', {yloT(:)'}, 'hi', {yhiT(:)'}, 'ok', {double(ok(:)')}, 'msg', msg, ...
    'version', CORAVERSION);
fid = fopen(outfile, 'w');
fprintf(fid, '%s', jsonencode(out));
fclose(fid);
end
