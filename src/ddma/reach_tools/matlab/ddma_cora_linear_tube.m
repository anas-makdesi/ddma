function ddma_cora_linear_tube(infile, outfile)
% ddma_cora_linear_tube - CORA bridge of ddma.reach_tools.tubes.cora_linear_tube.
%
% Reads the JSON request (row-major A n x n, B n x m, C p x n; boxes x0lo/x0hi, ulo/uhi;
% horizon T; CORA options, e.g. linAlg = 'adaptive' with error), runs CORA's reach of
% linearSys from R0 = box X0 with the time-varying uncertain input U over [0, T], and
% writes the time interval and the interval hull of every time-interval output set
% (y = C x): t0, t1 (K values), lo, hi (K x p, row-major), plus ok, msg, version, time.
req = jsondecode(fileread(infile));
if isfield(req, 'cora') && ~isempty(req.cora)
    addpath(genpath(req.cora));
end
n = double(req.n); m = double(req.m); p = double(req.p);
out = struct('ok', false, 'msg', '', 'version', '?', 't0', [], 't1', [], ...
    'lo', [], 'hi', [], 'time', NaN);
try
    out.version = CORAVERSION;
catch
end
try
    A = reshape(double(req.A), n, n)';
    B = reshape(double(req.B), m, n)';
    C = reshape(double(req.C), n, p)';
    sys = linearSys('ddma_tube', A, B, [], C);
    params = struct();
    params.R0 = zonotope(interval(double(req.x0lo(:)), double(req.x0hi(:))));
    params.U = zonotope(interval(double(req.ulo(:)), double(req.uhi(:))));
    params.tFinal = double(req.T);
    opts = req.options;
    if isempty(opts)
        opts = struct();
    end
    fprintf('ddma_cora_linear_tube: n = %d, T = %g, %s\n', n, params.tFinal, jsonencode(opts));
    timer = tic;
    R = reach(sys, params, opts);
    out.time = toc(timer);
    fprintf('ddma_cora_linear_tube: reach took %.1f s\n', out.time);
    t0 = []; t1 = []; lo = zeros(0, p); hi = zeros(0, p);
    for b = 1:numel(R)
        S = R(b).timeInterval.set;
        T = R(b).timeInterval.time;
        for i = 1:numel(S)
            I = interval(S{i});
            t0(end+1) = infimum(T{i}); %#ok<AGROW>
            t1(end+1) = supremum(T{i}); %#ok<AGROW>
            lo(end+1, :) = infimum(I)'; %#ok<AGROW>
            hi(end+1, :) = supremum(I)'; %#ok<AGROW>
        end
    end
    [t0, order] = sort(t0);
    t1 = t1(order); lo = lo(order, :); hi = hi(order, :);
    loT = lo'; hiT = hi';
    out.t0 = t0; out.t1 = t1; out.lo = loT(:)'; out.hi = hiT(:)';
    out.ok = true;
catch err
    out.ok = false;
    out.msg = err.message;
end
fid = fopen(outfile, 'w');
fprintf(fid, '%s', jsonencode(out));
fclose(fid);
end
