function model = rc_model_handles(model)
%RC_MODEL_HANDLES The handles pair, output and step of a reduced model (internal); call again
%   after changing M, m, system or y_offset.
M = model.M; m = model.m(:)'; s = model.system; yo = model.y_offset(:)';
model.pair = @(x0) bsxfun(@plus, double(x0) * M', m);
model.output = @(xr) bsxfun(@plus, double(xr) * s.C', yo);
model.step = @(xr, u) bsxfun(@plus, double(xr) * s.A' + double(u) * s.B', s.c(:)');
end
