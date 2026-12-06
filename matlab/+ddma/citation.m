function c = citation(key, location)
%CITATION Where something is proven: a key of docs/references.bib and the place (M1.1).
if nargin < 2, location = ''; end
c = struct('key', key, 'location', location);
end
