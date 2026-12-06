function out = ids(tag)
%IDS IDs of the benchmark entries, or of those carrying TAG (sorted cell array).
%   ddma.benchmarks.ids()            % all entries
%   ddma.benchmarks.ids('monotone')  % entries tagged 'monotone'
%   Same entries as Python's ddma.benchmarks.ids.
out = {'acc2d_l4dc', 'acc3d_adhs', 'acc3d_tac', 'lorenz_tac', 'scalar_map_tac', 'scalar_map_thesis'};
if nargin > 0
    keep = false(size(out));
    for k = 1:numel(out)
        b = ddma.benchmarks.entry(out{k});
        keep(k) = any(strcmp(b.tags, tag));
    end
    out = out(keep);
end
end
