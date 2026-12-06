function g = guarantee(claim, varargin)
%GUARANTEE One claim, its assumptions, confidence and sources (roadmap M1.1).
%   g = ddma.guarantee(claim, 'assumptions', {a1, ...}, 'confidence', 1, 'sources',
%   {c1, ...}, 'status', '', 'depends_on', {g1, ...}, 'note', '', 'results', {}).
%   results: theory-register IDs the claim rests on (docs/theory/index.md), e.g. {'R-0002'}.
%   status defaults to 'published' with sources and 'new_unproven' without, when it or an
%   assumption cites a new result of the theory register, or when any
%   guarantee it depends on is 'new_unproven' (a result is only as proven as its weakest
%   step). A published guarantee needs a source. Python ddma.core.Guarantee; ddma.overall_confidence and
%   ddma.is_conditional combine the chain.
d = struct('assumptions', {{}}, 'confidence', 1, 'sources', {{}}, 'status', '', ...
           'depends_on', {{}}, 'note', '', 'results', {{}});
o = ddma.internal.name_values(d, varargin);
o.results = ddma.internal.result_ids(o.results);
weak = false;
for k = 1:numel(o.depends_on)
    G = ddma.internal.guarantee_chain(o.depends_on{k});
    weak = weak || any(cellfun(@(x) strcmp(x.status, 'new_unproven'), G));
end
cited = o.results;
for k = 1:numel(o.assumptions)
    if isfield(o.assumptions{k}, 'results'), cited = [cited, o.assumptions{k}.results]; end %#ok<AGROW>
end
weak = weak || any(ismember(cited, ddma.internal.new_results()));
if isempty(o.status)
    if isempty(o.sources) || weak, o.status = 'new_unproven'; else, o.status = 'published'; end
end
if strcmp(o.status, 'published') && weak
    error('ddma:guarantee', 'a guarantee that rests on an unproven one cannot be published');
end
if ~any(strcmp(o.status, {'published', 'new_unproven'}))
    error('ddma:guarantee', 'status must be ''published'' or ''new_unproven''');
end
if strcmp(o.status, 'published') && isempty(o.sources)
    error('ddma:guarantee', 'a published guarantee needs at least one source');
end
if ~(o.confidence >= 0 && o.confidence <= 1)
    error('ddma:guarantee', 'confidence must lie in [0, 1]');
end
g = struct('type', 'guarantee', 'claim', claim, 'assumptions', {o.assumptions(:)'}, ...
           'confidence', double(o.confidence), 'sources', {o.sources(:)'}, ...
           'status', o.status, 'depends_on', {o.depends_on(:)'}, 'note', o.note, ...
           'results', {o.results}, 'id', ddma.internal.next_id());
end
