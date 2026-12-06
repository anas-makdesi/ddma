function g = guarantee(claim, varargin)
%GUARANTEE One claim, its assumptions, confidence and sources (roadmap M1.1).
%   g = ddma.guarantee(claim, 'assumptions', {a1, ...}, 'confidence', 1, 'sources',
%   {c1, ...}, 'status', '', 'depends_on', {g1, ...}, 'note', '').
%   status defaults to 'published' with sources and 'new_unproven' without. A published
%   guarantee needs a source. Python ddma.core.Guarantee; ddma.overall_confidence and
%   ddma.is_conditional combine the chain.
d = struct('assumptions', {{}}, 'confidence', 1, 'sources', {{}}, 'status', '', ...
           'depends_on', {{}}, 'note', '');
o = ddma.internal.name_values(d, varargin);
if isempty(o.status)
    if isempty(o.sources), o.status = 'new_unproven'; else, o.status = 'published'; end
end
if ~any(strcmp(o.status, {'published', 'new_unproven'}))
    error('ddma:guarantee', 'status must be ''published'' or ''new_unproven''');
end
if strcmp(o.status, 'published') && isempty(o.sources)
    error('ddma:guarantee', 'a published guarantee needs at least one source');
end
if o.confidence < 0 || o.confidence > 1
    error('ddma:guarantee', 'confidence must lie in [0, 1]');
end
g = struct('type', 'guarantee', 'claim', claim, 'assumptions', {o.assumptions(:)'}, ...
           'confidence', double(o.confidence), 'sources', {o.sources(:)'}, ...
           'status', o.status, 'depends_on', {o.depends_on(:)'}, 'note', o.note);
end
