function id = next_id()
%NEXT_ID A new record identifier (internal). Copies of a record keep its id, so repeated
%   records in a guarantee chain are found by id, as Python finds them by identity.
persistent n
if isempty(n), n = 0; end
n = n + 1;
id = n;
end
