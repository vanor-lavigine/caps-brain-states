function result = pair_cmodes(maps,occurrence,cutoff)
% Independent implementation of the sign convention in Gutierrez-Barragan Fig. 1.
% Rows are signed CAP maps on identical features; occurrence is in [0,1].
validateattributes(maps,{'double','single'},{'2d','real','finite','nonempty'});
k = size(maps,1);
validateattributes(occurrence,{'numeric'},{'vector','numel',k,'real','finite','>=',0,'<=',1});
validateattributes(cutoff,{'numeric'},{'scalar','real','finite','>=',-1,'<',0});
if k < 2 || size(maps,2)<3 || any(std(maps,0,2)==0)
    error('pair_cmodes:InvalidMaps','Supply at least two nonconstant CAPs and three spatial features.');
end
occurrence = double(occurrence(:));
if abs(sum(occurrence)-1)>1e-6
    error('pair_cmodes:Occurrence','Occurrence must sum to one across the full set of CAPs.');
end
r = corr(double(maps'));
% Accept only unique mutual minima on the original matrix. Never force leftover pairs.
search = r;
search(1:k+1:end) = Inf;
best = zeros(k,1);
for i=1:k
    candidates = find(abs(search(i,:)-min(search(i,:))) <= 1e-12);
    if isscalar(candidates) && search(i,candidates)<cutoff
        best(i)=candidates;
    end
end
pairs=zeros(0,2);
for i=1:k
    j=best(i);
    if j>i && best(j)==i
        if occurrence(j)>occurrence(i)
            pairs(end+1,:)=[j i];
        else
            pairs(end+1,:)=[i j];
        end
    end
end
total=occurrence(pairs(:,1))+occurrence(pairs(:,2));
[~,order]=sortrows([-total,pairs(:,1)],[1 2]);
pairs=pairs(order,:);
result.pairs=pairs;
result.occurrence=total(order);
result.correlation_matrix=r;
result.pair_r=r(sub2ind([k k],pairs(:,1),pairs(:,2)));
result.maps=(maps(pairs(:,1),:)-maps(pairs(:,2),:))/2;
result.label_to_mode=zeros(k,1);
result.polarity=zeros(k,1);
for m=1:size(pairs,1)
    result.label_to_mode(pairs(m,:))=m;
    result.polarity(pairs(m,:))=[1;-1];
end
result.unpaired=find(result.label_to_mode==0);
end
