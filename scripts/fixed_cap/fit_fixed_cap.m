function fit_fixed_cap(folder,k,scope,capOnly)
if nargin<4, capOnly=false; end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root,'third_party','cmodes','utils'),fullfile(root,'scripts','seed0'));
s=load(fullfile(folder,'input.mat'));
keys=readtable(fullfile(folder,'frame_keys.csv'),'TextType','string');
if strcmp(scope,'pilot')
    use=ismember(keys.scan_label,["sub-HC01","sub-STNoff01","sub-STNon01"]);
else
    assert(strcmp(scope,'cohort'));
    use=true(height(keys),1);
end
keys=keys(use,:); x=s.X(use,:);
scans=unique(keys.scan_label,'stable'); n=numel(scans);
nobs=zeros(1,n); data=cell(n,1);
for i=1:n
    mask=keys.scan_label==scans(i);
    nobs(i)=sum(mask); data{i}=x(mask,:);
end
data=dFC_pproc_normalize_data(data); x=vertcat(data{:});
assert(all(isfinite(x),'all') && all(std(x,0,2)>0));
out=fullfile(folder,sprintf('%s_K%d',scope,k));
assert(~isfolder(out),'Output already exists'); mkdir(out);
seeds=0:4; ve=nan(size(seeds)); best=-Inf;
for i=1:numel(seeds)
    rng(seeds(i),'twister');
    sol=dFC_utils_caps_kmeans(x,n,nobs,k,'correlation',500,5,'on','plus',statset('UseParallel',false));
    sol=sol.(sprintf('caps_%d',k));
    [~,~,ve(i),~]=dFC_utils_caps_variance_explained(sol);
    save(fullfile(out,sprintf('seed_%d.mat',seeds(i))),'sol');
    if ve(i)>best
        best=ve(i); winner=sol; bestSeed=seeds(i);
    end
end
winner=dFC_utils_caps_mapping_group_concat(x,winner,k);
winner=dFC_utils_caps_mapping_ss(data,winner,k);
if capOnly
    keys.CAP=double(winner.frame_index(:));
    writetable(keys,fullfile(out,'frame_labels.csv'));
    writematrix(winner.cap_T_map,fullfile(out,'cap_T_maps.csv'));
    save(fullfile(out,'result.mat'),'winner','seeds','ve','bestSeed','scans','nobs','k');
    return
end
p=pair_cmodes(winner.cap_T_map,winner.occ_prob_group,-0.65);
keys.CAP=double(winner.frame_index(:)); keys.Cmode=p.label_to_mode(keys.CAP);
keys.polarity=p.polarity(keys.CAP);
writetable(keys,fullfile(out,'frame_labels.csv'));
writetable(table(scans,nobs','VariableNames',{'scan_label','eligible_frames'}),fullfile(out,'scans.csv'));
writematrix(winner.occ_prob_sub,fullfile(out,'cap_occurrence_by_scan.csv'));
writematrix(winner.cap_T_map,fullfile(out,'cap_T_maps.csv'));
writetable(table(p.pairs(:,1),p.pairs(:,2),p.pair_r(:),p.occurrence(:),'VariableNames',{'CAP','antiCAP','spatial_r','occurrence'}),fullfile(out,'pairs.csv'));
save(fullfile(out,'result.mat'),'winner','p','seeds','ve','bestSeed','scans','nobs','k');
assert(isequal(vertcat(winner.frame_ind_sub{:}),winner.frame_index) && all(abs(sum(winner.occ_prob_sub,2)-1)<1e-9));
fprintf('%s K=%d, %d scans, %d frames, best seed %d VE %.5f; %d pairs\n',scope,k,n,height(keys),bestSeed,best,size(p.pairs,1));
end
