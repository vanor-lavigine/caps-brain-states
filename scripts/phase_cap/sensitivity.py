"""Stability and direct cross-method checks; no selection by clinical p-value."""
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
from train import ATLAS,OUT,ROOT,OLD,fit,unit,similarity,SEEDS
from evaluate import dynamics,delta,align,estimate,bh,weida_tables,group_tests,NETS

def main():
    folder=OUT/'sensitivity';folder.mkdir(exist_ok=True)
    keys={};occ=[];stab=[];clinical=[];pairs=[];profile=[];qc=[]
    cli=pd.read_csv(OLD/'results/seed1_motor/subject_clinical_table.csv')
    for atlas,run in ATLAS.items():
        seq=OUT/'state_sequences'/atlas
        keys[atlas]=pd.read_csv(seq/'relative_K4.csv.gz')
    A,S=keys.values()
    pd.testing.assert_frame_equal(A[['session_id','subject_id','original_frame']],S[['session_id','subject_id','original_frame']])
    AtoS=align(A.phase_cap_label,S.phase_cap_label)
    for atlas,run in ATLAS.items():
        d=keys[atlas].copy();orig=d.phase_cap_label.to_numpy();who=d.subject_id.to_numpy()
        src,dst=(1,3) if atlas=='AAL94' else (AtoS[1],AtoS[3])
        seq=OUT/'state_sequences'/atlas
        x=np.concatenate([np.exp(1j*np.load(OUT/'phase_matrices'/atlas/(s+'.npz'))['phase']) for s in d.session_id.unique()]).astype(np.complex64)
        net=pd.read_csv(OLD/'results'/run/'phase/network_membership.csv').set_index('ROI').network
        variants={}
        for file in sorted(seq.glob('*.csv.gz')):
            tag=file.name.split('.')[0]; dat=pd.read_csv(file); labels=dat.phase_cap_label.to_numpy()
            k=int(tag.rsplit('K',1)[1])
            centers=np.load(OUT/'clustering'/atlas/(tag+'.npz'))
            nets=net.reindex(centers['roi']).fillna('deep').values
            for i,row in enumerate(np.exp(1j*centers['phase'])):
                for n in sorted(set(nets)):
                    val=row[nets==n].mean()*row[0].conj()
                    profile.append((atlas,tag,i+1,n,np.angle(val),abs(val)))
            byscan=pd.crosstab(dat.session_id,dat.phase_cap_label,normalize='index')
            for s,row in byscan.iterrows():
                for i,v in row.items():occ.append((atlas,tag,s,i,v))
            other='Schaefer400' if atlas=='AAL94' else 'AAL94'
            otherlab=pd.read_csv(OUT/'state_sequences'/other/file.name).phase_cap_label
            stab.append((atlas,tag,adjusted_rand_score(orig,labels),adjusted_rand_score(labels,otherlab),byscan.std().mean(),byscan.min().min(),byscan.max().max()))
            if k==4:variants[tag]=(labels,np.ones(len(d),bool))
        for seed in SEEDS:
            c,lab,h=fit(x,4,True,np.ones(len(x)),seed)
            variants['relative_seed_'+str(seed)]=(lab+1,np.ones(len(d),bool))
        variants['main_trim_edges']=(orig,~d.edge)
        variants['main_quality_screen']=(orig,~(d.edge|d.low_quality)&(d.previous_qc==1))
        for variant,(labs,mask) in variants.items():
            mapping=align(orig,labs);edge=f'{mapping[src]}->{mapping[dst]}'
            f=d.loc[mask].copy();f['label']=labs[np.asarray(mask)]
            measures=dynamics(f,'label');delta_x=delta(measures,'TP',edge,cli)
            est=estimate(delta_x,cli.gait_rate);valid=np.isfinite(delta_x)&np.isfinite(cli.gait_rate)
            if valid.sum()>4 and np.ptp(delta_x[valid])>0:
                xx=delta_x[valid];yy=cli.gait_rate.to_numpy()[valid];ii=np.arange(len(xx))
                loo=[stats.spearmanr(xx[ii!=j],yy[ii!=j]).statistic for j in ii]
                def partial(z):
                    z=stats.rankdata(z);design=np.column_stack([np.ones(len(z)),z])
                    def residual(a):
                        r=stats.rankdata(a);return r-design@np.linalg.lstsq(design,r,rcond=None)[0]
                    return np.corrcoef(residual(xx),residual(yy))[0,1]
                lens=f.groupby(f.session_id.str.lower()).size()
                lensdiff=lens.loc[cli.ON_scan.str.lower()].values-lens.loc[cli.OFF_scan.str.lower()].values
                est.update(loo_min=min(loo),loo_max=max(loo),zero_delta=sum(xx==0),baseline_partial=partial(cli.gait_OFF[valid]),length_partial=partial(lensdiff[valid]))
            clinical.append(dict(atlas=atlas,variant=variant,edge=edge,**est))
        # Edge occupancy and between-condition contrasts on conditional probabilities of WEiDA correspondence.
        we=weida_tables(d)
        scans=[]
        for scan,g in we.groupby('session_id'):
            for w in range(1,5):
                for p in range(1,5):
                    m=g.W==w;v=np.mean(g.loc[m,'phase_cap_label']==p) if m.any() else np.nan
                    scans.append((scan,g.subject_id.iloc[0],g.condition.iloc[0],len(g),'P_given_W',f'{w}->{p}',v))
        group_tests(pd.DataFrame(scans,columns=['scan','person','condition','frames','metric','state','value'])).to_csv(OUT/'weida_comparison'/atlas/'condition_differences.csv',index=False)
        old=pd.read_csv(OLD/'results'/run/'cohort_K4/frame_labels.csv').rename(columns={'scan_label':'session_id','raw_index0':'original_frame','CAP':'B'})
        common=we.merge(old[['session_id','original_frame','B']],on=['session_id','original_frame'],validate='one_to_one')
        vals={};pedge=f'{src}->{dst}'
        for method,col in [('Phase','phase_cap_label'),('BOLD','B'),('WEiDA','W')]:
            mapping=align(common.phase_cap_label,common[col])
            edge=f'{mapping[src]}->{mapping[dst]}'
            e=delta(dynamics(common,col),'TP',edge,cli)
            vals[method]=e
            if method!='Phase':
                pairs.append(dict(atlas=atlas,test='discovered gait edge',phase=pedge,reference=method,reference_edge=edge,**estimate(vals['Phase'],cli.gait_rate,e)))
        # Compare network phase organization also for BOLD labels on exactly the same frames.
        mask=d.merge(common[['session_id','original_frame']].assign(ok=True),how='left',on=['session_id','original_frame']).ok.eq(True).values
        z=x[mask];nm=net.reindex(np.load(OUT/'clustering'/atlas/'relative_K4.npz')['roi']).values
        nz=np.stack([z[:,nm==n].mean(1) for n in NETS],axis=1)
        edges=np.triu_indices(7,1);v=(nz[:,edges[0]]*nz[:,edges[1]].conj()).real
        features=[]
        for col in ['W','B','phase_cap_label']:
            for i in range(1,5):features.append(v[common[col].values==i].mean(0)-v.mean(0))
        tags=[m+str(i) for m in ['W','B','P'] for i in range(1,5)]
        pd.DataFrame(np.corrcoef(features),index=tags,columns=tags).to_csv(folder/(atlas+'_three_method_networks.csv'))
        bnet=pd.read_csv(OLD/'results'/run/'phase/network_membership.csv').set_index('ROI').network
        for scan,g in d.groupby('session_id'):
            qc.append((atlas,scan,g.condition.iloc[0],len(g),g.edge.sum(),g.low_quality.sum(),g.previous_qc.sum(),g.phase_distance.mean()))
    pd.DataFrame(qc,columns=['atlas','scan','condition','frames','edge','low','qc_pass','mean_distance']).to_csv(folder/'scan_quality.csv',index=False)
    pd.DataFrame(occ,columns=['atlas','variant','scan','state','FO']).to_csv(folder/'occupancy_all_fits.csv',index=False)
    pd.DataFrame(profile,columns=['atlas','variant','state','network','phase_rel_first_ROI','within_template_resultant']).to_csv(folder/'network_all_fits.csv',index=False)
    pd.DataFrame(stab,columns=['atlas','variant','ARI_to_primary','ARI_across_atlases','mean_between_scan_FO_sd','min_scan_FO','max_scan_FO']).to_csv(folder/'stability.csv',index=False)
    pd.DataFrame(clinical).to_csv(folder/'discovered_edge_checks.csv',index=False)
    pairs=pd.DataFrame(pairs);pairs['q_difference']=bh(pairs.diff_p);pairs.to_csv(folder/'gait_edge_paired_differences.csv',index=False)
    t=pd.concat([pd.read_csv(OUT/'motor_associations'/a/'associations.csv').assign(atlas=a) for a in ATLAS])
    t['q_both_atlases']=bh(t.p);t['perm_q_both_atlases']=bh(t.perm)
    t.to_csv(folder/'motor_joint_FDR.csv',index=False)
    (folder/'atlas_state_matching.json').write_text(json.dumps({str(k):int(v) for k,v in AtoS.items()}))

if __name__=='__main__':
    with threadpool_limits(limits=3):main()
