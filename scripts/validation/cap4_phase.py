"""Measure relative phase on the continuous scan before indexing frozen CAP frames."""
from pathlib import Path
import hashlib, json, sys, itertools
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import scipy
from scipy import signal, stats
from scipy.io import loadmat

root=Path(__file__).resolve().parents[2]
out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=False)
seed=root/'logs/seed0_20261201T205419_0fb24094'
fixed=root/'results/fixed_20261201T211429'
w=root.parent/'WEiDA_105_作者全流程_20261201'
im=w/'imaging'
paths=[seed/'cohort.csv',seed/'frame_alignment.csv',fixed/'cohort_K4/frame_labels.csv',im/'author105_overlap.mat',im/'author105_dbs.mat',im/'input_manifest_dbs.csv',w/'clinical/paired_inputs_pseudonyms.csv',im/'inputs_dbs.mat',root.parent/'WEiDA-raw-audit-private-20261116/own_pipeline_20261116/AAL1ctx_MNI.csv']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
window_run=Path(sys.argv[2]) if len(sys.argv)>2 else None
if window_run:
    paths[2]=window_run/'cohort_K4/frame_labels.csv'
    paths.append(window_run/'frame_keys.csv')
cohort=pd.read_csv(paths[0]).set_index('scan_label')
alignment=pd.read_csv(paths[1])
labels=pd.read_csv(paths[2]); assert labels.scan_label.nunique()==65
if window_run:
    keys=pd.read_csv(paths[-1]);pd.testing.assert_frame_equal(keys,labels[keys.columns])
else:
    assert len(labels)==11675
weights=loadmat(paths[3])['FN_AAL']
wd=loadmat(paths[4],variable_names=['IDX','Time_all','scan_fo'])
wm=pd.read_csv(paths[5])
clinical=pd.read_csv(paths[6]).set_index('OFF_scan')
wx=loadmat(paths[7])['ts_cell']
names=pd.read_csv(paths[8]).sort_values('Intensity').Name.tolist()
network=weights.argmax(axis=0)
assert ((weights==weights.max(axis=0)).sum(axis=0)==1).all() and (weights.max(axis=0)>0).all()
netnames=['VIS','SM','DA','VA','LIM','FPC','DMN']
schaefer=len(sys.argv)>3 and sys.argv[3]=='schaefer400'
if schaefer:
    cache=root/'derivatives/schaefer400'
    names=(cache/'rois_labels.txt').read_text().splitlines()
    netcodes=['Vis','SomMot','DorsAttn','SalVentAttn','Limbic','Cont','Default']
    network=np.array([netcodes.index(name.split('_')[1]) for name in names])
pd.DataFrame(dict(ROI=names,network=[netnames[i] for i in network])).to_csv(out/'network_membership.csv',index=False)
num_draws=9999; rng=np.random.default_rng(20261202)
b,a=signal.butter(2,[.04,.07],fs=1/2.1,btype='bandpass')
rows=[];profiles=[];checks=[]; frames=[]
null={}; obs={}; cnt={}
def within(z):
    n=z.shape[1]
    return (abs(z.sum(axis=1))**2-n)/(n*(n-1))
for n,r in enumerate(wm.itertuples(),1):
    info=cohort.loc[r.scan]; path=root/'derivatives/verified_AAL1PD25'/(info.aal94_sha256+'.csv')
    if schaefer:
        path=cache/(r.scan+'_BOLD_schaefer400x7_T1w_basic36_sm6.csv')
        expected=pd.read_csv(window_run/'inputs.csv').set_index('scan').at[r.scan,'sha256']
    else:
        expected=info.aal94_sha256
    assert sha(path)==expected
    data=pd.read_csv(path)[names].to_numpy(); t=len(data)
    assert data.shape==(r.frames,len(names))
    delta=np.nan if schaefer else np.max(abs(data-wx[n-1,0].T))
    lab=labels[labels.scan_label==r.scan]; ix=lab.raw_index0.to_numpy()-r.source_index_zero_based_start
    al=alignment.query('scan_label==@r.scan').sort_values('raw_index0')
    if not window_run:
        np.testing.assert_array_equal(lab.raw_index0,al.loc[al.frame_eligible==1,'raw_index0'])
    np.testing.assert_array_equal(al.loc[al.parcel_row0.notna(),'raw_index0'],np.arange(t)+r.source_index_zero_based_start)
    assert min(ix)>=0 and max(ix)<t
    filt=signal.filtfilt(b,a,signal.detrend(data,axis=0),axis=0,padlen=12)
    analytic=signal.hilbert(filt,axis=0)
    assert np.all(np.abs(analytic)>0)
    z=analytic/np.abs(analytic)
    means=np.column_stack([z[:,network==j].mean(axis=1) for j in range(7)])
    edges=list(itertools.combinations(range(7),2))
    ep=np.column_stack([(means[:,i]*means[:,j].conj()).real for i,j in edges])
    vis=z[:,network==0]; smva=z[:,np.isin(network,[1,3])]
    cross=(vis.mean(axis=1)*smva.mean(axis=1).conj()).real
    sep=(within(vis)+within(smva))/2-cross
    assert np.all(abs(cross)<=1+1e-9) and np.max(abs(sep))<=2+1e-9
    wseq=wd['IDX'].ravel()[wd['Time_all'][0]==n].astype(int)
    np.testing.assert_allclose(np.bincount(wseq,minlength=5)[1:]/t,wd['scan_fo'][n-1])
    y=lab.CAP.to_numpy(); target=(wseq[ix]==2)
    frames.append(pd.DataFrame(dict(scan=r.scan,raw_frame=lab.raw_index0,CAP=y,reference_state=wseq[ix],cross_cos=cross[ix],phase_separation=sep[ix])))
    draws=rng.integers(len(ix) if window_run else t,size=num_draws)
    modes=[('all',np.ones(len(ix),bool)),('trim12', (ix>=12)&(ix<t-12))]
    if window_run:
        modes.append(('qc',lab.raw_index0.isin(al.loc[al.frame_eligible==1,'raw_index0']).values))
    for mode,mask in modes:
        baseix=ix[mask]
        for state in ['CAP1','CAP2','CAP3','CAP4','W2']:
            keep=mask&(target if state=='W2' else y==int(state[-1]))
            take=ix[keep]
            if len(take)<2:
                rows.append(dict(scan=r.scan,person=info.subject_id,condition=info.condition,mode=mode,state=state,n=len(take),cross_cos=np.nan,separation=np.nan,excess=np.nan,FO=len(take)/len(baseix)))
                continue
            rows.append(dict(scan=r.scan,person=info.subject_id,condition=info.condition,mode=mode,state=state,n=len(take),cross_cos=cross[take].mean(),separation=sep[take].mean(),excess=sep[take].mean()-sep[baseix].mean(),FO=len(take)/len(baseix)))
            if mode!='all': continue
            pr=ep[take].mean(axis=0)-ep[baseix].mean(axis=0)
            profiles.append(dict(scan=r.scan,person=info.subject_id,condition=info.condition,state=state,**{netnames[i]+'_'+netnames[j]:v for (i,j),v in zip(edges,pr)}))
            # Rotate the continuous relative-phase metric against fixed original CAP timestamps.
            # For reference overlap, shift the independent WEiDA label train on the same scan.
            shift=np.arange(t)[:,None]
            tests={'separation_excess':sep}
            if state!='W2': tests['W2_enrichment']=(wseq==2).astype(float)
            for name,series in tests.items():
                if window_run:
                    window=series[ix]
                    rotations=(np.arange(len(ix))[:,None]+np.flatnonzero(keep))%len(ix)
                    rot=window[rotations].mean(axis=1)-window.mean()
                else:
                    rot=series[(shift+take)%t].mean(axis=1)-series[(shift+baseix)%t].mean(axis=1)
                weight=.5 if info.condition!='CONTROL' else 1.
                key=(name,state)
                null[key]=null.get(key,0)+weight*rot[draws]
                obs[key]=obs.get(key,0)+weight*rot[0];cnt[key]=cnt.get(key,0)+weight
    checks.append(dict(scan=r.scan,sha=expected,frames=t,eligible=len(ix),raw_amplitude_diff_vs_weida=delta))
pd.concat(frames).to_csv(out/'frame_phase.csv',index=False)
measure=pd.DataFrame(rows);measure.to_csv(out/'scan_phase.csv',index=False)
pd.DataFrame(checks).to_csv(out/'input_checks.csv',index=False)
pr=pd.DataFrame(profiles);pr.to_csv(out/'network_profiles.csv',index=False)
def save(df,groups,name):
    df['q']=np.nan
    for _,g in df.groupby(groups):
        p=g.p.dropna()
        if len(p): df.loc[p.index,'q']=stats.false_discovery_control(p)
    df.to_csv(out/name,index=False)
    return df
summary=[]
for (method,state),val in obs.items():
    key=(method,state);v=null[key]/cnt[key];real=val/cnt[key]
    center=np.mean(v)
    p=(1+np.count_nonzero(abs(v-center)>=abs(real-center)-1e-14))/(1+num_draws)
    summary.append(dict(metric=method,state=state,family='reference' if state=='W2' else 'CAP',excess=real,p=p))
save(pd.DataFrame(summary),['metric','family'],'shift_tests.csv')
tests=[];gtests=[]
for (mode,state),g in measure.groupby(['mode','state']):
    subsets={c:h.set_index('person') for c,h in g.groupby('condition')}
    for col in ['separation','excess','cross_cos','FO']:
        for contrast,c0,c1 in [('OFF-HC','CONTROL','OFF'),('ON-OFF','OFF','ON'),('ON-HC','CONTROL','ON')]:
            aa=subsets[c0].dropna(subset=[col]);bb=subsets[c1].dropna(subset=[col]);paired=c0=='OFF'
            if paired:
                aa,bb=aa.align(bb,join='inner',axis=0)
            x=aa[col].values;y=bb[col].values
            result=stats.ttest_rel(y,x) if paired else stats.ttest_ind(y,x,equal_var=True)
            ci=result.confidence_interval(); family='reference' if state=='W2' else 'CAP'
            tests.append(dict(mode=mode,state=state,family=family,metric=col,contrast=contrast,n0=len(x),n1=len(y),mean0=x.mean(),mean1=y.mean(),delta=y.mean()-x.mean(),ci_low=ci.low,ci_high=ci.high,p=result.pvalue))
            if paired and col in ['separation','FO']:
                ratings=clinical.loc[aa.scan.str.lower()]
                assert np.array_equal(ratings.ON_scan.str.lower(),bb.scan.str.lower())
                rate=ratings.improvement_gait.values;ok=np.isfinite(rate)
                corr=stats.spearmanr((y-x)[ok],rate[ok])
                gtests.append(dict(mode=mode,state=state,family=family,metric=col,n=sum(ok),rho=corr.statistic,p=corr.pvalue))
save(pd.DataFrame(tests),['mode','family','metric','contrast'],'group_tests.csv')
save(pd.DataFrame(gtests),['mode','family','metric'],'gait_tests.csv')
# Mean 21-edge positive/negative departures from scan baseline, equally weighting people.
avg=pr.groupby(['state','person'])[pr.columns[4:]].mean().groupby('state').mean()
avg.to_csv(out/'mean_profiles.csv')
print('network-profile correlations to W2:',avg.T.corr()['W2'].round(3).to_dict())
print('largest amplitude difference:',max(x['raw_amplitude_diff_vs_weida'] for x in checks))
print('minimum within-state frames:',measure.groupby(['mode','state']).n.min().to_dict())
(out/'run.json').write_text(json.dumps(dict(run_id=out.name,timestamp=datetime.now(timezone.utc).isoformat(),K=4,no_refit=window_run is None,band_Hz=[.04,.07],TR=2.1,butter_order=2,padlen=12,rng_seed=20261202,draws=num_draws,numpy=np.__version__,scipy=scipy.__version__,inputs={str(p):sha(p) for p in paths+[Path(__file__)]}),indent=2))
