"""Phase-CAP: full-run filtering and common-phase invariant circular clustering."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT.parent/'STN-CAP-CMODE-Reproduction'
WEIDA=ROOT.parent/'WEiDA_105_作者全流程_20261201'
OUT=ROOT/'results/seed2_phase_cap'
REPORT=ROOT/'reports/seed2_phase_cap'
ATLAS={'AAL94':'middle_CAP4_20261202','Schaefer400':'middle_Schaefer400_K4'}
TR=2.1
SEEDS=(41,73,113)
def unit(z):
    return z/np.maximum(abs(z),1e-15)

def similarity(x,c,relative):
    h=x@c.conj().T/x.shape[1]
    return (abs(h) if relative else h.real),h

def fit(x,k,relative,weights,seed):
    rng=np.random.default_rng(seed)
    centers=x[rng.choice(len(x),k,replace=False)].copy()
    history=[]
    for iteration in range(350):
        sim,h=similarity(x,centers,relative)
        labels=sim.argmax(1);idx=np.arange(len(x))
        loss=float(np.average(1-sim[idx,labels],weights=weights))
        if history and loss>history[-1]+2e-6:raise ValueError('increasing loss')
        history.append(loss)
        if len(history)>1 and history[-2]-loss<1e-6:break
        membership=np.zeros((k,len(x)),np.complex64)
        membership[labels,idx]=weights*(unit(h[idx,labels]).conj() if relative else 1)
        new=membership@x
        centers=np.where(abs(new)>1e-8,unit(new),centers)
        for empty in np.flatnonzero(np.bincount(labels,minlength=k)==0):
            centers[empty]=x[np.argmin(sim.max(1))]
    return centers,labels,history

def series(x):
    b,a=signal.butter(2,[.04,.07],btype='bandpass',fs=1/TR)
    z=signal.detrend(x,axis=0)
    y=signal.filtfilt(b,a,z-z.mean(0),axis=0,padlen=12,padtype='odd')
    h=signal.hilbert(y,axis=0)
    return np.angle(h),abs(h)

def synthetic():
    rng=np.random.default_rng(4)
    base=np.exp(1j*rng.uniform(-np.pi,np.pi,(4,32)))
    truth=np.repeat(np.arange(4),40)
    x=(base[truth]*np.exp(1j*rng.uniform(-np.pi,np.pi,(160,1)))*np.exp(1j*rng.normal(0,.03,(160,32)))).astype('complex64')
    s,_=similarity(x,base,True)
    np.testing.assert_allclose(s,similarity(x*np.exp(1j*.9),base,True)[0],atol=1e-6)
    assert not np.allclose(similarity(x,base,False)[0],similarity(x*1j,base,False)[0])
    assert max(adjusted_rand_score(truth,fit(x,4,True,np.ones(len(x)),seed)[1]) for seed in SEEDS)>.99

def extract(atlas,pilot=False):
    seed=OLD/'logs/seed0_20261201T205419_0fb24094'
    cohort=pd.read_csv(seed/'cohort.csv').set_index('scan_label')
    align=pd.read_csv(seed/'frame_alignment.csv')
    manifest=pd.read_csv(WEIDA/'imaging/input_manifest_dbs.csv')
    if pilot:manifest=manifest.groupby('condition',sort=False).head(1)
    ref=OLD/'results'/ATLAS[atlas]
    names=[v.item() for v in loadmat(ref/'input.mat',variable_names=['roi_names'])['roi_names'].ravel()]
    audit=pd.read_csv(ref/('inputs.csv' if atlas=='Schaefer400' else 'window_audit.csv')).set_index('scan')
    blocks=[];keys=[];logs=[]
    for r in manifest.itertuples():
        sub=cohort.loc[r.scan]
        f=OLD/'derivatives/verified_AAL1PD25'/(sub.aal94_sha256+'.csv') if atlas=='AAL94' else OLD/'derivatives/schaefer400'/(r.scan+'_BOLD_schaefer400x7_T1w_basic36_sm6.csv')
        sha=hashlib.sha256(f.read_bytes()).hexdigest()
        assert sha==audit.loc[r.scan,'input_sha256' if atlas=='AAL94' else 'sha256']
        df=pd.read_csv(f); assert list(df.columns[1:1+len(names)])==names
        phi,amp=series(df[names].values)
        raw=np.arange(len(phi))+r.source_index_zero_based_start
        aa=align[align.scan_label==r.scan].dropna(subset=['parcel_row0']).sort_values('parcel_row0')
        np.testing.assert_array_equal(raw,aa.raw_index0)
        assert phi.shape==(r.frames,len(names)) and np.isfinite(phi).all() and np.all(amp>0)
        frac=(amp<np.quantile(amp,.05,axis=0)).mean(1)
        edge=(np.arange(len(phi))<12)|(np.arange(len(phi))>=len(phi)-12)
        keys.append(pd.DataFrame(dict(subject_id=sub.subject_id,condition=sub.condition,session_id=r.scan,original_frame=raw,
            edge=edge,low_fraction=frac,low_quality=frac>=.20,previous_qc=aa.frame_eligible.to_numpy())))
        blocks.append(np.exp(1j*phi).astype(np.complex64))
        logs.append((r.scan,str(f),sha,len(raw),raw.min(),raw.max(),edge.sum(),(frac>=.20).sum()))
        if not pilot:
            folder=OUT/'phase_matrices'/atlas;folder.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(folder/(r.scan+'.npz'),phase=phi.astype('float32'),analytic_amplitude=amp.astype('float32'),original_frame=raw,roi=names)
    if not pilot:
        pd.DataFrame(logs,columns=['scan','source','sha256','frames','first0','last0','edge_frames','low_quality_frames']).to_csv(folder/'manifest.csv',index=False)
    return np.concatenate(blocks),pd.concat(keys,ignore_index=True),names

def train(atlas):
    x,keys,names=extract(atlas)
    folder=OUT/'clustering'/atlas;folder.mkdir(parents=True,exist_ok=True)
    seq=OUT/'state_sequences'/atlas;seq.mkdir(parents=True,exist_ok=True)
    subjects=keys.subject_id
    half=np.isin(subjects,np.random.default_rng(41).permutation(subjects.unique())[::2])
    qc=~(keys.edge|keys.low_quality)&(keys.previous_qc==1)
    logs=[];baseline={}
    for variant,k in ([('relative',k) for k in (4,3,5,6,8)]+[('absolute',4),('balanced',4),('quality',4),('halfA',4),('halfB',4)]):
        mask=qc.to_numpy() if variant=='quality' else half if variant=='halfA' else ~half if variant=='halfB' else np.ones(len(x),bool)
        w=(1/subjects.map(subjects.value_counts()).to_numpy() if variant=='balanced' else np.ones(len(x)))[mask]
        w=w/w.mean();model=[]
        for seed in SEEDS:
            c,y,h=fit(x[mask],k,variant!='absolute',w,seed)
            sim,_=similarity(x,c,variant!='absolute')
            model.append((h[-1],sim.argmax(1),c,h,seed))
        best=min(model,key=lambda e:e[0])
        loss,y,c,h,sd=best
        sim,_=similarity(x,c,variant!='absolute')
        for l,z,ct,history,s in model:
            logs.append(dict(variant=variant,k=k,seed=s,best_seed=sd,objective=l,iterations=len(history),converged=len(history)<350,
                ari_to_best=adjusted_rand_score(y,z),ari_to_main=adjusted_rand_score(baseline.get(4,y),z),training_frames=mask.sum(),loss_history=json.dumps(history)))
        if variant=='relative':baseline[k]=y
        tag=f'{variant}_K{k}'
        np.savez_compressed(folder/(tag+'.npz'),phase=np.angle(c),roi=names)
        obs=keys.copy();obs['phase_cap_label']=y+1;obs['phase_distance']=np.clip(1-sim.max(1),0,2)
        obs['phase_quality']=np.select([obs.edge&obs.low_quality,obs.edge,obs.low_quality],['edge+low','edge','low'],default='ok')
        obs.to_csv(seq/(tag+'.csv.gz'),index=False)
        pd.DataFrame(logs).to_csv(folder/'fits.csv',index=False)
        print(atlas,tag,'loss',round(loss,5),'min ARI',round(min(r['ari_to_best'] for r in logs[-len(SEEDS):]),3),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=3):
        if sys.argv[1]=='pilot':
            synthetic()
            for atlas in ATLAS:
                x,keys,_=extract(atlas,True)
                c,y,h=fit(x,4,True,np.ones(len(x)),41)
                assert len(np.unique(y))==4 and len(keys.session_id.unique())==3 and h[-1]<h[0]
                print('PASS synthetic + pilot:',atlas,len(y),np.bincount(y),flush=True)
        else:train(sys.argv[1])
