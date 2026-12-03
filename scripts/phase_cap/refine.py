"""Higher-resolution permutation p for every clinical test, independent of p-value."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from evaluate import OUT,OLD,ATLAS,delta,bh,weida_tables
from train import unit

def main():
    t=pd.read_csv(OUT/'sensitivity/motor_joint_FDR.csv',dtype={'state':str})
    cli=pd.read_csv(OLD/'results/seed1_motor/subject_clinical_table.csv')
    groups={}
    for atlas in ATLAS:
        d=pd.read_csv(OUT/'dynamics'/atlas/'scan_metrics.csv',dtype={'state':str},float_precision='round_trip')
        seq=pd.read_csv(OUT/'state_sequences'/atlas/'relative_K4.csv.gz')
        w=weida_tables(seq)
        pd.crosstab([w.condition,w.W],w.phase_cap_label).to_csv(OUT/'weida_comparison'/atlas/'joint_frame_counts.csv')
        for idx,r in t[t.atlas==atlas].iterrows():
            x=delta(d,r.metric,r.state,cli);y=cli[r.outcome+'_rate'].values
            ok=np.isfinite(x)&np.isfinite(y)
            if np.ptp(x[ok])==0:continue
            groups.setdefault((r.outcome,tuple(ok)),[]).append((idx,x[ok]))
    B=200000
    for (outcome,mask),rows in groups.items():
        rng=np.random.default_rng(71923)
        y=rankdata(cli[outcome+'_rate'].to_numpy()[list(mask)])
        y=(y-y.mean())/np.linalg.norm(y-y.mean())
        x=rankdata(np.stack([v for _,v in rows]),axis=1)
        x-=x.mean(axis=1,keepdims=True);x/=np.linalg.norm(x,axis=1,keepdims=True)
        idx=[i for i,_ in rows];obs=x@y;np.testing.assert_allclose(obs,t.loc[idx,'rho'],atol=1e-12)
        extreme=np.zeros(len(idx))
        for _ in range(B//2000):
            yperm=y[rng.random((2000,len(y))).argsort(1)]
            extreme+=(abs(x@yperm.T)>=abs(obs[:,None])-1e-13).sum(1)
        t.loc[idx,'permutation_p_200k']=(1+extreme)/(1+B)
    t['perm_q_family_200k']=t.groupby(['atlas','metric','outcome']).permutation_p_200k.transform(bh)
    t['perm_q_joint_200k']=bh(t.permutation_p_200k)
    t['perm_q_targeted_200k']=t[t.targeted_q.notna()].groupby('atlas').permutation_p_200k.transform(bh)
    t.to_csv(OUT/'motor_associations/all_tests_refined.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
