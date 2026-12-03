"""One-TR transition probabilities within the verified continuous scan windows."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[2]/'results'
runs={'Schaefer400':'middle_Schaefer400_K4','AAL94':'middle_CAP4_20261202'}
out=root/'middle_K4_transitions'
out.mkdir(exist_ok=True)
rows=[]
reference=None
for atlas,run in runs.items():
    labels=pd.read_csv(root/run/'cohort_K4/frame_labels.csv')
    keys=labels.drop(columns='CAP')
    if reference is None:
        reference=keys
    else:
        pd.testing.assert_frame_equal(keys,reference)
    assert len(labels)==12917 and labels.scan_label.nunique()==65
    for (scan,person,cond),g in labels.groupby(['scan_label','subject_id','condition']):
        assert (np.diff(g.raw_index0)==1).all()
        y=g.CAP.to_numpy()-1
        assert np.isin(y,np.arange(4)).all()
        counts=np.bincount(4*y[:-1]+y[1:],minlength=16).reshape(4,4)
        denom=counts.sum(axis=1)
        assert (denom>0).all() and counts.sum()==len(y)-1
        for i,j in np.ndindex(4,4):
            rows.append((atlas,scan,person,cond,i+1,j+1,counts[i,j],denom[i],counts[i,j]/denom[i]))
d=pd.DataFrame(rows,columns=['atlas','scan','person','condition','source','target','count','denominator','probability'])
d.to_csv(out/'scan_transitions.csv',index=False)
assert (d.groupby('atlas')['count'].sum()==12852).all()
group=d.groupby(['atlas','condition','source','target']).probability.mean().rename('mean').reset_index()
group.to_csv(out/'group_matrices.csv',index=False)
tests=[]
for (atlas,i,j),g in d.groupby(['atlas','source','target']):
    v=g.pivot(index='person',columns='condition',values='probability')
    pairs=v[['ON','OFF']].dropna()
    hc=v.CONTROL.dropna()
    assert len(hc)==15 and len(pairs)==25
    for contrast,a,b,test in [('OFF-HC',pairs.OFF,hc,stats.ttest_ind),('ON-OFF',pairs.ON,pairs.OFF,stats.ttest_rel)]:
        result=test(a,b)
        ci=result.confidence_interval()
        tests.append((atlas,contrast,i,j,100*(a.mean()-b.mean()),100*ci.low,100*ci.high,result.pvalue))
t=pd.DataFrame(tests,columns=['atlas','contrast','source','target','delta_pp','ci_low_pp','ci_high_pp','p'])
t['q']=t.groupby(['atlas','contrast']).p.transform(stats.false_discovery_control)
t.to_csv(out/'contrasts.csv',index=False)
fig,axes=plt.subplots(2,3,figsize=(10,6),layout='constrained')
for axrow,atlas in zip(axes,runs):
    for ax,condition in zip(axrow,['CONTROL','OFF','ON']):
        matrix=group[(group.atlas==atlas)&(group.condition==condition)].pivot(index='source',columns='target',values='mean').values*100
        np.testing.assert_allclose(matrix.sum(axis=1),100)
        ax.imshow(matrix,vmin=0,vmax=100,cmap='Blues')
        for i,j in np.ndindex(4,4):
            ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',color='white' if matrix[i,j]>55 else 'black')
        ax.set(xticks=range(4),yticks=range(4),xticklabels=range(1,5),yticklabels=range(1,5),xlabel='Next CAP',ylabel='Current CAP',title=f'{atlas} | {condition}')
fig.suptitle('One-TR transition probability (%)')
fig.savefig(out/'transition_matrices.png',dpi=170)
print(t.loc[t.q<.05].round(4).to_string(index=False))
