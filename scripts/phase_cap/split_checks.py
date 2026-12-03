"""Subject-disjoint template stability at every requested K; validate frame mapping."""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
from train import OUT, fit, similarity

def run(atlas):
    base=OUT/'state_sequences'/atlas
    main=pd.read_csv(base/'relative_K4.csv.gz')
    x=np.concatenate([np.exp(1j*np.load(OUT/'phase_matrices'/atlas/(s+'.npz'))['phase']) for s in main.session_id.unique()]).astype('complex64')
    who=main.subject_id.to_numpy();half=np.isin(who,np.random.default_rng(41).permutation(main.subject_id.unique())[::2])
    rows=[]
    for k in [3,4,5,6,8]:
        d=pd.read_csv(base/f'relative_K{k}.csv.gz');ref=d.phase_cap_label.to_numpy()
        c=np.exp(1j*np.load(OUT/'clustering'/atlas/f'relative_K{k}.npz')['phase'])
        sim,_=similarity(x,c,True)
        # Floating-point ties may differ after serializing angle; distance must still be minimal.
        np.testing.assert_allclose(1-sim[np.arange(len(x)),ref-1],d.phase_distance,atol=2e-6)
        labs=[]
        for j,mask in enumerate([half,~half]):
            if k==4:
                tags=['halfA','halfB'];z=pd.read_csv(base/f'{tags[j]}_K4.csv.gz').phase_cap_label.to_numpy()
            else:
                centers,y,h=fit(x[mask],k,True,np.ones(mask.sum()),41)
                z=similarity(x,centers,True)[0].argmax(1)+1
            labs.append(z)
        rows.append((k,adjusted_rand_score(*labs),adjusted_rand_score(ref[~half],labs[0][~half]),adjusted_rand_score(ref[half],labs[1][half])))
    pd.DataFrame(rows,columns=['K','split_template_ARI_on_full','A_trained_vs_full_on_heldout','B_trained_vs_full_on_heldout']).to_csv(OUT/'clustering'/atlas/'subject_splits.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=2):run(sys.argv[1])
