"""Build a 400-parcel CAP input on the exact verified middle-window keys."""
from pathlib import Path
import sys, hashlib
import numpy as np
import pandas as pd
from scipy.io import savemat

root=Path(__file__).resolve().parents[2]
cache=root/'derivatives/schaefer400'
ref=root/'results/middle_CAP4_20261202'
out=Path(sys.argv[1])
keys=pd.read_csv(ref/'frame_keys.csv')
manifest=pd.read_csv(root.parent/'WEiDA_105_作者全流程_20261201/imaging/input_manifest_dbs.csv').set_index('scan')
labels=(cache/'rois_labels.txt').read_text().splitlines()
assert len(set(labels))==len(labels)==400
blocks=[]; audit=[]
for scan,g in keys.groupby('scan_label',sort=False):
    f=cache/(scan+'_BOLD_schaefer400x7_T1w_basic36_sm6.csv')
    x=pd.read_csv(f,index_col=0)
    m=manifest.loc[scan]
    assert list(x.columns[:400])==labels and len(x)==m.frames
    x=x[labels]
    np.testing.assert_array_equal(x.index,np.arange(len(x)))
    ix=g.raw_index0.to_numpy()-m.source_index_zero_based_start
    assert ix.min()>=0 and ix.max()<len(x) and (np.diff(ix)==1).all()
    block=x.to_numpy()[ix]
    assert np.isfinite(block).all() and (block.std(axis=0)>0).all(),scan
    blocks.append(block)
    audit.append((scan,len(x),len(ix),hashlib.sha256(f.read_bytes()).hexdigest()))
assert len(audit)==65 and sum(map(len,blocks))==12917
out.mkdir(parents=True,exist_ok=False)
keys.to_csv(out/'frame_keys.csv',index=False)
pd.DataFrame(audit,columns=['scan','full_frames','middle_frames','sha256']).to_csv(out/'inputs.csv',index=False)
savemat(out/'input.mat',dict(X=np.concatenate(blocks),roi_names=np.array(labels,dtype=object)))
