"""Build the CAP input from the workbook's inclusive original-volume numbers."""
import sys, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat

root=Path(__file__).resolve().parents[2]
book,out=map(Path,sys.argv[1:])
seed=root/'logs/seed0_20261201T205419_0fb24094'
im=root.parent/'WEiDA_105_作者全流程_20261201/imaging'
windows=pd.read_excel(book)
assert windows.shape==(65,3) and windows.iloc[:,0].is_unique
windows.columns=['scan','first','last']
windows=windows.set_index('scan')
manifest=pd.read_csv(im/'input_manifest_dbs.csv')
assert set(windows.index)==set(manifest.scan)
wd=loadmat(im/'author105_dbs.mat',variable_names=['IDX','Time_all'])
cohort=pd.read_csv(seed/'cohort.csv').set_index('scan_label')
alignment=pd.read_csv(seed/'frame_alignment.csv')
blocks=[];keys=[];audit=[];cols=None
for n,r in enumerate(manifest.itertuples(),1):
    info=cohort.loc[r.scan]
    w=windows.loc[r.scan]
    first,last=int(w['first']),int(w['last'])
    raw=np.arange(first-1,last)
    ix=raw-r.source_index_zero_based_start
    states=wd['IDX'].ravel()[wd['Time_all'][0]==n]
    switches=np.flatnonzero(np.diff(states))+1
    np.testing.assert_array_equal(ix,np.arange(switches[0],switches[-1]))
    al=alignment[alignment.scan_label==r.scan].set_index('raw_index0').loc[raw]
    np.testing.assert_array_equal(ix,al.parcel_row0)
    p=root/'derivatives/verified_AAL1PD25'/(info.aal94_sha256+'.csv')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==info.aal94_sha256
    frame=pd.read_csv(p).iloc[:,1:]
    if cols is None: cols=frame.columns
    assert frame.columns.equals(cols) and frame.shape==(r.frames,94)
    x=frame.to_numpy()[ix]
    assert np.isfinite(x).all() and (x.std(axis=0)>0).all()
    blocks.append(x)
    keys.append(pd.DataFrame(dict(scan_label=r.scan,subject_id=info.subject_id,condition=info.condition,raw_index0=raw)))
    audit.append(dict(scan=r.scan,first_raw1=first,last_raw1=last,frames=len(ix),old_qc_frames=int(al.frame_eligible.sum()),input_sha256=info.aal94_sha256))
out.mkdir(parents=True,exist_ok=False)
pd.DataFrame(audit).to_csv(out/'window_audit.csv',index=False)
pd.concat(keys).to_csv(out/'frame_keys.csv',index=False)
savemat(out/'input.mat',dict(X=np.vstack(blocks),roi_names=np.array(cols,dtype=object)))
(out/'workbook.json').write_text(json.dumps(dict(file=book.name,sha256=hashlib.sha256(book.read_bytes()).hexdigest()),ensure_ascii=False),encoding='utf8')
print(len(audit),sum(map(len,blocks)),sum(r['old_qc_frames'] for r in audit))
