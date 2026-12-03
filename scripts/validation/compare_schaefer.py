"""Compare new and previous CAPs on identical frames and render signed cortical maps."""
import gzip, struct
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[2]
new=root/'results/middle_Schaefer400_K4';old=root/'results/middle_CAP4_20261202'
cache=root/'derivatives/schaefer400'
def labels(run):
    return pd.read_csv(run/'cohort_K4/frame_labels.csv').set_index(['scan_label','subject_id','condition','raw_index0']).CAP
x,y=labels(new),labels(old)
assert x.index.equals(y.index) and x.index.is_unique and len(x)==12917
a=pd.crosstab(x,y); a.index.name='Schaefer400';a.columns.name='AAL94'
a.to_csv(new/'frame_overlap.csv')
i,j=linear_sum_assignment(-a.to_numpy())
print('matched',j+1,'agreement',a.to_numpy()[i,j].sum()/len(x),'ARI',adjusted_rand_score(x,y))
names=(cache/'rois_labels.txt').read_text().splitlines()
net=pd.read_csv(new/'phase/network_membership.csv').set_index('ROI').loc[names,'network']
winner=loadmat(new/'cohort_K4/result.mat',variable_names=['winner'],simplify_cells=True)['winner']
maps=np.array(winner['cap_mean_map'])
assert maps.shape==(4,400)
order=['VIS','SM','DA','VA','LIM','FPC','DMN']
roi=pd.DataFrame(maps.T,columns=[f'CAP{k}' for k in range(1,5)],index=pd.Index(names,name='ROI'))
roi.insert(0,'network',net.values);roi.to_csv(new/'parcel_maps.csv')
profile=roi.groupby('network').mean().loc[order].T
profile.to_csv(new/'network_maps.csv');print(profile.round(3).to_string())
old_names=[str(v.item()) for v in loadmat(old/'input.mat',variable_names=['roi_names'])['roi_names'].ravel()]
old_net=pd.read_csv(old/'phase/network_membership.csv').set_index('ROI').network
old_maps=loadmat(old/'cohort_K4/result.mat',variable_names=['winner'],simplify_cells=True)['winner']['cap_mean_map']
old_profile=pd.DataFrame(old_maps.T,index=old_names).loc[old_net.index].groupby(old_net).mean().loc[order].T
spatial=np.corrcoef(profile.values,old_profile.values)[:4,4:]
pd.DataFrame(spatial,index=profile.index,columns=[f'AAL_CAP{k}' for k in range(1,5)]).to_csv(new/'network_spatial_r.csv')
print('matched seven-network correlations',spatial[i,j].round(3))
binary=gzip.open(cache/'schaefer400x7_MNI.nii.gz','rb').read()
assert struct.unpack_from('<h',binary,70)[0]==16
dims=struct.unpack_from('<3h',binary,42)
offset=int(struct.unpack_from('<f',binary,108)[0])
aff=np.array(struct.unpack_from('<12f',binary,280)).reshape(3,4)
assert np.allclose(aff,[[-2,0,0,90],[0,2,0,-126],[0,0,2,-72]])
volume=np.frombuffer(binary,'<f4',offset=offset,count=np.prod(dims)).reshape(dims,order='F')
atlas=volume.astype(int);np.testing.assert_array_equal(atlas,volume)
np.testing.assert_array_equal(np.unique(atlas),np.arange(401))
zs=[-16,0,16,32,48,64]
fig,axes=plt.subplots(4,len(zs),figsize=(11,7),layout='constrained',facecolor='white')
limit=np.abs(maps).max()
for k,row in enumerate(axes):
    lut=np.r_[np.nan,maps[k]]
    for ax,z in zip(row,zs):
        sl=atlas[:,:,(z+72)//2].T
        im=ax.imshow(lut[sl],origin='lower',vmin=-limit,vmax=limit,cmap='RdBu_r',interpolation='nearest')
        ax.set_xticks([]);ax.set_yticks([])
        for sp in ax.spines.values():sp.set_visible(False)
        if k==0:ax.set_title(f'z = {z} mm')
    row[0].set_ylabel(f'CAP{k+1}',fontsize=13)
fig.suptitle('Schaefer 400 | Mean standardized BOLD amplitude\nAxial MNI slices, right hemisphere on image left')
fig.colorbar(im,ax=axes,shrink=.75,label='Mean BOLD z-score')
fig.savefig(new/'CAP_MNI.png',dpi=160);plt.close(fig)
for k in range(4):
    print(k+1,'matched old',j[k]+1,'conditional agreement',a.iloc[k,j[k]]/a.iloc[k].sum())
