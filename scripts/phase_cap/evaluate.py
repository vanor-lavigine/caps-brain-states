"""Patient-level Phase-CAP dynamics, conditional correspondence and cross-method inference."""
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.io import loadmat
from scipy.special import entr
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score, adjusted_rand_score
from train import ROOT,OLD,OUT,WEIDA,ATLAS,TR,unit

NS=5000
OUTCOMES=['UPDRS3','gait','rigidity','bradykinesia','tremor']
NETS=['VIS','SM','DA','VA','LIM','FPC','DMN']
def bh(s):
    p=s.dropna();return pd.Series(stats.false_discovery_control(p) if len(p) else [],index=p.index).reindex(s.index)
def correlation(a,b):
    a=a-a.mean(axis=-1,keepdims=True);b=b-b.mean(axis=-1,keepdims=True)
    den=np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
    return np.divide((a*b).sum(-1),den,out=np.full_like(den,np.nan),where=den>0)
def rho(a,b):
    return correlation(stats.rankdata(a,axis=-1),stats.rankdata(b,axis=-1))
def estimate(x,y,other=None):
    x=np.asarray(x);y=np.asarray(y)
    ok=np.isfinite(x)&np.isfinite(y)
    if other is not None:other=np.asarray(other);ok&=np.isfinite(other)
    x,y=x[ok],y[ok];n=len(x)
    if n<5 or min(np.ptp(x),np.ptp(y))==0:return dict(n=n,rho=np.nan,p=np.nan,perm=np.nan,lo=np.nan,hi=np.nan)
    rng=np.random.default_rng(1327);bi=rng.integers(n,size=(NS,n));pi=rng.random((NS,n)).argsort(1)
    v,p=stats.spearmanr(x,y);boot=rho(x[bi],y[bi]);null=correlation(stats.rankdata(x),stats.rankdata(y)[pi])
    d=dict(n=n,rho=v,p=p,perm=(1+np.sum(abs(null)>=abs(v)-1e-14))/(NS+1),lo=np.nanquantile(boot,.025),hi=np.nanquantile(boot,.975))
    if other is not None:
        z=other[ok];b=boot-rho(z[bi],y[bi]);obs=v-rho(z,y)
        # Paired patient bootstrap, null-centered distribution of the difference.
        b=b[np.isfinite(b)]
        d.update(other_rho=rho(z,y),difference=obs,diff_lo=np.quantile(b,.025),diff_hi=np.quantile(b,.975),
                 diff_p=(1+np.sum(abs(b-obs)>=abs(obs)))/(len(b)+1))
    return d
def align(a,b):
    mat=np.bincount(4*(a-1)+b-1,minlength=16).reshape(4,4)
    i,j=linear_sum_assignment(-mat);return dict(zip(i+1,j+1))

def topology(atlas,d,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import gzip,struct
    template=np.load(OUT/'clustering'/atlas/'relative_K4.npz')
    names=template['roi'].tolist();c=np.exp(1j*template['phase'])
    tags=pd.read_csv(OLD/'results'/ATLAS[atlas]/'phase/network_membership.csv').set_index('ROI').network
    tags=tags.reindex(names).fillna('deep').values
    roi=[];nets=[];edges=[];samples=[]
    z=np.concatenate([np.exp(1j*np.load(OUT/'phase_matrices'/atlas/(scan+'.npz'))['phase']) for scan in d.session_id.drop_duplicates()])
    assert len(z)==len(d)
    netz=np.stack([z[:,tags==n].mean(1) for n in NETS],axis=1)
    for col in ['W','phase_cap_label']:
        for k in range(1,5):
            mask=d[col].values==k
            for i in range(7):
                for j in range(i+1,7):
                    # Gauge-invariant mean complex phase relationship of all cross-network ROI pairs.
                    prod=(netz[mask,i]*netz[mask,j].conj()).mean()
                    samples.append((col,k,NETS[i],NETS[j],prod.real,prod.imag,np.angle(prod),abs(prod)))
    empirical=pd.DataFrame(samples,columns=['model','state','source','target','mean_cos','mean_sin','angle','length'])
    empirical.to_csv(out/'phase_relations.csv',index=False)
    profile=empirical.pivot(index=['model','state'],columns=['source','target'],values='mean_cos')
    np.savetxt(out/'W_by_P_network_profile_r.csv',np.corrcoef(profile.loc['W'],profile.loc['phase_cap_label'])[:4,4:],delimiter=',')
    angles=[]
    for k in range(4):
        x=z[d.phase_cap_label.values==k+1]
        rot=unit(x@c[k].conj()).conj()
        mean=(rot[:,None]*x).mean(0)
        # Common phase is arbitrary; set the highest concentration parcel to zero for display.
        anchor=abs(mean).argmax();mean=mean*unit(mean[anchor]).conj()
        angles.append(np.angle(mean))
        for n,v in zip(names,mean):roi.append((k+1,n,np.angle(v),abs(v),1-abs(v),names[anchor]))
        for n in sorted(set(tags)):
            vals=mean[tags==n];v=vals.mean();nets.append((k+1,n,len(vals),np.angle(v),abs(v),1-abs(v)))
        for i in NETS:
            for j in NETS:
                edges.append((k+1,i,j,np.angle(mean[tags==i].mean()*mean[tags==j].mean().conj())))
    pd.DataFrame(roi,columns=['state','ROI','aligned_mean_phase','resultant','circular_variance','anchor']).to_csv(out/'roi.csv',index=False)
    pd.DataFrame(nets,columns=['state','network','nroi','phase','resultant','circular_variance']).to_csv(out/'networks.csv',index=False)
    pd.DataFrame(edges,columns=['state','source','target','aligned_phase_difference']).to_csv(out/'network_angles.csv',index=False)
    if atlas=='AAL94':
        base=ROOT.parent/'WEiDA-raw-audit-private-20261116/own_pipeline_20261116'
        path=base/'AAL1ctx_MNI.nii.gz'
        roi_id=pd.read_csv(base/'AAL1ctx_MNI.csv').set_index('Name').Intensity.reindex(names).fillna(-1).astype(int).values
    else:
        path=OLD/'derivatives/schaefer400/schaefer400x7_MNI.nii.gz';roi_id=np.arange(1,401)
    b=gzip.open(path,'rb').read();dims=struct.unpack_from('<3h',b,42)
    dtype={2:'u1',4:'<i2',8:'<i4',16:'<f4',64:'<f8',512:'<u2'}[struct.unpack_from('<h',b,70)[0]]
    vol=np.frombuffer(b,dtype,offset=int(struct.unpack_from('<f',b,108)[0]),count=np.prod(dims)).reshape(dims,order='F').astype(int)
    affine=np.array(struct.unpack_from('<12f',b,280)).reshape(3,4)
    fig,axes=plt.subplots(4,4,figsize=(9,8),layout='constrained')
    for k,axs in enumerate(axes):
        lut=np.full(vol.max()+1,np.nan);valid=roi_id>=0;lut[roi_id[valid]]=np.array(angles[k])[valid]
        for ax,zmm in zip(axs,[-8,8,26,44]):
            iz=int(round((zmm-affine[2,3])/affine[2,2]));ax.imshow(lut[vol[:,:,iz]].T,origin='lower',cmap='twilight',vmin=-np.pi,vmax=np.pi,interpolation='nearest')
            ax.set_xticks([]);ax.set_yticks([])
            if k==0:ax.set_title(f'z={zmm} mm')
        axs[0].set_ylabel(f'P{k+1}')
    fig.suptitle(atlas+' cortical phase (radians, aligned per state)')
    fig.colorbar(axes[0,0].images[0],ax=list(axes.flat),label='radians')
    fig.savefig(out/'cortical_phase.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,2.8),layout='constrained')
    order=np.argsort(tags,kind='stable');im=ax.imshow(np.array(angles)[:,order],aspect='auto',vmin=-np.pi,vmax=np.pi,cmap='twilight')
    ax.set_yticks(range(4),['P1','P2','P3','P4'])
    ax.set_xticks([np.where(tags[order]==n)[0].mean() for n in sorted(set(tags))],sorted(set(tags)))
    fig.colorbar(im,ax=ax,label='radians');fig.savefig(out/'all_ROIs.png',dpi=150);plt.close(fig)

def run(atlas):
    path=OUT/'state_sequences'/atlas
    d=weida_tables(pd.read_csv(path/'relative_K4.csv.gz'))
    assert len(d)==len(pd.read_csv(path/'relative_K4.csv.gz')) and d.session_id.nunique()==65
    dirs={}
    for n in ['dynamics','weida_comparison','motor_associations','spatial_maps']:
        dirs[n]=OUT/n/atlas;dirs[n].mkdir(exist_ok=True,parents=True)
    refmap=compare_weida(d,dirs['weida_comparison'])
    topology(atlas,d,dirs['spatial_maps'])
    ph=dynamics(d,'phase_cap_label');wd=dynamics(d,'W')
    ph.to_csv(dirs['dynamics']/'scan_metrics.csv',index=False)
    intervals=[]
    for scan,g in d.groupby('session_id'):
        y=g.phase_cap_label.to_numpy();f=g.original_frame.to_numpy()
        starts=np.r_[0,np.flatnonzero((np.diff(f)!=1)|(np.diff(y)!=0))+1,len(y)]
        for a,b in zip(starts[:-1],starts[1:]):intervals.append((scan,y[a],f[a],f[b-1],(b-a)*TR))
    pd.DataFrame(intervals,columns=['scan','state','raw_first','raw_last','seconds']).to_csv(dirs['dynamics']/'episodes.csv',index=False)
    group_tests(ph).to_csv(dirs['dynamics']/'group_tests.csv',index=False)
    for tag,frame in [('WEiDA_full',wd),('Phase_QC_fixed',dynamics(d[(~d.edge)&(~d.low_quality)&(d.previous_qc==1)],'phase_cap_label'))]:
        group_tests(frame).to_csv(dirs['dynamics']/(tag+'_groups.csv'),index=False)
    old=pd.read_csv(OLD/'results'/ATLAS[atlas]/'cohort_K4/frame_labels.csv').rename(columns={'scan_label':'session_id','raw_index0':'original_frame','CAP':'B'})
    common=d.merge(old[['session_id','original_frame','B']],validate='one_to_one')
    assert len(common)==12917
    bmap=align(common.B,common.phase_cap_label);bold=dynamics(common,'B');pc=dynamics(common,'phase_cap_label')
    group_tests(bold).to_csv(dirs['dynamics']/'BOLD_common_groups.csv',index=False)
    group_tests(pc).to_csv(dirs['dynamics']/'phase_common_groups.csv',index=False)
    cli=pd.read_csv(OLD/'results/seed1_motor/subject_clinical_table.csv')
    records=[];pairtests=[]
    for (metric,state),g in ph.groupby(['metric','state']):
        a=delta(ph,metric,state,cli)
        for outcome in OUTCOMES:
            e=estimate(a,cli[outcome+'_rate'])
            records.append(dict(metric=metric,state=state,outcome=outcome,**e))
    motor=pd.DataFrame(records)
    motor['q']=motor.groupby(['metric','outcome']).p.transform(bh);motor['q_perm']=motor.groupby(['metric','outcome']).perm.transform(bh)
    motor['q_search']=bh(motor.p)
    s2=str(refmap[2]);edge=f'{refmap[1]}->{refmap[2]}'
    focus=((motor.metric=='FO')&(motor.state==s2)&(motor.outcome=='gait'))|((motor.metric=='TP')&(motor.state==edge)&(motor.outcome=='UPDRS3'))
    motor['targeted_q']=bh(motor.loc[focus,'p'])
    motor['targeted_perm_q']=bh(motor.loc[focus,'perm'])
    motor.to_csv(dirs['motor_associations']/'associations.csv',index=False)
    for method,m,states,comp in [('WEiDA',wd,refmap,ph),('BOLD',bold,bmap,pc)]:
        for metric,orig,outcome in [('FO',str(2 if method=='WEiDA' else (4 if atlas=='AAL94' else 1)),'gait'),
                                    ('TP','1->2' if method=='WEiDA' else '2->3','UPDRS3')]:
            mapped='->'.join(str(states[int(i)]) for i in orig.split('->'))
            old_delta=delta(m,metric,orig,cli);new_delta=delta(comp,metric,mapped,cli)
            paired=estimate(new_delta,cli[outcome+'_rate'],old_delta)
            pairtests.append(dict(reference=method,metric=metric,reference_state=orig,phase_state=mapped,outcome=outcome,**paired))
    tests=pd.DataFrame(pairtests);tests['diff_q']=bh(tests.diff_p);tests.to_csv(dirs['motor_associations']/'paired_method_tests.csv',index=False)
    (dirs['weida_comparison']/'matching.json').write_text(json.dumps({key:{str(k):int(v) for k,v in mat.items()} for key,mat in [('W_to_P',refmap),('B_to_P',bmap)]}))
    # Independent of clinical endpoints: concordance of patient-level changes of matched edges.
    rows=[]
    for metric,old_state in [('FO','2'),('TP','1->2')]:
        state='->'.join(str(refmap[int(k)]) for k in old_state.split('->'))
        rows.append(dict(metric=metric,W=old_state,P=state,**estimate(delta(ph,metric,state,cli),delta(wd,metric,old_state,cli))))
    tab=pd.DataFrame(rows);tab['q']=bh(tab.p);tab.to_csv(dirs['weida_comparison']/'patient_delta_agreement.csv',index=False)
    return motor

def dynamics(frame,col):
    rows=[]
    for scan,g in frame.groupby('session_id',sort=False):
        y=g[col].to_numpy(int)-1;f=g.original_frame.to_numpy()
        ok=np.diff(f)==1
        cut=np.r_[0,np.flatnonzero((np.diff(y)!=0)|~ok)+1,len(y)]
        v=np.diff(cut);st=y[cut[:-1]]
        c=np.bincount((4*y[:-1]+y[1:])[ok],minlength=16).reshape(4,4);den=c.sum(1)
        p=np.divide(c,den[:,None],out=np.full((4,4),np.nan),where=den[:,None]>0)
        def add(kind,k,val):
            rows.append((scan,g.subject_id.iloc[0],g.condition.iloc[0],len(g),kind,k,val))
        for i in range(4):
            seg=v[st==i]*TR;name=str(i+1)
            add('FO',name,np.mean(y==i));add('dwell',name,seg.mean() if len(seg) else np.nan)
            add('entropy',name,entr(p[i]).sum())
            for j in range(4):
                edge=f'{i+1}->{j+1}'
                add('TP',edge,p[i,j])
                if j>i:add('asym',edge,p[i,j]-p[j,i])
    return pd.DataFrame(rows,columns=['scan','person','condition','frames','metric','state','value'])
def delta(d,metric,state,cli):
    g=d[(d.metric==metric)&(d.state==state)].set_index(d[(d.metric==metric)&(d.state==state)].scan.str.lower()).value
    return g.reindex(cli.ON_scan.str.lower()).to_numpy()-g.reindex(cli.OFF_scan.str.lower()).to_numpy()
def group_tests(d):
    out=[]
    for (metric,state),g in d.groupby(['metric','state']):
        wide=g.pivot(index='person',columns='condition',values='value')
        for cond in ['OFF-HC','ON-OFF']:
            if cond=='OFF-HC':
                x=wide.OFF.dropna().values;y=wide.CONTROL.dropna().values
            else:
                pairs=wide[['ON','OFF']].dropna();x=pairs.ON.values;y=pairs.OFF.values
            if min(len(x),len(y))<2:continue
            rng=np.random.default_rng(2612)
            if cond=='ON-OFF':
                diff=x-y;obs=diff.mean();boot=rng.choice(diff,(NS,len(diff))).mean(1)
                null=(diff*rng.choice([-1,1],(NS,len(diff)))).mean(1);p=stats.ttest_rel(x,y).pvalue
            else:
                obs=x.mean()-y.mean();pool=np.r_[x,y];pr=pool[rng.random((NS,len(pool))).argsort(1)]
                null=pr[:,:len(x)].mean(1)-pr[:,len(x):].mean(1)
                boot=rng.choice(x,(NS,len(x))).mean(1)-rng.choice(y,(NS,len(y))).mean(1);p=stats.ttest_ind(x,y,equal_var=False).pvalue
            out.append((metric,state,cond,len(x),len(y),x.mean(),y.mean(),obs,p,(1+sum(abs(null)>=abs(obs)-1e-14))/(NS+1),*np.quantile(boot,[.025,.975])))
    t=pd.DataFrame(out,columns=['metric','state','contrast','n1','n0','mean1','mean0','effect','p','perm','lo','hi'])
    t['q']=t.groupby(['metric','contrast']).p.transform(bh);t['perm_q']=t.groupby(['metric','contrast']).perm.transform(bh)
    return t

def weida_tables(g):
    source=loadmat(WEIDA/'imaging/author105_dbs.mat',variable_names=['IDX','Time_all'])
    m=pd.read_csv(WEIDA/'imaging/input_manifest_dbs.csv')
    ref=[]
    for i,r in enumerate(m.itertuples(),1):
        v=source['IDX'].ravel()[source['Time_all'][0]==i]
        assert len(v)==r.frames
        ref.append(pd.DataFrame(dict(session_id=r.scan,original_frame=np.arange(r.frames)+r.source_index_zero_based_start,W=v.astype(int))))
    return g.merge(pd.concat(ref),validate='one_to_one',on=['session_id','original_frame'])

def mi(probs):
    m=probs/probs.sum(axis=(-1,-2),keepdims=True)
    return entr(m.sum(-1)).sum(-1)+entr(m.sum(-2)).sum(-1)-entr(m).sum(axis=(-1,-2))
def compare_weida(d,out):
    rng=np.random.default_rng(719)
    rows=[];metrics=[];scaninfo=[];events=[]
    for cond in ['ALL','CONTROL','OFF','ON']:
        part=d if cond=='ALL' else d[d.condition==cond]
        joint=np.zeros((4,4)); null=np.zeros((NS,4,4));persons={};edgejoint=np.zeros((4,4));enull=np.zeros((NS,4,4))
        for scan,g in part.groupby('session_id'):
            a=g.W.to_numpy()-1;b=g.phase_cap_label.to_numpy()-1;n=len(g)
            tabs=[];etabs=[]
            for offset in range(n):
                w=np.roll(a,offset)
                tabs.append(np.bincount(4*w+b,minlength=16).reshape(4,4)/n)
                ev=(w[:-1]==0)&(w[1:]==1)
                etabs.append(np.bincount((4*b[:-1]+b[1:])[ev],minlength=16).reshape(4,4)/(n-1))
            tabs=np.array(tabs);etabs=np.array(etabs);ix=rng.integers(n,size=NS)
            weight=.5 if cond=='ALL' and g.condition.iloc[0]!='CONTROL' else 1
            joint+=weight*tabs[0];null+=weight*tabs[ix];edgejoint+=weight*etabs[0];enull+=weight*etabs[ix]
            who=g.subject_id.iloc[0];persons[who]=persons.get(who,0)+weight*tabs[0]
            if cond=='ALL':scaninfo.append((scan,who,g.condition.iloc[0],n,float(mi(tabs[0])),normalized_mutual_info_score(a,b),adjusted_mutual_info_score(a,b)))
        nsub=len(persons);joint/=nsub;null/=nsub;edgejoint/=nsub;enull/=nsub
        boots=np.asarray(list(persons.values()))[rng.integers(nsub,size=(NS,nsub))].mean(1)
        observed=float(mi(joint));pm=(1+np.sum(mi(null)>=observed))/(NS+1)
        metrics.append((cond,nsub,len(part),observed,pm,*np.quantile(mi(boots),[.025,.975]),
                        normalized_mutual_info_score(part.W,part.phase_cap_label),adjusted_mutual_info_score(part.W,part.phase_cap_label)))
        for i,j in np.ndindex(4,4):
            v=joint[i,j];nn=null[:,i,j];avg=nn.mean()
            rows.append((cond,i+1,j+1,v,v/joint[i].sum(),v/joint[:,j].sum(),v-avg,(1+np.sum(abs(nn-avg)>=abs(v-avg)-1e-13))/(NS+1),*np.quantile(boots[:,i,j],[.025,.975])))
            nn=enull[:,i,j];avg=nn.mean();v=edgejoint[i,j]
            events.append((cond,i+1,j+1,v,v-avg,(1+np.sum(abs(nn-avg)>=abs(v-avg)-1e-13))/(NS+1)))
    tab=pd.DataFrame(rows,columns=['condition','W','P','joint','P_given_W','W_given_P','excess','perm','lo_joint','hi_joint'])
    tab['q']=tab.groupby('condition').perm.transform(bh);tab.to_csv(out/'joint.csv',index=False)
    t=pd.DataFrame(events,columns=['condition','P_from','P_to','coincident_probability_W1to2','excess','perm'])
    t['q']=t.groupby('condition').perm.transform(bh);t.to_csv(out/'edge_coincidence.csv',index=False)
    pd.DataFrame(metrics,columns=['condition','people','frames','MI_person_weighted','perm_MI','lo','hi','NMI_frame_weighted','AMI_frame_weighted']).to_csv(out/'information.csv',index=False)
    pd.DataFrame(scaninfo,columns=['scan','person','condition','n','MI','NMI','AMI']).to_csv(out/'information_by_scan.csv',index=False)
    mat=tab[tab.condition=='ALL'].pivot(index='W',columns='P',values='excess').values
    i,j=linear_sum_assignment(-mat);return dict(zip(i+1,j+1))

if __name__=='__main__':
    import sys
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        run(sys.argv[1])
