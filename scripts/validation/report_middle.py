"""Summarize the middle-window CAP refit and validate frame-level outputs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

run=Path(sys.argv[1]); out=run/'phase'
audit=pd.read_csv(run/'window_audit.csv')
keys=pd.read_csv(run/'cohort_K4/frame_labels.csv')
frames=pd.read_csv(out/'frame_phase.csv')
assert not frames.duplicated(['scan','raw_frame']).any()
merged=keys.merge(frames,left_on=['scan_label','raw_index0'],right_on=['scan','raw_frame'],validate='one_to_one')
assert len(merged)==len(keys)==len(frames)==audit.frames.sum() and (merged.CAP_x==merged.CAP_y).all()
data=pd.read_csv(out/'scan_phase.csv')
caps=data[data.state.str.startswith('CAP')]
np.testing.assert_allclose(caps.groupby(['scan','mode']).FO.sum(),1)
tests=pd.read_csv(out/'group_tests.csv')
shift=pd.read_csv(out/'shift_tests.csv').query("metric=='W2_enrichment'").set_index('state')
gait=pd.read_csv(out/'gait_tests.csv').query("mode=='all' and family=='CAP'").set_index(['state','metric'])
old=run.parent/'fixed_20261201T211429/cohort_K4'
maps=np.loadtxt(run/'cohort_K4/cap_T_maps.csv',delimiter=',')
ref=np.loadtxt(old/'cap_T_maps.csv',delimiter=',')
cc=np.corrcoef(maps,ref)[:4,4:]
indices,mapping=linear_sum_assignment(-cc)
pd.DataFrame(cc,index=range(1,5),columns=range(1,5)).to_csv(out/'old_CAP_spatial_r.csv')
sol=loadmat(run/'cohort_K4/result.mat',variable_names=['ve','bestSeed'])
lines=['# WEiDA 中间区间上的 K=4 CAP 重聚类','',
f'65 个扫描区间逐一通过原始帧号、脑区行号和 WEiDA 状态切换位置核验，共 {len(keys):,} 帧。包含 15 名健康对照及 25 名患者的 ON、OFF 配对扫描。区间内 {audit.old_qc_frames.sum():,} 帧通过原 CAP 质控。主分析按表保留整个闭区间。',
'','该表剔除已有 WEiDA 标签序列首尾两个状态段。由此得到的是借用 WEiDA 边界的对照实验。逐扫描截断后对 94 个脑区分别标准化，使用 MATLAB 相关距离 K-means；5 个种子各 5 次初始化，每次最多 500 次迭代。按解释方差选择解。没有对 CAP 配对。',
f"本次最佳种子 {int(sol['bestSeed'].item())}，解释方差 {np.max(sol['ve']):.4f}。以下沿用本次聚类编号。"]
for mode,title in [('all','完整表格区间'),('qc','同一聚类标签，仅统计通过原 CAP 质控的帧'),('trim12','同一聚类标签，额外排除完整扫描两端各 12 帧')]:
    lines.extend(['','## '+title,'','|指标|状态|HC|OFF|ON|OFF−HC q|ON−OFF q|','|---|---|---:|---:|---:|---:|---:|'])
    for metric,label,mul in [('FO','出现率（%）',100),('separation','相位分离',1),('excess','相对扫描区间均值的分离',1)]:
        for st in shift.index:
            g=tests[(tests['mode']==mode)&(tests.state==st)&(tests.metric==metric)].set_index('contrast')
            a,b=g.loc['OFF-HC'],g.loc['ON-OFF']
            lines.append(f'|{label}|{st}|{a.mean0*mul:.3f}|{a.mean1*mul:.3f}|{b.mean1*mul:.3f}|{a.q:.4g}|{b.q:.4g}|')
lines.extend(['','## 同帧富集和步态关联','','富集量表示指定 CAP 帧中 WEiDA 状态 2 的比例减去本次扫描中间区间的状态 2 比例。每次扫描在自身区间内循环平移，共模拟 9,999 次。步态分析使用 ON−OFF 个体变化与步态改善率的 Spearman 相关。',
'','|新状态|最匹配旧 CAP（空间 r）|同帧富集，百分点（q）|出现率与步态 ρ（q）|相位分离与步态 ρ（q）|','|---|---|---:|---:|---:|'])
for i,j in zip(indices,mapping):
    st=f'CAP{i+1}'; s=shift.loc[st]; f=gait.loc[st,'FO']; h=gait.loc[st,'separation']
    lines.append(f'|{st}|旧 CAP{j+1}（{cc[i,j]:.3f}）|{100*s.excess:+.2f}（{s.q:.4g}）|{f.rho:.3f}（{f.q:.4g}）|{h.rho:.3f}（{h.q:.4g}）|')
lines.extend(['','相位先在完整的连续扫描序列上估计，再提取表格区间。从 78 个皮层脑区的 0.04–0.07 Hz 信号计算 Hilbert 相位。视觉组和感觉运动＋腹侧注意组各自的组内相位差余弦均值取平均，再减去组间余弦均值。该指标描述相位分离，与原文功能连接分离和亚稳性定义不同。两套皮层时间序列的帧和脑区已对齐，振幅数值并非完全一致。',
'','组间和患者内对比分别使用独立样本和配对 t 检验。每个指标、对比和选帧方式内按四个 CAP 做 BH 校正。区间和 WEiDA 标签来自同一数据，同帧富集属于条件性探索分析。质控和边缘敏感性分析共用本次重聚标签。'])
(out/'中间区间实验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines[-11:]))
