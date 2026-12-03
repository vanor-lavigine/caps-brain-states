"""Compile the Phase-CAP stage reports from saved estimates and check output coverage."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from train import OUT,REPORT,ATLAS,WEIDA,OLD,ROOT

def table(df,cols=None):
    d=df.copy() if cols is None else df[cols].copy()
    def val(x):
        if isinstance(x,(float,np.floating)):return f'{x:.5g}' if np.isfinite(x) else '—'
        return str(x)
    return '\n'.join(['| '+' | '.join(d.columns)+' |','|'+'---|'*len(d.columns)]+['| '+' | '.join(map(val,row))+' |' for row in d.itertuples(index=False,name=None)])

def save(name,title,parts):
    (REPORT/(name+'.md')).write_text('# '+title+'\n\n'+'\n\n'.join(parts)+'\n',encoding='utf8')

def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    def get(folder,atlas,file):
        return pd.read_csv(OUT/folder/atlas/file)
    qc=pd.read_csv(OUT/'sensitivity/scan_quality.csv')
    stability=pd.read_csv(OUT/'sensitivity/stability.csv')
    refined=pd.read_csv(OUT/'motor_associations/all_tests_refined.csv')
    checks=pd.read_csv(OUT/'sensitivity/discovered_edge_checks.csv')
    sections=[[] for _ in range(6)]
    e,cl,sp,mo,we,co=sections
    e.extend(['以 15 HC、25 位患者的 OFF/ON 扫描为输入，共 40 人、65 次扫描。主分析覆盖每套分区全部 13,647 个可用原始体积；训练、模板更新及映射均未使用 WEiDA 标签、首尾状态段或临床信息。完整序列的组帧数为 HC 3150、OFF 5249、ON 5248。原始索引按清单零基起点换算并核对既有帧对齐表。',
              '核对作者 StateSpace_modelling.m 第 62–122 行及 run_author105.m：WEiDA 从 inputs_dbs.mat 的 ts_cell 读取每扫描 78 区 BOLD，逐 ROI 线性去趋势、去均值、TR=2.1 秒、0.04–0.07 Hz 二阶 Butterworth 带通、filtfilt 前后向、Hilbert 解析信号取 angle。作者对完整序列 1:Tmax 计算；没有手工裁掉首尾。本次用 SciPy odd 延拓 12 帧（3×滤波阶数）复现经典 MATLAB 边界规则；未做 MATLAB/Python 逐样点相等声明。',
              '本次各自使用经哈希核验的 94 区 AAL1PD25 和 400 区 Schaefer 原预处理导出，不是将 78 区结果插值扩展。65 份扫描分别过滤；没有跨扫描滤波。phase_matrices 下每扫描 NPZ 保存原始帧号、ROI、弧度和解析幅度，manifest 保存实际路径、SHA-256 和范围。角度从未做普通 z 标准化。每 ROI 扫描内解析幅度低于其第 5 百分位即标记；同帧至少 20% 的 ROI 被标记则为低可靠帧。另标记首尾各 12 帧。阈值为操作性 QC，主分析保留这些帧；敏感性分析排除边缘、低可靠和以往帧级 QC 未通过的帧。',
              table(qc.groupby(['atlas','condition']).agg(scans=('scan','size'),frames=('frames','sum'),edge=('edge','sum'),low=('low','sum'),prior_qc=('qc_pass','sum')).reset_index())])
    cl.extend(['单位复向量表示每一帧。主距离为 1−|Σ exp(i(φ−θ))/R|，绝对相位敏感性距离为 1−Re[Σ exp(i(φ−θ))/R]。相对距离实际取值 [0,1]，绝对距离 [0,2]。每轮先分配最近模板，再乘以与该模板复内积单位相位的共轭，对齐所有 ROI 共同的相位偏移；按 ROI 对复向量作加权圆形均值，再投回单位圆。模板更新不对角度算术平均。每次迭代检查损失单调性，平均损失改善 <10⁻⁶ 或达 350 步停止。按最佳目标而非临床相关选种子，三个种子为 41、73、113。',
               '主模型汇集所有组。balanced 分析按患者总帧数的倒数加权（同一患者两次扫描合计与一个 HC 等重）；quality 分析另行拟合，再映射全时轴。halfA/halfB 按人互斥拆分，保持 ON/OFF 同侧。K=4 双半各用三种初始化，其他 K 的半样本诊断固定一个种子。所有相对/绝对标签和模板以 variant_K 命名单独保存。ARI 为调整兰德指数，越接近 1 标签越一致；目标函数跨距离定义不可直接比较。'])
    sp.append('相位拓扑以各帧对齐模板的共同角度后估计。每状态将平均合向量最长的 ROI 设置为显示零角；只有 ROI 间相位差可跨状态解释。颜色覆盖 −π 至 π 的循环范围。每 ROI、网络给出 mean resultant length 和 1−length；合向量短时角度解释较弱。phase_relations.csv 另给出各状态每对网络的跨区复相位关系（余弦、正弦、角度和长度）。')
    mo.extend(['沿用 Seed 1 患者配对和改善率（OFF−ON）/OFF。步态有效 24 人、总分 25 人、强直 25、运动迟缓 25、震颤 19。某状态从未出现时，驻留、该源状态转移和熵按缺失处理，独立有效样本数逐项报告。出现率可为零。驻留按原始帧号连续性分段，段长×2.1 秒；一步矩阵含自转移，按有效源次数作分母；非对称性=Pij−Pji，外向熵用自然对数。按患者 ON−OFF 相关。扫描矩阵、段分布与组对比见 dynamics。',
               '两个定向问题按既有研究指定：与 WEiDA S2 匹配的出现率对应步态、与 S1→S2 匹配的转移对应总分。具体标签在完成无监督聚类后按扫描内同帧超额匹配，使用同一队列，属于内部定向检验。每图谱两项 BH。探索集包括两图谱 × 34 个特征 × 五个结局，共 340 项。按家族及 340 项联合 BH 均报告。患者级 bootstrap 5,000 次给百分位 CI，双侧患者置换先 5,000 次、再将全部 340 项统一细化到 200,000 次，避免全量校正受最小可实现 p 值限制。最终使用细化后的置换 p/q；保留两套精度结果。'])
    we.append('共同帧上的 W×P 联合计数、双向条件概率、MI/NMI/AMI、WEiDA S1→S2 事件与 16 种 P 转移的同时发生及各条件比较均已保存。转移只使用同一扫描真实相邻帧。5,000 次零分布模拟在各扫描内循环平移完整 WEiDA 标签列，保留其周期自相关；统计转移时忽略序列最后到第一帧的连接。全队列 MI 与联合概率按人等权，患者 ON/OFF 各半；NMI、AMI 是按帧计算的描述值。置信区间按人重抽，ON/OFF 同抽。用全队列联合超额概率最大化匹配编号，不强行据此解释状态等价。')
    co.append('BOLD 与 Phase 比较限定相同 12,917 个历史帧，逐扫描原帧键对齐；WEiDA 与 Phase 的主对照用全扫描。BOLD 待比较的两项特征取历史视觉候选出现率、CAP2→3 转移。比较每对方法的临床相关时保持同一批有效患者、同一结局、同一时间段，同时重抽患者三元组。差值=Phase ρ−参照 ρ；给出 bootstrap CI 和双侧中心化 bootstrap p，每图谱四项差异校正。直接比较有符号相关，不能推断样本外预测效能。')
    gr=[];details=[];aligned=[]
    for atlas in ATLAS:
        def gt(folder,name):return get(folder,atlas,name)
        logs=gt('clustering','fits.csv');spl=gt('clustering','subject_splits.csv')
        z=logs[logs.variant=='relative'].groupby('k').agg(objective=('objective','min'),min_seed_ARI=('ari_to_best','min'),best_seed=('best_seed','first')).reset_index()
        z=z.merge(spl,left_on='k',right_on='K').merge(stability[stability.atlas==atlas].assign(k=lambda d:d.variant.str.extract(r'K(\d+)').astype(int))[lambda d:d.variant.str.startswith('relative')][['k','ARI_across_atlases']],on='k')
        cl.extend(['## '+atlas,table(z[['k','objective','best_seed','min_seed_ARI','split_template_ARI_on_full','ARI_across_atlases']]),
                   table(stability[(stability.atlas==atlas)&stability.variant.isin(['balanced_K4','quality_K4','absolute_K4','halfA_K4','halfB_K4'])][['variant','ARI_to_primary','ARI_across_atlases']])])
        sp.extend(['## '+atlas,f'![循环色相拓扑](../../results/seed2_phase_cap/spatial_maps/{atlas}/cortical_phase.png)',f'![全部脑区含深部](../../results/seed2_phase_cap/spatial_maps/{atlas}/all_ROIs.png)'])
        for img in (OUT/'spatial_maps'/atlas).glob('*.png'):Image.open(img).verify()
        s=gt('spatial_maps','networks.csv')
        sp.append(table(s.sort_values('resultant',ascending=False).groupby('state').head(2).sort_values('state'),['state','network','phase','resultant','circular_variance']))
        t=refined[refined.atlas==atlas]
        mo.extend(['## '+atlas,'定向关联：',table(t[t.targeted_q.notna()],['metric','state','outcome','n','rho','lo','hi','p','permutation_p_200k','perm_q_targeted_200k']),
                   '探索性排序前三项；完整阴性结果保留在总表。',table(t.nsmallest(3,'p'),['metric','state','outcome','n','rho','lo','hi','p','permutation_p_200k','perm_q_family_200k','perm_q_joint_200k'])])
        g=gt('dynamics','group_tests.csv');gr.append(g[g.metric=='FO'].assign(atlas=atlas))
        i=gt('weida_comparison','information.csv');j=gt('weida_comparison','joint.csv')
        mp=json.loads((OUT/'weida_comparison'/atlas/'matching.json').read_text());ref=mp['W_to_P'];bmap=mp['B_to_P']
        matched=int(ref['2']);targ=j[(j.condition=='ALL')&(j.W==2)&(j.P==matched)].iloc[0]
        spatial=np.loadtxt(OUT/'spatial_maps'/atlas/'W_by_P_network_profile_r.csv',delimiter=',')[1,matched-1]
        we.extend(['## '+atlas,table(i),f'全局候选映射 W→P {ref}。W2 对应 P{matched}；两者联合出现相对扫描内循环平移均值增加 {targ.excess*100:.2f} 个百分点，q={targ.q:.4g}。对 21 个网络对的平均相位差余弦做空间描述相关，W2 与该 P 的 r={spatial:.3f}，该数受共同背景结构影响。去掉共同帧的扫描总体轮廓后另报三方法 12×12 矩阵。此处样本相互依赖。',
                   table(gt('weida_comparison','patient_delta_agreement.csv')), '各条件的条件概率及正式组对比见 condition_differences.csv。'])
        cond=gt('weida_comparison','condition_differences.csv')
        we.append('16 项条件概率内 BH 显著组对比：'+str(int((cond.q<.05).sum()))+' 项。')
        ev=gt('weida_comparison','edge_coincidence.csv');named=ev[(ev.condition=='ALL')&(ev.P_from==int(ref['1']))&(ev.P_to==int(ref['2']))]
        we.append(table(named))
        dif=gt('motor_associations','paired_method_tests.csv')
        co.extend(['## '+atlas,table(dif,['reference','metric','reference_state','phase_state','outcome','n','rho','other_rho','difference','diff_lo','diff_hi','diff_p','diff_q'])])
        for refname,filename,mapping in [('BOLD','BOLD_common_groups.csv',bmap),('WEiDA','WEiDA_full_groups.csv',ref)]:
            other=gt('dynamics',filename);ph=gt('dynamics','phase_common_groups.csv') if refname=='BOLD' else g
            for r in other[other.metric.isin(['FO','TP'])].itertuples():
                pstate='->'.join(str(mapping[k]) for k in str(r.state).split('->'))
                v=ph[(ph.metric==r.metric)&(ph.state.astype(str)==pstate)&(ph.contrast==r.contrast)].iloc[0]
                aligned.append((atlas,refname,r.metric,r.state,pstate,r.contrast,r.mean0,r.mean1,r.effect,r.q,v.mean0,v.mean1,v.effect,v.q))
    paired=pd.DataFrame(aligned,columns=['atlas','reference','metric','ref_label','P_label','contrast','ref_mean0','ref_mean1','ref_delta','ref_q','P_mean0','P_mean1','P_delta','P_q'])
    paired.to_csv(OUT/'sensitivity/matched_group_effects.csv',index=False)
    g=pd.concat(gr);mo.extend(['## 出现率的组对比','OFF−HC 用 Welch t 检验、按人交换组标签；ON−OFF 配对 t 与患者内符号置换。报告各条件均值、原单位差、患者 bootstrap CI 以及原始、置换和家族 BH 结果。',table(g,['atlas','state','contrast','n1','n0','mean1','mean0','effect','lo','hi','p','perm','q'])])
    co.append('相同帧上的各方法网络相位轮廓、状态出现率与全部边的疾病/刺激效应见 [逐项表](../../results/seed2_phase_cap/sensitivity/matched_group_effects.csv)。模板本身测量的是不同物理量；共同帧上的跨网络相位组织可用于并列描述。')
    mo.append('## 步态候选边稳健性\n\n'+table(checks,['atlas','variant','edge','n','rho','lo','hi','perm','loo_min','loo_max']))
    for name,title,part in zip(['01_phase_extraction','02_phase_clustering','03_phase_topography','04_motor_association','05_weida_correspondence','06_cross_method_comparison'],
                                ['完整扫描相位提取','圆形聚类与稳定性','相位拓扑与网络分布','运动与动态指标','WEiDA 同帧与动态对应','三种方法的直接比较'],sections):save(name,title,part)
    lead=refined[(refined.atlas=='AAL94')&(refined.metric=='TP')&(refined.state=='1->3')&(refined.outcome=='gait')].iloc[0]
    extra=pd.read_csv(OUT/'sensitivity/gait_edge_paired_differences.csv')
    final=['**已完成两套图谱的全扫描逐帧相位聚类。发现一条探索性 AAL94 转移与步态改善相关，但状态解依赖初始化和图谱；预定的 WEiDA 两项临床对应均未重现。**',
           '15 名健康对照、25 名 OFF/ON 配对患者；每图谱 65 扫描、13,647 帧、TR 2.1 秒。主模型使用相对相位距离；以客观损失挑选三个初始化中的解，训练未读取 WEiDA 标签或裁剪历史区间。患者级置换细化至 200,000 次；扫描内时间对应采用整条标签列循环平移。历史 BOLD-CAP 模板、标签、分数、报告保持原样。',
           '## Q1 四种状态稳定吗？','两套分区都可得到四种非空状态并映射全部帧。相对 K=4 不同初值与最优解的最低 ARI 为 0.186、0.085；互斥受试者半样本所学模板的标签 ARI 为 0.144、0.222；跨图谱同帧 ARI=0.160。拟合收敛不意味着四种状态已稳定识别。其他 K 和绝对相位解见阶段 2。',
           '## Q2 是否与 WEiDA 空间对应？','同帧联合分布偏离循环平移零假设（两图谱全队列 p=0.00020）。但全帧 NMI 分别仅 0.0255、0.0138。WEiDA S2 的候选为 AAL94 P1、400 区 P2；联合概率超额分别为 +2.13、+0.78 个百分点，相关网络轮廓见阶段 5。这支持有限对应，无法将四个编号一一等同。',
           '## Q3 是否有疾病或刺激效应？','AAL94 P2 出现率 OFF 比 HC 高 10.36 个百分点（四状态 BH q=0.0182）；400 区 P3 高 13.48 个百分点（q≈0.0005）。两图谱均未检出校正后显著的 ON−OFF 出现率差异。完整组均值、置信区间、边及熵见阶段 4 和逐扫描表。',
           '## Q4 是否与运动改善相关？',f'AAL94 P1→P3 的 ON−OFF 一步转移概率变化与步态改善率呈正相关，n={lead.n}，ρ={lead.rho:.3f}，95% CI [{lead.lo:.3f}, {lead.hi:.3f}]，原始 p={lead.p:.6g}，200,000 次置换 p={lead.permutation_p_200k:.6g}；16 格置换 BH q={lead.perm_q_family_200k:.5g}，两图谱 340 项统一置换 BH q={lead.perm_q_joint_200k:.5g}。该边源自全量搜索，不是预先指定的 WEiDA S1→S2。删去任意一位患者 ρ=0.737–0.811；另外两个随机初值映射后仅 0.102、0.401，患者均权模板 ρ=0.508，质控重训 ρ=0.351。400 区匹配边 P2→P1 为 −0.147（n=22）。现阶段应标为对状态解敏感的发现。步态有效 24 人；源状态未出现导致部分边不足 24/25 人。',
           '## Q5 比 BOLD-CAP 更能反映疗效吗？','没有得到这种总体结论。直接比较基于同患者、同结局和相同原始帧。对发现的 AAL94 步态边，在与 BOLD 共有的中间帧中，Phase ρ≈0.641，相对匹配 BOLD 边的相关差≈0.184，差异检验 p≈0.444。历史视觉出现率、历史 CAP2→3 总分及其他三方法估计和差值区间见阶段 6。当前数据不提供样本外预测证据。',
           '## Q6 共同神经动力学特征？','存在部分同帧富集、网络对相位轮廓相似及条件差异。患者级 S2 出现率变化及 S1→S2 转移变化与对应 Phase 指标并未显著相关。两方法共享队列和相位信息，空间相似和同帧显著不能建立独立机制证据。',
           '## Q7 两种 CAP 分别描述什么？','振幅 CAP 聚合各脑区相对本扫描基线的信号高低；相对 Phase-CAP 聚合脑区振荡之间的角度组织，并消去共同相位旋转。绝对相位敏感性模型还区分整脑相位进程。相位模板图上的色相不代表激活强弱，低解析幅度帧及低合向量长度区域需谨慎解释。',
           '## 复核入口',
           '\n'.join(f'- [{n.stem}]({n.name})' for n in sorted(REPORT.glob('0*.md'))),
           '[全部临床检验（含细化置换）](../../results/seed2_phase_cap/motor_associations/all_tests_refined.csv) · [候选边稳健性](../../results/seed2_phase_cap/sensitivity/discovered_edge_checks.csv) · [相关系数直接比较](../../results/seed2_phase_cap/sensitivity/gait_edge_paired_differences.csv) · [运行记录](../../results/seed2_phase_cap/logs/)']
    save('SEED2_FINAL_REPORT','Seed 2 · Phase-CAP 最终报告',final)
    assert len(refined)==340 and len(qc)==130 and len(g)==16
    for atlas in ATLAS:
        assert len(list((OUT/'phase_matrices'/atlas).glob('*.npz')))==65
        assert len(list((OUT/'state_sequences'/atlas).glob('*.csv.gz')))==10
        assert get('clustering',atlas,'fits.csv').converged.all()
    (OUT/'logs/completion.json').write_text(json.dumps(dict(scans_each=65,frames_each=13647,clinical_tests=340,reports=7,iso='isolated seed2 only',phase_QC='completed',training='completed',mapping='verified',topography='PNG verified',dynamics='completed',clinical='completed',weida='completed',direct_comparison='completed'),indent=2))
if __name__=='__main__':main()
