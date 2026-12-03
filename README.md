# CAPS 脑状态

## 相位 CAP 分支 · Seed 2

本分支从瞬时相位重新识别状态。先读 [Seed 2 总报告](reports/seed2_phase_cap/SEED2_FINAL_REPORT.md) 和 [AAL94 四个状态的 Yeo-7 解释](reports/seed2_phase_cap/AAL94_P1_P3_Yeo7.md)。AAL94 主模型中，P1→P3 转移概率变化与步态改善率相关（n=24，ρ=0.769，两图谱 340 项统一置换 BH q=0.0085）。对应边在 Schaefer400 中未复现，详见[稳健性检验](results/seed2_phase_cap/sensitivity/discovered_edge_checks.csv)。

[相位聚类代码](scripts/phase_cap/train.py) · [相位拓扑图](reports/seed2_phase_cap/03_phase_topography.md) · [340 项临床检验](results/seed2_phase_cap/motor_associations/all_tests_refined.csv)

## 既有振幅 CAP 分析

本仓库记录 PD 患者丘脑底核脑深部刺激（STN-DBS）的 K=4 共激活模式（CAP）分析，进度截至 2026-12-03。**两种分区均显示，视觉网络相对升高、额顶控制网络相对降低的状态在 OFF 时较健康对照少见，ON 后出现率回升。** 两种分区使用同一队列。该状态出现率变化与患者步态改善率的关联均未达到显著。

**最新进展见 [Seed 1：CAP 动态与运动改善](reports/seed1_CAP_motor_association.md)。** 报告记录 25 名患者的关联检验、留一患者分析及与 WEiDA 的对照。空间图、状态出现率与转移矩阵的前期结果见[跨图谱综合报告](reports/2026-12-03_最新进度.md)。

| 查阅内容 | 入口 |
|---|---|
| AAL94 聚类、78 皮层区相位、质控敏感性 | [AAL94 区间报告](results/middle_CAP4_20261202/phase/中间区间实验报告.md) |
| Schaefer400 空间定位及跨图谱匹配 | [分区对照](results/middle_Schaefer400_K4/实验对照.md) · [逐脑区平均振幅](results/middle_Schaefer400_K4/parcel_maps.csv) |
| 六张转移矩阵及两项对比 | [组均值](results/middle_K4_transitions/group_matrices.csv) · [效应、置信区间、p、q](results/middle_K4_transitions/contrasts.csv) |
| CAP 与五项运动评分的关联 | [全部 240 项及各校正口径](results/middle_K4_motor_scores/motor_associations_weida_fdr.csv) |
| WEiDA 参照 | [论文与本地复现](results/weida_reference/paper_vs_local.csv) · [临床关联](results/weida_reference/table_s4_replication.csv) |

![四个 Schaefer400 状态的平均 BOLD 空间图](results/middle_Schaefer400_K4/CAP_MNI.png)

![AAL94 和 Schaefer400 的组平均转移概率](results/middle_K4_transitions/transition_matrices.png)

## 如何复核

网页版 Codex 可直接读取群体 CSV、图、报告和源代码。在 Python 环境安装 numpy、pandas 和 scipy（≥1.11）后，从仓库根目录执行 `python scripts/verify_summary.py` 可核对跨图谱逐帧一致率、出现率、六张矩阵的行和以及临床校正。

完整重跑需要受控研究工作区的脑区时间序列、逐扫描索引与区间工作簿、WEiDA 标签和临床配对表。仓库保存群体输出；个体影像、运动评分、身份映射和逐帧记录保存在原研究工作区。以下脚本沿用原工作区相对路径，计算新结果需选用独立输出位置：

1. [准备 AAL94](scripts/fixed_cap/prepare_middle.py) 与 [准备 Schaefer400](scripts/fixed_cap/prepare_schaefer.py) 生成对应矩阵。后者使用前者已核验的帧键。
2. MATLAB 调用 [fit_fixed_cap](scripts/fixed_cap/fit_fixed_cap.m)，参数为输入目录、4、`'cohort'`、`true`。该分支只做 CAP。使用项目实际调用的 [cmodes MATLAB 函数](third_party/cmodes/utils)，上游版本为 [487d4db](https://github.com/danielgb87/cmodes/tree/487d4db096c7ffc91431db9f89511f8804dc9150)。
3. [相位与组间统计](scripts/validation/cap4_phase.py) 接收新输出目录和对应聚类目录，400 区另传 `schaefer400`。[空间对照与绘图](scripts/validation/compare_schaefer.py)、[转移矩阵](scripts/validation/middle_transitions.py)、[运动评分](scripts/validation/motor_score_links.py) 读取对应阶段产物。

接手时沿用各分区自己的 CAP 编号。跨图谱对应以共同帧和七网络空间相关为依据。当前已完成同队列跨方法对照与探索性临床检验；独立队列验证及共同机制检验仍待开展。
