# 完整扫描相位提取

以 15 HC、25 位患者的 OFF/ON 扫描为输入，共 40 人、65 次扫描。主分析覆盖每套分区全部 13,647 个可用原始体积；训练、模板更新及映射均未使用 WEiDA 标签、首尾状态段或临床信息。完整序列的组帧数为 HC 3150、OFF 5249、ON 5248。原始索引按清单零基起点换算并核对既有帧对齐表。

核对作者 StateSpace_modelling.m 第 62–122 行及 run_author105.m：WEiDA 从 inputs_dbs.mat 的 ts_cell 读取每扫描 78 区 BOLD，逐 ROI 线性去趋势、去均值、TR=2.1 秒、0.04–0.07 Hz 二阶 Butterworth 带通、filtfilt 前后向、Hilbert 解析信号取 angle。作者对完整序列 1:Tmax 计算；没有手工裁掉首尾。本次用 SciPy odd 延拓 12 帧（3×滤波阶数）复现经典 MATLAB 边界规则；未做 MATLAB/Python 逐样点相等声明。

本次各自使用经哈希核验的 94 区 AAL1PD25 和 400 区 Schaefer 原预处理导出，不是将 78 区结果插值扩展。65 份扫描分别过滤；没有跨扫描滤波。phase_matrices 下每扫描 NPZ 保存原始帧号、ROI、弧度和解析幅度，manifest 保存实际路径、SHA-256 和范围。角度从未做普通 z 标准化。每 ROI 扫描内解析幅度低于其第 5 百分位即标记；同帧至少 20% 的 ROI 被标记则为低可靠帧。另标记首尾各 12 帧。阈值为操作性 QC，主分析保留这些帧；敏感性分析排除边缘、低可靠和以往帧级 QC 未通过的帧。

| atlas | condition | scans | frames | edge | low | prior_qc |
|---|---|---|---|---|---|---|
| AAL94 | CONTROL | 15 | 3150 | 360 | 68 | 2638 |
| AAL94 | OFF | 25 | 5249 | 600 | 122 | 4664 |
| AAL94 | ON | 25 | 5248 | 600 | 82 | 4373 |
| Schaefer400 | CONTROL | 15 | 3150 | 360 | 65 | 2638 |
| Schaefer400 | OFF | 25 | 5249 | 600 | 111 | 4664 |
| Schaefer400 | ON | 25 | 5248 | 600 | 75 | 4373 |
