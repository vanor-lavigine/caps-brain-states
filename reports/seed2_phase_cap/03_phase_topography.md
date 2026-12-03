# 相位拓扑与网络分布

相位拓扑以各帧对齐模板的共同角度后估计。每状态将平均合向量最长的 ROI 设置为显示零角；只有 ROI 间相位差可跨状态解释。颜色覆盖 −π 至 π 的循环范围。每 ROI、网络给出 mean resultant length 和 1−length；合向量短时角度解释较弱。phase_relations.csv 另给出各状态每对网络的跨区复相位关系（余弦、正弦、角度和长度）。

## AAL94

![循环色相拓扑](../../results/seed2_phase_cap/spatial_maps/AAL94/cortical_phase.png)

![全部脑区含深部](../../results/seed2_phase_cap/spatial_maps/AAL94/all_ROIs.png)

| state | network | phase | resultant | circular_variance |
|---|---|---|---|---|
| 1 | VA | -0.14867 | 0.3876 | 0.6124 |
| 1 | VIS | 3.0439 | 0.33814 | 0.66186 |
| 2 | SM | -2.023 | 0.33754 | 0.66246 |
| 2 | VA | -2.2352 | 0.29589 | 0.70411 |
| 3 | SM | -2.9455 | 0.36006 | 0.63994 |
| 3 | VA | -2.4093 | 0.33488 | 0.66512 |
| 4 | SM | 0.22546 | 0.36887 | 0.63113 |
| 4 | VA | -0.29917 | 0.33823 | 0.66177 |

## Schaefer400

![循环色相拓扑](../../results/seed2_phase_cap/spatial_maps/Schaefer400/cortical_phase.png)

![全部脑区含深部](../../results/seed2_phase_cap/spatial_maps/Schaefer400/all_ROIs.png)

| state | network | phase | resultant | circular_variance |
|---|---|---|---|---|
| 1 | VIS | 1.6199 | 0.24696 | 0.75304 |
| 1 | DMN | -0.57015 | 0.24639 | 0.75361 |
| 2 | FPC | -0.14132 | 0.20985 | 0.79015 |
| 2 | SM | -0.48919 | 0.1818 | 0.8182 |
| 3 | FPC | -0.48528 | 0.25374 | 0.74626 |
| 3 | SM | 2.1624 | 0.24409 | 0.75591 |
| 4 | VA | 2.9675 | 0.2593 | 0.7407 |
| 4 | DMN | 0.4348 | 0.24277 | 0.75723 |
