# v01 分析交接

新版 Polystyrene 样本的 [v02 二维标定与 π⁰ 重建](v02.md) 单独记录。

先用浏览器打开 [离线报告](report.html)。正文、表格和所有 PNG 均已嵌入。分章源码依次为 [总览与运动学](overview.md)、[能量与鉴别](energy.md)、[位置扫描](position.md)、[π⁰ 质量](pi0.md)。

**新增 [合作者联合分析交接](collaboration.md)** · [冻结参数与摘要](collaborator_v01.json) · [中央位置](comparison/central.csv) · [宽角迁移](comparison/wide.csv) · [双光子对照](comparison/mass.csv)

## 复现范围

以下命令记录 v01 交接时的工作区。部分 v01 脚本及参考数据来自当时的本地工作区。可从报告仓库单独重建离线 HTML，见[仓库说明](../../README.md)。

从项目根目录或解包后的根目录执行。轻量复现包从已提取的逐事例量开始，重新做拟合、检查和画图。完整的原始文件检查需回到服务器的生产目录。重新画图不会提交 Condor 作业。

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_110a/x86_64-el9-gcc13-opt/setup.sh
export MPLCONFIGDIR=$(mktemp -d)
for step in energy_fit energy_piecewise energy_pid energy_checks energy_plots position pi0_mass pi0_checks pi0_plots acceptance compare_collaborator
do
    python3 "analysis/reco/$step.py" || break
done
```

按上面的先后顺序运行。能量拟合为 π⁰ 提供单光子响应，宽角位置样本为 π⁰ 提供独立角度刻度。对于重新跑原始输入的情形，先按各章的命令生成相应缓存。原始模拟版本为 49e39ec，分析不改变模拟版本。

| 任务与负责人标识 | 数据与证据 | 状态 |
|---|---|---|
| energy / review | output/reco/energy，10 组共 20,000 个单粒子事例。抽取 500 条原始记录核对能量、3×3 求和与缓存。独立复算切值和混淆矩阵。 | 通过 |
| position / resume_position | output/reco/position，HTCondor 235089，208 个作业、880 份 ROOT。10,400 个键与清单一致。 | 已修复 edge 缓存标记，训练和测试各 1,200 个。重绘后四图和 results.json 校验和不变。 |
| pi0 / review | output/reco/pi0，10,000 个强制双光子衰变。8,099 个候选逐个用方向点积复算质量，最大差小于 8×10⁻¹¹ MeV。 | 通过 |
| integration | tools/build_report.py 校验图片，docs/reco/report.html 为单文件报告。 | 使用最终脚本和章节重建 |

主要待验证问题是跨能量的角度与边缘外推、不同能谱中的 PID，以及独立能量点的分段刻度插值。现有测试不包含这些独立新样本。
