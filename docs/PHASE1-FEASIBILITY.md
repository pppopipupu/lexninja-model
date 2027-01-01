# 蕾忍单卡训练可行性记录

> **500 万样本 A0 实测**　[独立评估和出牌策略](../evaluation/a0-5m/README.md) · [逐回合查看器](../evaluation/a0-5m/A0.html) · [归档检查点](../evaluation/a0-5m/lex-bw-8m-a0-u1192.pt)。最终 EMA 贪心策略开启非战斗菜单防循环，独立 1,000 局 61 胜。

> **后续实测**　[Blackwell 尺寸对照、无头规则回归、真实训练吞吐和 PPG 试验](PERFORMANCE.md)。本文保留第一阶段的状态及测试数据。第一阶段调优入口为 `scripts/Run-Pilot.ps1 -Tuned`，性能和 PPG 进展见新记录；当前模型与最新胜率见 [根 README](../README.md)。

> **2026-12-21 无头适配更新**　[版本、复跑方法、真实对局训练记录及实验计划](HEADLESS.md)。已完成 8M 循环模型的普通 PPO 与 Dual-Clip 短测。以下保留适配前的调研记录，其中宿主兼容性、参数量和速度以新文档为准。

## 适配前的可行性评估

2026-12-21，Windows，单人，蕾忍挑战模式关闭。**建议保留 8M 循环模型作为实验组，用普通 4M 先验证模拟器和奖励。** 两者都在本机跑过合成数据。真实蕾忍对局尚未接入训练宿主，没有训练权重或胜率结果。

## 快照与复核

`frozen` 含 276 个只读文件，3,318,820,542 字节。与原文件逐个核对 SHA-256，并复核清单。Steam 和创意工坊仍可正常更新原安装。副本在 Steam 库外，文件之间没有使用链接。保留 BaseLib 工坊包原有的两层目录。训练宿主应按 `snapshot/snapshot.json` 中相对于 frozen 的路径加载，禁用自动发现其他模组。直接双击游戏仍可能访问 Steam、用户设置或存档。

|内容|版本|路径|
|---|---|---|
|STS2 public-beta，build 27301894|v0.115.0 / 5b7e59a8|frozen/game|
|[BaseLib](https://steamcommunity.com/sharedfiles/filedetails/?id=3737335127)|v3.4.10|frozen/mods/BaseLib/BaseLib|
|[RitsuLib](https://steamcommunity.com/sharedfiles/filedetails/?id=3747602295)|0.6.24|frozen/mods/RitsuLib|
|[蕾忍主模组](https://steamcommunity.com/sharedfiles/filedetails/?id=3747530622)|v3.1.4|frozen/mods/LexNinja2|
|蕾忍设置|ChallengeMode=false|frozen/settings/LexNinja2/settings.json|

游戏 224 个文件，三个工坊包 51 个文件，外加蕾忍设置 1 个。未备份其他扩展、存档、其他模组的用户数据或系统运行环境。RitsuLib 已包含全部 compat 和 shared 文件，本机正常游戏日志选择 0.114.0 兼容层。校验时在仓库根目录用 PowerShell 7 运行 `pwsh -NoProfile -File .\scripts\Verify-Snapshot.ps1`。版本和 Steam 清单号见 [snapshot.json](../snapshot/snapshot.json)，原安装位置仅作溯源，见 [sources.json](../snapshot/sources.json)。本地游戏及工坊文件请留在本机。

## 训练宿主需要先解决什么

[SpireNet](https://github.com/YuuLuo/spirenet/tree/192d5c650e8156481db515c67fc5fa182e6c7a13) 的该次提交已解包到 reference，文档和代码可离线查阅。它用 .NET 9 运行游戏逻辑，Python 负责实体编码、批量推理和异步 PPO。网络给每个合法动作打分，并预测价值与辅助目标。[v2.2 权重](https://github.com/YuuLuo/spirenet/releases/tag/v2.2) 对应 v0.114.0 和原版角色。

1. 已用 [准备脚本](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/tools/prepare_game_dir.py) 验证，副本的 sts2.dll 被版本校验拒绝。[运行时](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/SpireHost.Core/Boot/GameAssemblies.cs#L16-L23) 也固定版本。另建工作目录适配 0.115.0，复核 API、补丁、本地化包、词表、catalog 和协议，保留新版本校验。只改哈希不能验证规则正确。
2. [GameBoot](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/host/SpireHost.Core/Boot/GameBoot.cs#L75-L94) 显式跳过 ModManager。需要在模型库和 ID 缓存初始化前接入两个库和蕾忍的规则注册，隔离图形、存档、在线服务和遥测。先验证能按角色 ID `LEX_NINJA2_CHARACTER_LEX_NINJA2` 开局。按本机现有正常游戏日志，主模组注册了 103 张卡、37 个能力、9 件遗物、4 个 run model，另有事件和遭遇。注册数不能直接当成随机卡池大小。
3. 把蕾克拉当前量、本回合是否已消耗、忍术门槛与触发结果、科学忍具动态费用和消耗、挑战模式等公开信息编码进状态或候选动作。模组中文提示写明本回合没用蕾克拉则回合结束获得 1 点。要核对多次使用、减费、回合切换、日志回放与实际结算。避免把隐藏随机数或未公开牌序输入网络。
4. 先固定种子、固定动作回放，对比普通游戏与宿主的起手、合法动作集、血量、蕾克拉、费用、事件和奖励。再跑随机局，单列异常中断、无法处理的事件、超限、未知 ID 和重复回放不一致。不要把宿主错误计为策略死亡。实测吞吐时先试 8、16、24、32 个并发环境，按最快稳定组合计时 30 分钟。记录每秒被学习器实际采用的唯一样本数、过期丢弃率、推理批大小、显存和 CPU 占用。

## 本机测量与预算

Ryzen 9 9900X，12 核 24 线程，系统可见内存 61.6 GiB，RTX 5070 Ti 16 GB。使用本机已有 Python 3.11.13、PyTorch 2.8.0+cu128、NumPy 2.2.6，未改装软件或安装训练环境。可在仓库根目录运行 `python -B tools\benchmark.py`、`python -B tools\benchmark.py --small`、`python -B tools\check_reward.py`。记录见 [基准](benchmark.txt)、[小批量](small-batches.txt)、[奖励检查](reward-test.txt)。

[循环深度研究](https://arxiv.org/abs/2502.05171) 提供了架构思路，在这个游戏上的收益还需实测。采用上游 [SpireNet 模块](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/spire/model.py) 及默认分词器、发布词表、合成卡牌目录和单人战斗帧。宽度 320、10 头、FFN 1504、ID 和条件向量各 64，4 组独立权重，执行顺序 0→1→2→1→2→1→2→1→2→3，残差输出按 10 层初始化。完整反传，未加入循环编号或额外输入投影。新增模组词表和特征会改变总参数量。训练实现还要将循环次数与共享方式写入检查点，推理端也要使用同样的展开顺序。

|模型|参数|80 / 112 token 推理样本每秒，B=64|80 / 112 token 更新样本每秒，B=256|峰值已分配显存 GiB，更新|
|---|---:|---:|---:|---:|
|循环 8M|8,025,924|7,573 / 7,096|3,694 / 2,722|3.84 / 5.15|
|普通 8M 四层|8,025,924|11,693 / 11,582|7,114 / 5,275|2.08 / 2.74|
|上游 4M 四层|4,134,308|12,040 / 11,716|10,332 / 7,605|1.40 / 1.84|

BF16 eager，预热 6 批，3 组各 20 批取中位数。更新使用合成策略与价值损失、反传和 fused AdamW。输入已驻留 GPU，计时不含真实游戏、分词、数据搬运、PPO 优势计算或评估。显存为 PyTorch 已分配峰值，未包含缓存、桌面和真实训练的其他进程。这里的结果不能推断收敛速度。

80 token 下，推理批 8/16/32 时循环模型分别约 1,029/2,099/4,263 样本每秒。按同卡每个样本一次推理一次更新，串行近似为 `1 / (1/推理速度 + 1/更新速度)`，用 B=256 更新得到约 805/1,338/1,979 样本每秒。实际训练还受 CPU、样本丢弃、长序列和批处理影响。下表是预算情景，按连续运行、每个 PPO 样本算一次、1 epoch，未计宿主开发、评测和停机。

|有效决策样本|500/s|1,000/s|1,500/s|
|---|---:|---:|---:|
|1,000 万|5.6 小时|2.8 小时|1.9 小时|
|1 亿|2.31 天|1.16 天|18.5 小时|
|10 亿|23.1 天|11.6 天|7.7 天|
|100 亿|231 天|116 天|77 天|

[上游训练记录](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/docs/TRAINING.zh-CN.md) 的部分 4M 路线累计约 145 亿至 179 亿样本，使用 4 张 5090 和约 180 个 CPU 核。[论文第 3 节](https://arxiv.org/pdf/2612.14299#page=4) 中愚者从零开始的三小时实验在 2,000 局中未获胜，继承通用模型则有明显早期优势。角色、继承样本和硬件都不同，无法把这些数字换成蕾忍达到指定胜率的天数。

## 奖励实验顺序

基线取 [S47](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/configs/runs/S47-regent-4m-v01140.json)。每增一层 +0.01，击败精英 +0.02，Boss +0.1，胜利 +1，死亡 −0.1，hp_coef=0.1。示例中若一条路线多走 10 层后仍死亡，仅楼层就多 +0.1，足以抵消死亡项的绝对值。在同一层同样结局下，走安全房间不会自动多得层数分。精英项本身还会鼓励冒险。

[奖励实现](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/spire/rewards.py#L304-L334) 使用 γΦ(s′) − Φ(s)，Φ 为 0.1 × 当前生命比例，真终局设为 0。[训练入口](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/spire/train.py#L1289-L1291) 会用 GAE 的 γ 覆盖 rewards.gamma，S47 实际为 1。相同初始血量时，完整轨迹的血量项总和相同。合成轨迹实测从满血出发，结算前 10% 和 90% 血量，胜负两类的血量分量都合计 −0.1。短期优势估计、价值误差、截断和探索仍可能影响学到的行为。[辅助预测损失](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/spire/learner.py#L2200-L2209) 中的 aux_hp 和 aux_floors 与即时奖励系数分开测试。

1. 先用普通模式 A0 和 4M 验证战斗、选牌、通关信号。1,000 万样本用来检查学习曲线。保留上游基线，不设必胜目标。若最终目标是 A10，单独用 A10 留出种子评估。
2. 从同一早期检查点分叉。A 保持基线，B 仅将 floor 降至 0.002，C 在 B 上把 hp_coef 置零。先比较 A/B，再比较 B/C。先不改精英和 Boss。各组保持环境、训练预算、探索和辅助损失一致。后续若确认有保守倾向，再单测 aux_hp。不要为囤蕾克拉、故意掉血、无条件升级或打精英次数发额外固定分。
3. 能稳定看到胜局后，另开一组把层数、精英、Boss 一起线性退火到零，保留终局胜负。上游 [shaping_fade_updates](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/py/spire/learner.py#L1059-L1065) 配合 shaping_end_scale=0 可实现，启用后从首次使用开始衰减，不能单独衰减楼层，与 ppo.critic 不兼容。若按 1 亿样本退火、每次 16,384 样本，约 6,104 次更新。这个时长是试验起点。
4. 用同一组未参与训练的 1,000 个种子比较配对胜率、翻胜与翻负、95% 配对置信区间。再按血量与章节分组看可选精英时的路线选择、可升级时的休息率、药水使用、蕾克拉消耗和死因。若胜局少，先看各幕通过率。追踪宿主异常率和有效吞吐。优先以真实通关率选模型。对结构另做同参数普通 8M 与循环 8M 的等时间和等样本比较，避免把奖励与结构一起改。

