# 蕾忍无头训练 · 版本、验证和实验计划

> **后续实测**　[Blackwell 尺寸对照、无头规则回归、真实训练吞吐和 PPG 试验](PERFORMANCE.md)。本文保留第一阶段的状态及测试数据。第一阶段调优入口为 `scripts/Run-Pilot.ps1 -Tuned`，性能和 PPG 进展见新记录；当前模型与胜率见 [根 README](../README.md)。

更新于 2026-12-21，Windows 11 本机，单人，挑战模式关闭。

**当前进度（截至 2026-12-21）**　SpireHost 能跑蕾忍对局，Python 能读取蕾克拉、给合法动作打分，并在 RTX 5070 Ti 上训练 8M 循环模型。普通 PPO 和 Dual-Clip 都跑过真实游戏逻辑的异步短测。现有检查点仅用于验证训练过程，尚无可报告的策略胜率。长训前优先核对规则和观测；后续实测胜率见 [根 README](../README.md)。

## 复跑

在 PowerShell 7 中运行。当前借用本机已有的 Python 3.11.13、PyTorch 2.8.0+cu128、NumPy 2.2.6。可用等效解释器替换。宿主面向 .NET 9，需要可构建 net9.0 的 SDK 和 .NET 9 运行时。首次还原可能访问 NuGet。

```powershell
Set-Location -LiteralPath "C:\path\to\repo"
$python = "C:\path\to\venv\Scripts\python.exe"
.\scripts\Build-Headless.ps1 -Python $python
& $python -B .\tools\smoke.py --ppo
.\scripts\Run-Pilot.ps1 -Python $python
.\scripts\Run-Pilot.ps1 -Python $python -DualClip -Updates 12 -Seconds 150
```

- [构建脚本](../scripts/Build-Headless.ps1) 核对冻结清单和文件，首次准备本地游戏程序集，构建宿主、导出词表、运行 8 组确定性检查和资源协议测试。重新生成的文件写在工作目录。构建仍有可空性警告，见 [重建日志](../logs/rebuild.log)。
- [smoke.py](../tools/smoke.py) 加 `--ppo` 还会检查裁剪梯度、配置校验、真实样本更新、共享层权重改变和检查点读回后的 logits。
- [短训脚本](../scripts/Run-Pilot.ps1) 默认从头初始化，12 个环境，最多 4 次更新，150 秒上限。每次分别生成 `logs/<实验名>.json` 和 `src/SpireNet/runs/<实验名>/`。看 `train_state.json` 的 updates、samples_seen、errors 和 `metrics.jsonl` 的停止原因。超时也可能先停。请分开跑各组，避免争 GPU。
- 训练不需要启动游戏客户端。无需向 Steam 目录安装任何文件。未建立常驻训练任务。

## 版本与边界

|组件|固定版本与提交|本次使用方式|
|---|---|---|
|STS2 public-beta|v0.115.0 · build 27301894 · 5b7e59a8|从 [冻结清单](../snapshot/snapshot.json) 指向的游戏副本准备运行时|
|[蕾忍](https://github.com/Flimsyyy/LexNinja2/tree/v3.1.4)|v3.1.4 · `f5c25d87a3a3ca62263e80754ce63789841aa5a7`|原仓库在 `src/LexNinja2`，训练版单独编译|
|[BaseLib](https://github.com/Alchyr/BaseLib-StS2/tree/v3.4.10)|v3.4.10 · `549bda652283239814fa4c5497bd33a8f5595fdf`|源码在 `src/BaseLib-StS2`，链接冻结的 BaseLib.dll|
|[RitsuLib](https://github.com/BAKAOLC/STS2-RitsuLib/tree/v0.6.24)|v0.6.24 · `a49d25e3c4c3eaf308f431970775e0b2fe19462c`|源码在 `src/STS2-RitsuLib`，链接冻结的 compat/0.114.0 和 shared，匹配原客户端日志|
|[SpireNet](https://github.com/YuuLuo/spirenet/tree/192d5c650e8156481db515c67fc5fa182e6c7a13)|`192d5c650e8156481db515c67fc5fa182e6c7a13`|上游适配 v0.114.0，原始快照留在 reference，本地开发在 [src/SpireNet](../src/SpireNet)|

三个模组仓库按标签克隆，工作树均保留上游状态。两个依赖的源码用于核对注册和补丁，未重新编译。后续修改训练版请改 [LexNinja.Headless](../src/SpireNet/host/LexNinja.Headless)，不需要改原仓库。reference 内的其他蕾忍下载副本不参与构建。冻结范围是游戏、模组与设置，Python、驱动、SDK 和包缓存仍依赖本机。请将游戏文件和派生产物留在本机。

## 宿主和训练版改动

1. 更新了游戏程序集、运行时和本地化校验，以及 v0.115.0 的统计、伤害预览、愚者等 API。保留版本和哈希检查。原版 Conductor 多次触发的兼容处理还需专门回归。
2. [宿主配置](../src/SpireNet/py/configs/hosts/lexninja.toml) 通过 `SPIRE_LEX=1` 启用蕾忍。[启动代码](../src/SpireNet/host/LexNinja.Headless/NinjaBootstrap.cs) 仅绑定一个内存模组，按名单启用 RitsuLib 规则补丁，覆盖模型标识和克隆、资源支付、事件、解锁及古神对话。沿用宿主测试档案，不扫描其他工坊模组。
3. 训练版移除了蕾忍遥测、音频、动画、FX、展示等待、控制台与更新入口，不打包美术和音频资源。保留框架所需的资源路径属性与本地化文本。修正了无特效时提前退出导致伤害漏结算的路径，保留规则效果。依赖 DLL 仍含上游功能，未启动整套 UI、更新或遥测初始化。未做全进程网络抓包审计。
4. 修复了模型克隆后 YiCut 资源消耗、精英及 Boss 解锁、OROBAS 资源图标、DARV 关键词和 THE_ARCHITECT 对话等路径。单人全局观测槽 62、63 分别传当前蕾克拉与本回合是否消耗，Python 侧对前者做 symlog，后者用二值。挑战模式固定为关闭。
5. 本地词表哈希 `A08F7B3B`，catalog 哈希 `F38155B3`，导出报告的 catalog_problems 为空。角色按 `LEX_NINJA2_CHARACTER_LEX_NINJA2` 查找，本次 ID 为 11。宿主、词表、Python 编码和检查点应成套使用。没有验证上游权重可以直接加载。

## 8M 模型

[模型实现](../src/SpireNet/py/spire/model.py) 的 `lex-loop-8m` 实测 **8,047,684 个可训练参数**。宽度 320，10 头，前馈层宽 1,504，ID 嵌入 64。独立参数共四层，前向按 `0 → (1 → 2) × 4 → 3` 执行十层。四圈共享两层 Core，梯度贯穿各圈。预留 `lex-8m` 同规模普通模型和上游 `4m` 作对照。循环节省独立参数，十层前向和反向仍有计算成本。

[短测配置](../src/SpireNet/py/configs/runs/lex-a0-loop8-pilot.json) 采用单人 A0、seed 1217、一个 actor、12 个宿主，推理和学习共享 cuda:0。每轮约 2,048 个样本，minibatch 512，microbatch 64，epochs 1，学习率 1e-4，clip 0.2，KL 目标 0.01，最大滞后 4，宏微 GAE 的 γ=1、λ=0.99。未开快速学习器和 CUDA Graphs。

## 验证记录

|测试|结果|证据范围|
|---|---|---|
|[蕾克拉与训练冒烟](../logs/smoke.txt)|种子 42，初始 2，握手后 3，回合未花费升至 4，YiCut 造成伤害并降到 2，换回合仍为 2 且消耗标志复位|真实宿主协议、Python 编码、两种 PPO 各 134 个样本和一次更新，检查点回读通过|
|[确定性](../logs/determinism.json)|8 组同种子，差异与模块计数差异均为 0|同进程复跑，尚需和正常客户端对照|
|[常规随机对局](../logs/fuzz256.json)|A0、A10 各 128 局，共 12,838 次决策，256 负，0 中止|只验证稳定性，随机策略没有通关|
|[后期路径测试](../logs/long12.json)|调试初始 HP 设为 3,000，12 局中 4 胜 8 负，0 中止|只验证后期流程和胜利终点，不能计入正常胜率|

### 本机异步训练短测

Ryzen 9 9900X、RTX 5070 Ti 16 GB。以下按学习器实际消费样本除以训练入口计时，包含进程预热。各组独立从头启动，异步调度会改变采样顺序。

|配置与记录|更新|学习样本|完成局数|耗时|样本/秒|
|---|---:|---:|---:|---:|---:|
|[PPO](../src/SpireNet/runs/lex-a0-loop8-pilot/train_state.json)|4|8,235|135|27.32 秒|301|
|[Dual-Clip](../src/SpireNet/runs/lex-a0-loop8-dual3-20261221-214255-534/train_state.json)|4|8,395|135|34.77 秒|241|
|[Dual-Clip](../src/SpireNet/runs/lex-a0-loop8-dual3-20261221-214403-585/train_state.json)|12|25,157|327|65.18 秒|386|
|[Dual-Clip，含触发计数](../src/SpireNet/runs/lex-a0-loop8-dual3-20261221-214522-298/metrics.jsonl)|8|16,818|265|47.29 秒|356|

四组均无宿主中止、崩溃或溢出，未记录正常胜局。最后一组 8 轮的最大策略版本滞后为 2，单轮普通 clipfrac 最高约 10.48%，但 **dual3_candidates 合计为 0**。前三组未记录这一指标。裁剪公式另有构造样本验证。这批观测支持继续用普通 PPO 做基线，不能排除训练后期出现极端概率比的可能。

仅按较长两组的 356–386 样本/秒等比例计算，1,000 万样本约 7.2–7.8 小时，1 亿约 3.0–3.3 天。单次短测最长只有 65 秒，后期局长、批量和机器负载均会影响速度。该换算仅供安排试验，不预测达到某胜率的时间，也不能用于比较算法优劣。

## PPO 的优化顺序

**先保留普通 PPO。** 先看采样策略和当前策略差异有多大，再决定是否需要第二道裁剪。以下是三个可分开测试的方向。

1. **异步采样的新鲜度。** [OpenAI Five 的实测](https://arxiv.org/pdf/1912.06680#page=14) 显示，Dota 2 实验里人为多滞后约 8 个策略版本就明显拖慢学习，后期系统力求保持在 0–1 版。这个阈值不能直接移植。蕾忍先比较 max_staleness 取 4 和 2 的有效样本/秒、丢弃率、staleness_mean/max、approx_kl、grad_norm、每小时过幕率。保留当前 KL 学习率调节，不同时修改 epoch 数。
2. **腾讯 Dual-Clip。** [腾讯《王者荣耀》论文](https://arxiv.org/pdf/1912.09729#page=5) 针对负优势样本在动作概率比过大时造成的异常更新。令 r 为当前策略与采样策略对已选动作的概率之比，A 为策略实际使用的优势。先算普通 PPO 的 L=min(rA, clamp(r,1−ε,1+ε)A)，只在 A<0 时换成 max(L,cA)。例如 ε=0.2、A=−2、r=5、c=3 时，目标从 −10 限到 −6。这只限制部分样本的梯度，无法直接改变层数和血量的奖励偏好。
   
   [学习器](../src/SpireNet/py/spire/learner.py) 和 [快速路径](../src/SpireNet/py/spire/trainstep.py) 共用裁剪函数。默认关闭，`-DualClip` 使用本地试验值 c=3，配置要求 c 有限且大于 1。当前禁止同时启用 decoupled_clip_anchor，尚未核实联合目标。新增 `dual3_candidates` 和 `dual3_frac` 在两组都按 A<0 且 r>3 统计，分母只计有效策略样本。它们固定监测 c=3，不会随自定义 c 改变。普通 clipfrac 统计的是越过 1±ε 的比例。若第二道裁剪一直很少触发，不值得优先调 c。
3. **分阶段训练。** [OpenAI 的 PPG](https://proceedings.mlr.press/v139/cobbe21a.html) 将策略更新和周期性辅助学习分开，用 KL 约束保留原策略。若掉血、层数等辅助预测提高了拟合、却伴随通关率降低，先单独降低相关辅助损失权重。确认存在干扰后再试 PPG 式阶段训练，保留合法动作掩码，计入额外算力成本。当前未实现 PPG。

## 奖励与后续验收

[实际奖励实现](../src/SpireNet/py/spire/rewards.py) 沿用楼层 +0.01、精英 +0.02、Boss +0.1、胜利 +1、死亡 −0.1。多活 10 层可多得 0.1，即使最后仍然失败。血量项是 γΦ(s′)−Φ(s)，Φ=0.1×血量比例，真终局置零。γ=1 且起点相同时，完整轨迹的血量项总和相同。截断、GAE、价值误差和共享特征仍可影响短期行为。辅助预测损失与奖励系数要分开测。

|优先级|下一步|判断依据|
|---|---|---|
|P0|同版本正常客户端和无头宿主按种子、动作逐步对照，覆盖 X 费、多次消耗、科学忍具、自动出牌、复制卡、减费、古神和跨幕事件|逐项比资源、血量、伤害、合法动作、可见牌区和随机结果。转为回归样例，校验没有泄露隐藏牌序|
|P1|用 6、12、18 个环境分别做至少 15 分钟稳态测试，再复测快速路径及 CUDA Graphs|剔除启动耗时，看有效样本、版本滞后、内存、异常和非法动作。先用 A0 做 1,000 万样本学习曲线试验|
|P2|固定网络和预算，从同一检查点分别测试原奖励、仅 floor=0.002、再加 hp_coef=0|胜局稀少时先看各幕通过率。记录相同章节和血量下的精英选择、可升级时休息率、药水使用及蕾克拉消耗。胜局稳定后另试逐步淡出非终局进度奖励|
|P3|固定奖励，独立比较普通 PPO 与 Dual-Clip，再比较普通 4M、普通 8M 和循环 8M|做等样本和等墙钟时间两种比较。用相同 1,000 个留出种子配对评估 A0、A10，报告胜负翻转和配对置信区间。重复训练种子，避免只选幸运的一次|

前期合成基准、快照来源和原始奖励推导保留在 [第一阶段可行性记录](PHASE1-FEASIBILITY.md)。以上各阶段为计划，未启动长训。

