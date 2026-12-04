# Franka 机械臂 PPO 训练、鲁棒性评测与跨引擎验证实施手册

适用范围为 Ubuntu x86_64、RTX 4090 与 Franka Reach 仿真。2026 年 12 月 4 日更新。I01 已完成 GPU 训练和轨迹回放。I02 已完成单用例复验和 30 个固定目标的批量评测。I03 已完成五目标开发评测及 A/C 三种子正式配对。I04 的单用例延迟脚本已通过 CPU 队列测试，等待 GPU 试跑。

## 交付目标与优先级

面向的使用者是一名接手策略的机器人控制或测试工程师。他应能在干净环境重跑训练，替换一个 checkpoint，在同一组目标上判定策略是否退化，并在没有 Isaac Sim 的进程中加载发布的策略。

| 阶段 | 自己实现的部分 | 验收证据 |
|---|---|---|
| I01 环境与基线 | 环境体检、固定版本、启动与恢复 | 训练日志、自己的检查点、重载记录 |
| I02 评测器 | 固定目标和初态、坐标变换、逐步判定、逐回合汇总 | 目标集、轨迹、测试、基线表 |
| I03 PPO 对照 | 配置继承、预算控制、三种子配对分析 | 六份实际配置和结果、三组差值 |
| I04 鲁棒性 | 延迟队列、编码器噪声、物理随机化、仿真护栏 | 条件表、扰动轨迹、越界与干预计数 |
| I05 推理与迁移 | 推理契约、数值一致性、P99、MuJoCo 执行接口 | 可加载的发布包、逐样本误差、跨引擎结果 |
| I06 交付 | 自动化测试、复跑说明、失败复盘、交付演练 | 可定位的版本、报告、一次独立复跑 |

首版优先 I01、I02、I03、I04 中的延迟、I05 中的独立 ONNX 推理、I06 中的最小复跑。完整版本再纳入其余压测和 MuJoCo 闭环。每增加一个功能，要能指出它改变了哪份输入、产生了哪份可核对输出。

## I01　在新服务器从零跑通

### 1. 体检并安装

在新服务器的项目仓库根目录执行。体检打印 GPU 型号、驱动、显存、系统内存和项目盘空间。建议为依赖、缓存和实验预留约 100 GB 空间，确认关机后模型和日志会保留。

```bash
bash scripts/check_server.sh &&
bash scripts/setup_i01.sh
```

安装脚本自动查找 Conda，使用或创建 `franka232` 环境，先验证 PyTorch 的 CUDA 设备，再安装 Isaac Sim 5.1.0 和 Isaac Lab v2.3.2。每次安装的输出均保存到单独的 `setup-*/setup.log`。网络中断后可重新执行安装脚本。若终端提示找不到 Conda，在当前用户启用镜像提供的 Conda 或安装 Miniforge 后重试；若 CUDA 检查失败，先核对实例 GPU 分配和驱动。

### 2. 完成训练和独立进程回放

```bash
bash scripts/run_i01.sh
```

训练使用 32 个环境、种子 1000、10 次 PPO 迭代。RSL-RL 从 0 计数，脚本在本轮单独的输出目录查找末次 `model_9.pt`，将项目和 Isaac Lab 提交、实际训练命令、依赖列表、有效配置与模型哈希写到终端打印的 `I01 run` 目录。回放进程校验 checkpoint 后运行一个环境并录制 60 个控制步；视频与回放日志保存在本次尝试的子目录。回放使用相机渲染，首次运行可能需要下载资产。10 轮用于验证训练与重载，位置到达率在 I02 中测量。

### 3. 回放失败时复用本轮 checkpoint

训练和校验文件已写完时，可单独重试回放。从终端复制本轮 `I01 run` 后的目录路径，在以下提示处粘贴。每次尝试使用独立的日志和视频目录。

```bash
read -r -p '请粘贴本轮 I01 run 目录并回车：' run_dir
bash scripts/run_i01.sh replay "$run_dir"
```

### 4. RTX 渲染初始化崩溃时回放仿真轨迹

如果训练已生成并校验 `model_9.pt`，而带相机的回放进程在 `librtx.scenedb.plugin.so` 崩溃，复用该轮 `I01 run` 目录执行轨迹回放。

```bash
read -r -p '请粘贴本轮 I01 run 目录并回车：' run_dir
bash scripts/run_i01.sh replay-trace "$run_dir"
```

脚本在单独的无相机进程中验证同一份权重，记录 60 个仿真控制步的连杆坐标、目标位置、原始策略动作与末端误差。输出保存在 `trace-*/rollout.csv`。随后离线编码 `trace-*/replay-trace.mp4`，用两个正交视图显示连杆原点与目标。终端打印 `I01 trace replay completed:` 时，轨迹和示意视频均已生成。

## I02　先写一个能抓出错误的评测器

### 首个开发用例

激活 `franka232` 后，在项目根目录使用 I01 已校验权重复测：

```bash
run=evidence/i01/smoke-20261202T121617Z-C27f3k
sha256sum --check "$run/checkpoint.sha256" &&
python -u scripts/evaluate_i02.py --checkpoint "$(cat "$run/checkpoint-path.txt")"
```

默认用例 `configs/i02-dev-001.json` 固定七个关节的初始角、零初始速度和基坐标系下的末端目标 `(0.50, 0.10, 0.40) m`。脚本记录 5 秒闭环轨迹。每次输出独立的 `evidence/i02/fixed-*/trajectory.csv` 和 `summary.json`。误差由同一基坐标系下的目标和 `panda_hand` 原点计算，连续 10 次采样落在 20 mm 内（含边界）记为到达，时间取满足第 10 次采样的时刻。若回合提前结束，保留此前的轨迹并按失败计；自动重置后的状态不纳入这次用例。相同权重和用例可以从新进程复制运行。

```bash
python -m unittest discover -s tests
```


1. 在 configs 中保存独立的开发目标集和最终测试集。先手工选择一个可达目标、一个已知起点，做通单回合，再固定 30 组测试用例。每行记录 case_id、初始七关节位置与速度、目标位置与四元数、参考系。按任务可达范围和约定姿态生成，预先检查可达性，不因模型失败而删例。测试集在最终验收前冻结并保存哈希。
2. 读上游 reach_env_cfg.py、config/franka/joint_pos_env_cfg.py 和 config/franka/agents/rsl_rl_ppo_cfg.py，分别回答“观察量是什么、动作控制哪组关节、奖励追踪哪个刚体、每次更新收多少步”。在自己的项目写评测脚本，保留上游版本。
3. 评测时重置机器人，写入固定初态和目标，刷新模拟与策略观测，核对第一帧实际命令。用确定性 actor 推理，关掉非本轮设计的观测噪声。确保目标在 5 秒内恒定，回合超时晚于测量窗口。遇提前结束单独记录，防止把下一局自动重置后的帧接进来。
4. 以 panda_hand 原点作为首版末端。同一基坐标系内计算目标与实测末端的位置误差，单位米，展示为毫米。末端姿态另算角误差，以便解释 Reach 位姿任务中的取舍。读取运行时 control_dt；核心的位置到达判定建议为误差 ≤20 mm 且连续 10 个控制步，明确此为位置指标。
5. 记录首次完成连续 10 步的时间、末 1 秒平均误差、每步动作变化范数、七关节速度 RMS。失败场景进入总回合数，超时标记为空到达时间。比较到达时间时给出共同成功用例数，避免快但经常失败的模型被评成更优。
6. 每个 run 至少写 episodes.csv、逐步轨迹与 summary.json。最少轨迹字段为 run_id、case_id、step、sim_time、目标和实测位姿、关节状态、策略动作、执行动作、done 原因。表格每行是一个回合，可回溯到 checkpoint 哈希和 case_id。

**验收样例**　刚好连续 9 步在阈内应失败，第 10 步应通过；中间越界应重新计数；同一局在平移世界原点后基坐标误差相同；同一目标贯穿全窗。用手算和单测验证，再用同一模型同一用例复跑比较，记录可容许的数值误差。

### 批量评测

[固定目标清单](../configs/i02-holdout-v1.json)使用 5 个 X、3 个 Y 和 2 个 Z 位置，覆盖 30 个目标。所有用例共用开发用例的初始关节角和姿态约定。位置与姿态的[静态逆解检查](../evidence/i02/holdout-v1-kinematic-check.json)使用 Panda 几何和关节限位，策略表现由 Isaac Lab 的闭环轨迹给出。

先抽查三个目标，确认同一权重可以逐个评测，然后用完整清单比较 I03 的正式策略。

```bash
i01=evidence/i01/smoke-20261202T121617Z-C27f3k
sha256sum --check "$i01/checkpoint.sha256" &&
python -u scripts/evaluate_i02_suite.py --checkpoint "$(cat "$i01/checkpoint-path.txt")" \
  --case-id hold-001 hold-015 hold-030
```

每个目标使用独立仿真进程，沿用单用例的 5 秒窗口、20 mm 与连续 10 步判定。批次目录保存目标清单、检查点哈希、每轮轨迹和 `episodes.csv`。省略 `--case-id` 时评测全部 30 个目标。

## I03　做出可归因的 PPO 改进

### 单种子试跑

在 `franka232` 环境、项目根目录运行：

```bash
python -u scripts/run_i03_pilot.py
```

脚本用种子 1000 独立训练 A、B 各 300 次迭代，预算均为 256 环境 × 24 步 × 300 次，共 1,843,200 环境步。A 的 `action_rate` 权重为 0，B 为 −0.001。两组固定关节速度惩罚，关闭会改写这两个权重的课程项。脚本核对解析后的训练配置，并用末次检查点分别在 `dev-001` 上评测。

终端打印 `I03 pilot completed:` 时，`summary.json` 包含两组的到达判定、末端误差、相邻动作的平均 L2 变化量和关节速度 RMS。开发用例用于判断预算和权重是否值得进入正式实验。完整 30 个留出目标用于冻结设置后的配对测试。

单种子 300 轮试跑中，A 与 B 均在开发用例完成 150 步。B 的末秒平均位置误差为 27.85 mm，距离 20 mm 判定阈值还有 7.85 mm。600 轮仍采用同一开发用例和奖励设置。A 在 1.67 秒到达，末秒平均误差为 11.72 mm。B 的相邻动作变化量较 A 小 96.6%，末秒平均误差为 176.16 mm。结果来自种子 1000 的同一用例，轨迹复盘在正式训练前完成。

```bash
python -u scripts/run_i03_pilot.py --max-iterations 600
```

### 复盘 600 轮轨迹

在项目根目录复算已保存的 A/B 轨迹，用同一个控制时间轴找出最接近目标的时刻，以及 B 的误差在哪个方向扩大。

```bash
python -u scripts/analyze_i03_pilot.py \
  --run evidence/i03/pilot-20261202T135733Z-aos7hkts
```

输出位于该 run 的 `analysis/`。JSON 记录最小误差的时刻、回合末误差、末秒速度、按轴残差及轨迹哈希。PNG 叠画位置误差、相邻动作变化、实测关节速度和 B 的 XYZ 残差。图中竖虚线表示 B 的误差最后一次越过「本回合最小误差 + 20 mm」的时刻。从该时刻到回合结束，误差一直高于这个诊断阈值。到达判定仍采用 20 mm 内连续 10 个控制步。

[真实轨迹复盘](../evidence/i03/dev-001-pilot-600-trajectory-analysis.json)中，B 在 0.30 秒最接近目标，误差为 27.81 mm。0.40 秒起持续超出诊断带，最后一帧的基座坐标系残差主要为 +X 129.32 mm 和 +Z 114.99 mm。B 的末秒关节速度 RMS 为 0.062 rad/s，末秒平均误差为 176.16 mm。A 在同一用例达到目标，末秒平均误差为 11.72 mm。

### 用相同预算试一个较轻的惩罚

开发候选 C 使用 `action_rate=-0.0003`，按已完成的 A/B run 继承其实际预算、种子和固定用例。脚本核对参考配置与训练实际配置，然后只训练 C。

```bash
python -u scripts/run_i03_pilot.py \
  --reference-run evidence/i03/pilot-20261202T135733Z-aos7hkts \
  --candidate-weight -0.0003
```

先用 `dev-001` 检查是否到达，再与 A 比较末秒误差和相邻动作变化。开发集的结论用于冻结候选配置。随后用三个训练种子和 30 个固定目标做正式对照。

### 以 C 为对照加重位置误差惩罚

[600 轮 C 实测](../evidence/i03/dev-001-pilot-600-C.json)中，相邻动作变化量较 A 下降 42.0%，末秒平均误差为 47.34 mm，超过 20 mm 到达阈值。D 保持 C 的动作变化率权重 −0.0003、实际训练预算和固定用例，只把 `end_effector_position_tracking` 的权重由 −0.2 调至 −0.3。

```bash
python -u scripts/run_i03_pilot.py \
  --reference-run evidence/i03/pilot-20261203T105228Z-8d3gcjbb \
  --position-tracking-weight -0.3
```

C 与 D 用于检查提高位置误差代价后的变化。A 的末秒误差和动作变化量用于评估候选策略的精度和平滑度。

[600 轮 D 实测](../evidence/i03/dev-001-pilot-600-D.json)中，最小误差由 C 的 45.56 mm 降至 25.36 mm，末秒误差由 47.34 mm 变为 50.21 mm，动作变化量由 1.3800 降至 0.1250。这个开发目标上仍只有 A 达到 20 mm、连续 10 步的标准。

### 核对多个开发目标

用 [5 个开发目标](../configs/i03-development-v1.json)复评现有 A、B、C、D 检查点。每组目标统一初态、姿态、5 秒评测窗和指标判定。开发目标与 30 项正式目标无重叠。对照每组的成功数、末秒平均误差及动作变化量，再检查同一目标上收益是否一致。批量汇总的均值使用有完整 150 步记录的回合，逐用例到达表保留全部回合。

5 个目标已通过 [静态 Panda 逆解检查](../evidence/i03/development-v1-kinematic-check.json)。在项目根目录与 `franka232` 环境执行：

```bash
(
  set -e
  ab=evidence/i03/pilot-20261202T135733Z-aos7hkts
  c=evidence/i03/pilot-20261203T105228Z-8d3gcjbb
  d=evidence/i03/pilot-20261203T110455Z-naqna91r
  for item in "A:$ab" "B:$ab" "C:$c" "D:$d"; do
    group="${item%%:*}"
    result="${item#*:}/$group"
    printf '\n%s\n' "I03 development check: $group"
    sha256sum --check "$result/checkpoint.sha256"
    python -u scripts/evaluate_i02_suite.py \
      --suite configs/i03-development-v1.json \
      --checkpoint "$(cat "$result/checkpoint-path.txt")"
  done
)
```





1. 把公共配置、A 和 B 的差异配置分开。A 的动作变化率惩罚权重设为 0；B 初选固定 −0.001。两组均关闭 action_rate 和 joint_vel 的课程调度，固定相同的关节速度惩罚，例如 −0.0001。检查实际生效的 reward manager 权重，记录训练初、中、末三个采样点。
2. 在开发集先用一个种子测是否能学到目标，也测一轮需要多久。建议起点为 256 个并行环境、24 步 rollout、300 次迭代。每组每种子为 1,843,200 环境步。若两组都学不动，先在开发集重新定共同预算，保存预算变更原因，随后冻结设置并重跑正式两组。
3. 正式使用 1000、1001、1002 三个训练种子。两组按相同种子独立从头训练，使用相同网络、优化器、目标采样和预算，预先约定使用末次检查点。把完整解析配置和执行命令放在对应 run 目录。
4. 六个策略统一在冻结的 30 个用例上评测，即 180 个标称评测回合。每个种子给出 A、B 的到达率、误差与平滑度，以及 B−A 配对差值；再汇总三种子的范围或均值。30 个目标共享训练出来的模型，独立训练重复次数为 3。
5. 事先定义选择规则。在开发集约定可接受的到达率损失及希望降低的动作波动，再冻结候选。最终测试完整呈现，包括原版占优的指标。曲线至少画一个相同目标下两种策略的误差随时间变化、动作变化或关节速度。

**验收**　能够从原始逐步轨迹重新算出报告；能够解释收益伴随的代价；额外的学习率、权重调度或质量随机化要有独立实验编号。

### 冻结 A/C 正式对照

[开发批次结果](../evidence/i03/development-v1-results.json)包含 20 个完整回合。五个目标上 A 到达 2 个，B、C、D 各为 0 个。C 的平均动作变化量比 A 低 46.1%，末秒平均误差为 50.72 mm。正式阶段定量验证这一取舍，保留所有评测结果。

[正式设计](../configs/i03-formal-v1.json)固定训练种子 1000、1001、1002，600 次 PPO 迭代，各组均用末次检查点。A 和 C 的位置跟踪权重均为 −0.2，动作变化率权重分别为 0 和 −0.0003。正式评测使用这一设计中记录哈希的 30 个留出目标。

种子 1000 可重用已训练的检查点。配对入口核对训练配置、上游版本、种子、检查点哈希和目标哈希。

```bash
python -u scripts/evaluate_i03_pair.py --seed 1000 \
  --a-run evidence/i03/pilot-20261202T135733Z-aos7hkts \
  --c-run evidence/i03/pilot-20261203T105228Z-8d3gcjbb
```

每个种子输出一份 30 行 `pairs.csv`，含同一目标的 A 与 C 结果。到达数使用全部用例，末秒误差与动作变化的配对差使用双方完整回合，到达时间差使用双方都到达的用例。后两组训练用 `python -u scripts/run_i03_pilot.py --formal-seed 1001` 与 `--formal-seed 1002`。每个多组训练目录包含其 A 和 C，可作为该种子配对命令的两个来源。

[种子 1000 的正式结果](../evidence/i03/formal-v1/seed-1000.json)已完成 30 对回合。A 到达 11 个目标，C 到达 1 个，双方共同到达 0 个。C 的平均动作变化量下降 50.2%，末秒平均误差增加 15.62 mm。A 有 8 个失败目标进入过 20 mm 范围，C 的 29 个失败目标的最小误差均超过 20 mm。

| 训练种子 | A 到达 | C 到达 | C 的动作变化量降幅 | 末秒平均误差差值 C−A |
|---|---:|---:|---:|---:|
| [1000](../evidence/i03/formal-v1/seed-1000.json) | 11/30 | 1/30 | 50.2% | +15.62 mm |
| [1001](../evidence/i03/formal-v1/seed-1001.json) | 1/30 | 0/30 | 75.6% | +44.23 mm |
| [1002](../evidence/i03/formal-v1/seed-1002.json) | 0/30 | 1/30 | 94.8% | −47.98 mm |

三种子共 90 对完整回合。A 到达 12/90，C 到达 2/90，双方共同到达 0 次，到达时间的配对差为空。各训练种子等权时，A 到 C 的平均相邻动作 L2 变化量从 2.483 降到 0.713，关节速度 RMS 从 1.692 降到 1.088 rad/s，末秒平均误差从 75.34 mm 升到 79.29 mm。C 在每个种子上都降低了动作变化量，末秒误差差值随种子改变方向。这些结果描述六份权重在同一组 30 个目标上的表现。C 保留作平滑度对照。 [三种子汇总](../evidence/i03/formal-v1/aggregate.json)

在相同配置下补齐剩余种子。续跑使用本次训练完成消息中打印的路径：

```bash
(
  set -eo pipefail
  for seed in 1001 1002; do
    log="$(mktemp -t "franka-i03-${seed}-XXXXXX")"
    python -u scripts/run_i03_pilot.py --formal-seed "$seed" | tee "$log"
    run="$(awk '/^I03 pilot completed: / {sub(/^I03 pilot completed: /,""); sub(/[/]summary[.]json$/,""); print}' "$log")"
    test -f "$run/summary.json"
    python -u scripts/evaluate_i03_pair.py --seed "$seed" --a-run "$run" --c-run "$run"
  done
)
```


### 姿态奖励单变量试验

种子 1001 的 A 组在同一批五个开发目标上，`model_500` 的末秒平均位置误差为 36.81 mm，`model_599` 为 103.03 mm。末次权重的两个诊断用例在 1.30 s 和 1.20 s 离开 20 mm 范围，之后没有再次进入。最近点至最后一步，`dev-001` 的位置误差由 10.51 mm 增至 107.32 mm，姿态误差由 15.65° 降至 12.11°。`dev-003` 的位置误差由 9.88 mm 增至 98.47 mm，姿态误差由 16.82° 降至 9.13°。这些记录来自服务器的 `evidence/i03/budget-seed1001-QxE7nA`，用于提出姿态奖励可能影响位置保持的假设。

E 从头复用 A 的种子 1001、600 次迭代、256 个环境、每次 24 步、动作变化率权重 0 和其余奖励项。首次候选把姿态跟踪权重从 −0.1 调至 −0.03。脚本读取参考运行的实际权重，并核对新运行解析后的权重、训练预算和种子。固定末次权重进入同一批五个开发目标，记录到达数、保持步数和末秒位置误差。各用例的 `trajectory.csv` 同时保留姿态误差与关节目标。姿态权重改变了训练回报的定义，效果以实际闭环指标衡量。

在服务器的 `franka232` 环境与仓库根目录执行。

```bash
bash scripts/run_i03_orientation_probe.sh
```

A 的对应开发评测在 `evidence/i03/budget-seed1001-QxE7nA/model-599`。E 用相同的种子 1001 和五个目标，将位置到达数从 0/5 提高到 3/5，末秒平均位置误差从 103.03 mm 降到 36.92 mm，末秒平均姿态误差从 11.85° 增至约 45.48°。E 的 `dev-001` 保持了 122 步，末秒误差为 15.46 mm。`dev-003` 和 `dev-004` 分别保持 12 和 10 步，末秒误差均超过 20 mm。这次开发试验量化了位置保持改善及其姿态代价。[A/E 逐目标实测](../evidence/i03/orientation-probe-1001.json)

可用相同流程试验中间权重 −0.06。查看它是否相比 −0.03 缩小姿态误差，并保留持续位置保持能力。输出中的 E 是当前候选，训练配置和日志会记录实际权重。

```bash
bash scripts/run_i03_orientation_probe.sh -0.06
```

## I04　把鲁棒性和护栏变成可执行测试

### 控制延迟试跑

复用 I03 的 A 组种子 1000 权重。它在 `dev-001` 的历史结果约为 1.67 秒到达，末秒平均误差 11.72 mm，适合检查 0 步条件能否复现。每次评测固定权重、初态、目标和 5 秒评测窗口，只切换控制步延迟。当前控制周期约 33.3 ms，1、2 步分别对应约 33.3、66.7 ms 的仿真时间。

在服务器上激活 `franka232` 后执行。

```bash
cd "$HOME/embodied_internship/isaaclab-franka-ppo" &&
git pull --ff-only &&
(
  set -e
  ref=evidence/i03/pilot-20261202T135733Z-aos7hkts/A
  sha256sum --check "$ref/checkpoint.sha256"
  checkpoint="$(cat "$ref/checkpoint-path.txt")"
  mkdir -p evidence/i04
  out="$(mktemp -d "$PWD/evidence/i04/delay-dev001-XXXXXX")"
  for delay in 0 1 2; do
    python -u scripts/evaluate_i02.py --checkpoint "$checkpoint" \
      --case configs/i02-dev-001.json --delay-steps "$delay" \
      --output-dir "$out/delay-$delay"
  done
  printf 'I04 delay outputs: %s\n' "$out"
)
```

`trajectory.csv` 逐步记录 `policy_action_*`（策略当前输出）、`applied_action_*`（环境接收的动作，含包装器裁剪）和 `joint_target_rad_*`（映射后的关节目标）。1 和 2 步条件下，前 1 或 2 条关节目标保持初始位置，随后环境按顺序执行缓存命令。比较各组的 `summary.json` 前先核对轨迹偏移和 0 步条件。该开发目标用于检查接线与日志，正式延迟结论使用冻结目标组。

| 顺序 | 实现与控制变量 | 指标与验收 |
|---|---|---|
| 1 控制延迟 | 在策略输出与执行器之间加 FIFO，独立测 0、1、2 个控制步。每局清空历史，用与初态相符的保持命令填充。记录原始动作与实际施加的动作 | 对输入序列做单测，逐步核对偏移。报告到达率、稳态误差、控制周期和换算后的延迟毫秒数 |
| 2 编码器噪声 | 只在策略读取关节位置时加零均值高斯噪声，例如标准差 0.005、0.01 rad；以仿真真值评分。各策略复用相同噪声序列 | 固定种子重复，记录噪声尺度与训练时实际噪声范围。范围重叠的条件标为噪声敏感性测试，仅将确实留出的条件称为 OOD |
| 3 物理随机化 | 在开发集确定一个共同奖励配置，用标称质量训练与仅随机化 panda_hand 质量训练作比较。建议训练倍率 0.85–1.15，留出 0.75、1.25，标称 1.0。记录实际质量和惯量更新规则 | 三种子复用同一任务预算和目标集。若标称策略与 I03 配置完全匹配可直接复用，通常只需追加三个随机化训练 run |
| 4 仿真护栏 | 在动作映射后检查关节目标软限位，按固定参考系检查末端工作空间。记录拒绝、裁剪或保持命令的具体行为。在每个物理步检查实际状态，覆盖穿越围栏的情况 | 分列请求越界、护栏干预、实际越界、最小边界余量和任务完成。用刻意越界的测试用例确认护栏能触发，正常用例单独汇总 |

每种扰动先单独测，再决定是否加组合工况。若要求“观察到零违规”，按实际测试范围写成“某版本、某条件、N 局中实际越界 0/N”，并注明采样频率、干预数与成功率。末端工作空间限位只覆盖所监测的点。这里交付的是仿真测试证据。

## I05　把策略交给独立推理程序，再做跨引擎闭环

1. 从明确选定的 checkpoint 导出确定性 actor 的 ONNX。发布目录放 policy.onnx、manifest.json、真实观测样本和对应的参考动作。manifest 记录名称、形状、dtype、关节顺序、观察项排列、单位、四元数顺序、基坐标系、默认关节姿态、动作缩放、裁剪、控制周期与模型哈希。观测归一化以该 checkpoint 的实际设置为准，声明放在哪里以及是否启用。
2. 在独立 Python 环境用 onnxruntime 和 numpy 加载。使用不同回合、含失败或边界状态的至少 1,000 条真实观测，批大小 1，对比 PyTorch 和 ONNX 原始动作及映射后的关节目标。FP32 可先约定最大绝对误差 1e−4 作项目验收线，报告最大和分位数误差；超限时逐层检查输入排列、归一化、确定性输出、裁剪和 dtype。
3. 固定硬件、运行后端、线程、batch=1。预热后计时，例如 100 次预热加 10,000 次正式测量；异步后端需等待输出完成。分别报告纯模型推理和“观测组装到关节命令输出”的 P50/P95/P99、超周期次数。与实测控制周期比较，记录版本和测试负载。
4. MuJoCo 使用同一 Franka 型号的固定版本模型。第一关，用同一组关节角对比基座到末端的正运动学；第二关，用同一单关节阶跃命令对比响应；第三关，使用相同观测比较 ONNX 动作，最后才跑策略闭环。先固定 3–5 个可达目标，两引擎共享起点、目标、控制周期、动作尺度和评分程序。
5. 固定策略权重和测试前约定的接口，记录两引擎结果、失败轨迹及差异从哪一关出现。若根据测试结果再调增益或其他参数，建立新版本并报告调参前结果。按不同引擎闭环分别呈现成功数与误差。

**验收**　无 Isaac Sim 依赖的环境能运行推理样例，输出与保存的参考值一致；P99 测量可复跑。MuJoCo 完成情况按实记录，ONNX 数值一致性与跨引擎控制效果分别验收。

## I06　让接手工程师能完成一次交付验收

| 位置 | 最小交付 |
|---|---|
| configs/ | 公共训练配置、A/B 差异、冻结用例、扰动范围 |
| src/ | 评测指标、扰动与护栏、动作与观测适配 |
| scripts/ | 环境检查、训练、评测、ONNX 导出和基准、结果汇总 |
| tests/ | 连续步数、坐标、延迟、限位、无仿真器 ONNX 样例；CPU 可执行部分进入 CI |
| evidence/ | 实际命令、环境摘要、训练与评测 CSV、曲线与失败回放索引 |
| releases/ | manifest、模型校验和、取得权重的路径和复跑命令 |

顶层 README 用一页回答“运行哪个任务、如何重跑、结果差多少、在哪些条件退化、如何回滚”。重跑时每次生成独立 run 目录；重复调度前校验已完成产物的哈希，避免覆盖原实验。区分 CI 中的纯 Python 测试与 GPU 上实际通过的端到端验收。发布前从新的 shell 或工作目录，用 README 复现一个指定 case 和 ONNX 样例，对比数值。大型资产按原许可获取，记录来源和版本。

复盘至少选一个失败：记录模型与 case_id，定位第一处偏差，列出假设，设计最小验证，最后记录结论和剩余不确定性。即使增强策略退化，这份复盘也属于项目交付物。

## 官方入口

- [Isaac Lab v2.3.2 固定版本安装、训练与项目结构](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/quickstart.html)
- [Isaac Sim 5.1 系统要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)
- [Franka Reach 环境源码，固定 tag](https://github.com/isaac-sim/IsaacLab/tree/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach)
- [RSL-RL 训练与回放入口，固定 tag](https://github.com/isaac-sim/IsaacLab/tree/v2.3.2/scripts/reinforcement_learning/rsl_rl)
- [Miniforge 安装](https://github.com/conda-forge/miniforge)
