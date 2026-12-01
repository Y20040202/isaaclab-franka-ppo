# Franka 机械臂 PPO 训练、鲁棒性评测与跨引擎验证实施手册

适用范围为新 Ubuntu x86_64 NVIDIA 服务器、单张 RTX 级 GPU、仿真任务 Franka Reach。当前阶段为规划。服务器规格、训练吞吐、策略效果和部署性能均待实测。2026 年 12 月 1 日版。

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

### 1. 登录新服务器，在用户目录建项目并做体检

以下是可以直接运行的 Bash。登录地址使用新实例控制台给出的地址。若挂载了持久化数据盘，可以把 ROOT 改成数据盘中的项目路径，后续终端统一设置同一值。

```bash
export ROOT="$HOME/embodied_internship/isaaclab-franka-ppo"
mkdir -p "$ROOT"/{external,configs,src,scripts,tests,evidence/i01,releases}
cd "$ROOT"
{
  cat /etc/os-release
  uname -m
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  free -h
  df -h "$ROOT"
  command -v git
  command -v conda || true
} 2>&1 | tee "$ROOT/evidence/i01/server-check.log"
```

核对 x86_64、GPU 可见、项目盘空间及驱动兼容性。建议项目盘至少留 100 GB 给依赖、缓存和实验。检查平台是否会在关机时回收系统盘，把证据和权重放在持久化位置。若没有 Conda，优先启用服务器镜像已有环境管理器，或按 Miniforge 官方安装说明为当前用户安装，重新登录后确认 `conda info --base` 有输出。GPU 不可见时先查实例是否挂载 GPU、镜像是否包含驱动。

### 2. 安装固定组合

首次安装在 Bash 中整块运行。下面按全新环境命名。若网络中断，定位日志里的最后一个成功步骤，从失败步骤继续，已有环境直接激活。

```bash
(
  set -eo pipefail
  export ROOT="${ROOT:-$HOME/embodied_internship/isaaclab-franka-ppo}"
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda create -y -n franka232 python=3.11 pip
  conda activate franka232
  python -m pip install --upgrade pip
  python -m pip install torch==2.7.0 torchvision==0.22.0 \
    --index-url https://download.pytorch.org/whl/cu128
  python -m pip install 'isaacsim[all,extscache]==5.1.0' \
    --extra-index-url https://pypi.nvidia.com
  git clone --branch v2.3.2 --depth 1 \
    https://github.com/isaac-sim/IsaacLab.git "$ROOT/external/IsaacLab"
  cd "$ROOT/external/IsaacLab"
  ./isaaclab.sh --install rsl-rl
  python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
  git rev-parse HEAD > "$ROOT/evidence/i01/isaaclab-commit.txt"
  python -m pip freeze > "$ROOT/evidence/i01/pip-freeze.txt"
)
```

### 3. 跑通 10 次迭代，再重载自己的检查点

```bash
(
  set -eo pipefail
  export ROOT="${ROOT:-$HOME/embodied_internship/isaaclab-franka-ppo}"
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate franka232
  cd "$ROOT/external/IsaacLab"
  ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Reach-Franka-v0 --headless --num_envs 32 \
    --max_iterations 10 --seed 1000 --run_name i01_smoke \
    agent.save_interval=10 agent.logger=tensorboard \
    2>&1 | tee "$ROOT/evidence/i01/train.log"
  find "$PWD/logs" -type f -path '*i01_smoke*/model_*.pt' | sort -V
)
```

回放前核对目标 run 的时间和模型文件。新开终端按下方进入项目。回放示例默认取最近一个 i01_smoke 训练目录中的最后一个 checkpoint，先看打印出的路径。官方 play 持续运行时，观察模型成功加载并开始步进后可按 Ctrl+C 停止。回放通过不代表策略已经达到精度要求。

```bash
export ROOT="${ROOT:-$HOME/embodied_internship/isaaclab-franka-ppo}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate franka232
cd "$ROOT/external/IsaacLab"
(
  set -eo pipefail
  run_dir="$(find "$PWD/logs" -type d -name '*i01_smoke' | sort | tail -1)"
  test -n "$run_dir"
  checkpoint="$(find "$run_dir" -maxdepth 1 -name 'model_*.pt' | sort -V | tail -1)"
  test -f "$checkpoint"
  echo "$checkpoint" | tee "$ROOT/evidence/i01/checkpoint-path.txt"
  sha256sum "$checkpoint" > "$ROOT/evidence/i01/checkpoint.sha256"
  ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Reach-Franka-Play-v0 --headless --num_envs 1 \
    --checkpoint "$checkpoint" 2>&1 | tee "$ROOT/evidence/i01/play.log"
)
```

保存当前 run 的 env/agent 配置、吞吐、迭代耗时。后续实验预算用实测迭代时间估算，单独预留启动、评测和失败重跑时间。下次登录只需设置 ROOT、激活环境、切换目录。

## I02　先写一个能抓出错误的评测器

1. 在 configs 中保存独立的开发目标集和最终测试集。先手工选择一个可达目标、一个已知起点，做通单回合，再固定 30 组测试用例。每行记录 case_id、初始七关节位置与速度、目标位置与四元数、参考系。按任务可达范围和约定姿态生成，预先检查可达性，不因模型失败而删例。测试集在最终验收前冻结并保存哈希。
2. 读上游 reach_env_cfg.py、config/franka/joint_pos_env_cfg.py 和 config/franka/agents/rsl_rl_ppo_cfg.py，分别回答“观察量是什么、动作控制哪组关节、奖励追踪哪个刚体、每次更新收多少步”。在自己的项目写评测脚本，保留上游版本。
3. 评测时重置机器人，写入固定初态和目标，刷新模拟与策略观测，核对第一帧实际命令。用确定性 actor 推理，关掉非本轮设计的观测噪声。确保目标在 5 秒内恒定，回合超时晚于测量窗口。遇提前结束单独记录，防止把下一局自动重置后的帧接进来。
4. 以 panda_hand 原点作为首版末端。同一基坐标系内计算目标与实测末端的位置误差，单位米，展示为毫米。末端姿态另算角误差，以便解释 Reach 位姿任务中的取舍。读取运行时 control_dt；核心的位置到达判定建议为误差 ≤20 mm 且连续 10 个控制步，明确此为位置指标。
5. 记录首次完成连续 10 步的时间、末 1 秒平均误差、每步动作变化范数、七关节速度 RMS。失败场景进入总回合数，超时标记为空到达时间。比较到达时间时给出共同成功用例数，避免快但经常失败的模型被评成更优。
6. 每个 run 至少写 episodes.csv、逐步轨迹与 summary.json。最少轨迹字段为 run_id、case_id、step、sim_time、目标和实测位姿、关节状态、策略动作、执行动作、done 原因。表格每行是一个回合，可回溯到 checkpoint 哈希和 case_id。

**验收样例**　刚好连续 9 步在阈内应失败，第 10 步应通过；中间越界应重新计数；同一局在平移世界原点后基坐标误差相同；同一目标贯穿全窗。用手算和单测验证，再用同一模型同一用例复跑比较，记录可容许的数值误差。

## I03　做出可归因的 PPO 改进

1. 把公共配置、A 和 B 的差异配置分开。A 的动作变化率惩罚权重设为 0；B 初选固定 −0.001。两组均关闭 action_rate 和 joint_vel 的课程调度，固定相同的关节速度惩罚，例如 −0.0001。检查实际生效的 reward manager 权重，记录训练初、中、末三个采样点。
2. 在开发集先用一个种子测是否能学到目标，也测一轮需要多久。建议起点为 256 个并行环境、24 步 rollout、300 次迭代。每组每种子为 1,843,200 环境步。若两组都学不动，先在开发集重新定共同预算，保存预算变更原因，随后冻结设置并重跑正式两组。
3. 正式使用 1000、1001、1002 三个训练种子。两组按相同种子独立从头训练，使用相同网络、优化器、目标采样和预算，预先约定使用末次检查点。把完整解析配置和执行命令放在对应 run 目录。
4. 六个策略统一在冻结的 30 个用例上评测，即 180 个标称评测回合。每个种子给出 A、B 的到达率、误差与平滑度，以及 B−A 配对差值；再汇总三种子的范围或均值。30 个目标共享训练出来的模型，独立训练重复次数为 3。
5. 事先定义选择规则。在开发集约定可接受的到达率损失及希望降低的动作波动，再冻结候选。最终测试完整呈现，包括原版占优的指标。曲线至少画一个相同目标下两种策略的误差随时间变化、动作变化或关节速度。

**验收**　能够从原始逐步轨迹重新算出报告；能够解释收益伴随的代价；额外的学习率、权重调度或质量随机化要有独立实验编号。

## I04　把鲁棒性和护栏变成可执行测试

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
