# isaaclab-franka-ppo
基于 Isaac Lab 的 Franka 机械臂策略训练、鲁棒性评测与部署验证

在 Isaac Lab 的 Franka Reach 任务上研究动作变化率惩罚对末端到达率、到达时间和关节速度的影响。用相同初始关节姿态和目标位姿比较策略，随后评测控制延迟并验证独立 ONNX 推理。

## 从新服务器开始

在新服务器仓库根目录执行。已有对应环境的服务器可以跳过安装步骤。

```bash
bash scripts/check_server.sh &&
bash scripts/setup_i01.sh &&
bash scripts/run_i01.sh
```

安装阶段复用名为 `franka232` 的 Conda 环境，使用 Isaac Lab v2.3.2、Isaac Sim 5.1.0 和 Python 3.11。首次运行如出现 NVIDIA 许可提示，请在终端阅读并选择。每次训练在独立目录完成 10 次迭代，用本轮末次 checkpoint 在一个环境回放 60 个控制步。成功时打印 `I01 smoke completed` 和视频路径。配置、哈希和日志保存在 `evidence/i01/`，权重保存在 `outputs/`。详见[实施手册](docs/implementation-plan.md)。

## 阶段与验收

| 阶段 | 验收证据 | 当前进度 |
|---|---|---|
| I01 环境与基线 | 新机体检、训练日志、checkpoint 哈希与重载记录 | RTX 4090 完成 10 次迭代（7,680 环境步），检查点校验及 60 步轨迹回放通过 |
| I02 固定目标评测 | 固定用例、逐步轨迹、位置到达判定测试 | [首个开发用例已实测 150 步](evidence/i02/dev-001-i01-smoke.json)，重复实测指标一致，[三目标批量实测完成](evidence/i02/holdout-v1-pilot.json) |
| I03 PPO 奖励消融 | 三个训练种子的配对差值及实际训练配置 | [动作变化率正式评测](evidence/i03/formal-v1/aggregate.json)中，A 到达 12/90，C 到达 2/90。[姿态权重开发对照](evidence/i03/orientation-weight-minus-0.06-development.json)中，A、E 均到达 2/15，成功用例各异 |
| I03 并行采样 | 固定目标、三训练种子的标称对照 | [256 与 2048 环境对照](evidence/i03/parallel-2048-benchmark.json)中，到达数由 12/90 增至 51/90，末段保持由 6/90 增至 44/90 |
| I03 准确率优化 | 同种子、同训练预算的精度奖励对照 | [30 目标回归](evidence/i03/parallel-precision-benchmark.json)的末段保持为 44/90→45/90，[24 目标复测](evidence/i03/parallel-precision-independent-benchmark.json)为 32/72→35/72。两个目标集都观察到种子 1002 的退化 |
| I03 执行动作平滑 | 固定权重，比较直接执行与低通滤波 | [30 目标](evidence/i03/action-smoothing-seed1001-benchmark.json)的末段保持由 12/30 增至 15/30。[24 个新目标](evidence/i03/action-smoothing-seed1001-independent.json)的末段保持两组均为 8/24，关节速度 RMS 由 1.285 降至 0.638 rad/s |
| I04 鲁棒性 | 延迟、编码器噪声、质量扰动和仿真护栏记录 | [三种子延迟基线](evidence/i04/delay-three-seed-benchmark.json)在 0、1、2 步下末段保持为 32/72、0/72、0/72。[从头混合训练](evidence/i04/delay-training-seed1002-benchmark.json)在 1 步下恢复 2/24，0 步下降到 2/24。[300 轮热启动](evidence/i04/delay-warm-start-seed1002-benchmark.json)在 1 步下保持 18/24，同预算无延迟续训为 0/24。两组在 0 步均为 18/24。[第 201 轮复评](evidence/i04/delay-warm-start-seed1002-model-200-benchmark.json)在 0、1 步下分别保持 23/24、20/24，[独立目标复测](evidence/i04/delay-confirmation-v1-benchmark.json)为 17/24、20/24，0 步低于门槛。[EMA 开发对照](evidence/i04/delay-confirmation-v1-smoothing-probe.json)在 0、1 步均保持 24/24，[新目标复测](evidence/i04/ema-confirmation-v1-benchmark.json)在 0、1 步均为 24/24，2 步压力档为 0/24。[编码器噪声](evidence/i04/encoder-noise-v1-benchmark.json)两档均保持 24/24，[手部质量扰动](evidence/i04/mass-sensitivity-v1-benchmark.json)两档均保持 24/24，[仿真护栏](evidence/i04/sim-guard-v1-benchmark.json)已拦截故意越界请求，0、1 步正式评测共保持 48/48，14,400 个物理步未观测到越界 |
| I05 部署验证 | ONNX 数值一致性、P99、MuJoCo 闭环对照 | [独立 CPU 实测](evidence/i05/onnx-v1-benchmark.json)1,200 条动作对齐全通过，模型和关节目标路径 P99 为 18.40、28.99 µs，[MuJoCo 正运动学](evidence/i05/mujoco-fk-v1-benchmark.json)1,192 组全部通过，[原生阶跃对照](evidence/i05/joint-step-v1-benchmark.json)实测完成，[驱动对齐](evidence/i05/joint-step-matched-pd-v1-benchmark.json)使关节 1 与其余关节 RMSE 分别下降 55.7% 和 88.0%，[闭环对照](evidence/i05/mujoco-closed-loop-v1-benchmark.json)中对齐驱动到达 3/4、保持 2/4，MuJoCo 末秒平均误差由 87.55 降至 21.52 mm，[开环诊断](evidence/i05/mujoco-open-loop-v1-benchmark.json)在同指令下测得 17.06–38.33 mm 末端轨迹 RMSE |
| I06 交接 | 独立复跑记录、版本和失败复盘 | [正式验收](evidence/i06/acceptance-v1-benchmark.json)通过。独立 CPU 校验 1,200 条观测，PhysX 复跑 ema-024 到达并保持，轨迹 SHA256 与归档一致。交付包和校验文件路径见报告 |

已生成的交付 ZIP 包含 ONNX 模型、观测与动作契约、验证样本、依赖版本和验收报告。从报告中取得服务器上的 ZIP 和 `.zip.sha256` 文件后，在下载目录运行 `sha256sum -c franka-reach-onnx.zip.sha256`。解包后按 `GETTING-STARTED.md` 复跑。 [I06 交付说明](docs/implementation-plan.md#独立复跑与交付包)

### 发布完整项目归档

在保留 I01–I06 实验产物的服务器仓库根目录运行。使用已登录的 GitHub CLI，将源码和 `evidence/`、`outputs/`、`logs/` 中的产物归档到 GitHub Release。验收通过的 ONNX ZIP 同时作为独立附件提供。 [GitHub Releases](https://github.com/Y20040202/isaaclab-franka-ppo/releases)

```bash
bash scripts/publish_i06_release.sh
```

下载全部附件到同一个目录后，先校验哈希，再解包项目归档。

```bash
sha256sum -c SHA256SUMS &&
cat franka-project.tar.gz.part-* | tar -xzf -
```

## 提交实验结果

每次运行在对应的 `evidence/i01/` 至 `evidence/i06/` 下使用独立运行目录，保存实际命令、有效配置、精简日志、指标与模型哈希。更新上表时附上对应记录的相对链接。大型权重可作为 Release 附件，结果目录保留下载位置和校验值。

体检脚本结束时会打印本次记录路径。完成 I01 后，在仓库根目录检查本阶段的文件，再提交到当前分支：

```bash
git status --short -- evidence/i01 README.md
git add -- evidence/i01 README.md
git diff --cached --stat
git commit -m "Record I01 server checks and Franka baseline evidence"
git push -u origin HEAD
```
