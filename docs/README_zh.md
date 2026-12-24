# RoboEvolve

[English](../README.md) · 简体中文 · [使用文档](https://scalelab-evolve.github.io/docs/zh/docs/roboevolve/)

在超市、厨房和实验室中运行机器人仿真。随机种子决定场景的初始条件，各任务的 **Check** 根据仿真观测为完成进度打分。

第一次运行会加载超市货架，让机器人保持静止、仿真推进三步，然后打印评分。这个练习无需策略或模型账号。要评测自己的策略，请继续阅读 [RoboRSIBench 评测教程](https://github.com/Scalelab-Evolve/RoboRSIBench/blob/main/docs/README_zh.md)。

## 1. 准备仿真环境

请使用 Linux、NVIDIA RTX GPU、Git LFS 和 `uv`，并先激活**已安装 Isaac Sim 和 Isaac Lab 的 Python 3.12 环境**。参考环境使用 Isaac Sim 6.1、Isaac Lab 3.0.0、PyTorch 2.11.0+cu128 和 Warp 1.17.0。无界面运行时，请在阅读并接受 Isaac Sim 使用条款后再设置 `OMNI_KIT_ACCEPT_EULA=YES`。

递归克隆会取回主仓指定版本的评测插件。后续命令都在 RoboEvolve 根目录执行。若已克隆主仓，进入该目录运行 `git submodule update --init -- plugin/RoboRSIBench` 即可补齐插件。

```bash
git clone --recurse-submodules=plugin/RoboRSIBench https://github.com/Scalelab-Evolve/RoboEvolve.git
cd RoboEvolve
GIT_LFS_SKIP_SMUDGE=1 git clone https://www.modelscope.cn/datasets/byml2024/RoboRSIBenchAssets.git assets
(cd assets && git lfs install --local && git lfs pull && sha256sum --quiet -c SHA256SUMS)
```

如果已有资产副本，可以跳过资产克隆，参照[资产使用指南](https://www.modelscope.cn/datasets/byml2024/RoboRSIBenchAssets)将它链接到 `assets/`。校验命令成功时没有输出。

一起安装主仓和评测插件。渲染器和 Pink 规划器使用独立目录，避免覆盖仿真环境的依赖。

```bash
python -m pip install -e '.[benchmark,datasets-hdf5]' -e ./plugin/RoboRSIBench
uv pip install --python "$(command -v python)" --target .cache/ovdeps --group ovrtx --only-binary :all:
python -m venv .cache/pink
.cache/pink/bin/python -m pip install -r plugin/tool/planner/pink_planner/requirements.txt
```

## 2. 运行第一个场景

首次启动需要编译着色器，可能要等几分钟。下面的命令会新建会话目录并关闭数据集录制。

```bash
mkdir -p runs
out=$(mktemp -d "$PWD/runs/scene.XXXXXX")
bash script/launch/roboevolve-python.sh -m script.collect_data \
  --task supermarket.A_get_drink --seed 2234 --num-envs 1 --headless \
  --dataset hdf5 --set data.enabled=false --set render.engines=1 \
  --session-options '{"steps":3}' --trajectory-dir "$out" --report "$out/report.json"
python - "$out/report.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    r = json.load(f)
print(r["session_completed"], r["task_success"], r["checks"][r["task"]]["metadata"]["scores"])
PY
```

参考环境的输出是 `True False [10.0]`，三个值按以下顺序排列。

| 字段 | 如何理解 |
| --- | --- |
| `session_completed` | 仿真会话是否正常结束并生成报告。 |
| `task_success` | 机器人是否满足完成条件。这里机器人保持静止，未完成任务符合预期。 |
| `checks[task].metadata.scores` | 每个并行环境的进度得分。即使任务未完成，也可能得到部分分数。 |

打开 `$out/report.json` 可以查看当前任务状态和布局编号。复现场景时，保持任务 ID、种子和资产版本一致。重复实验请重新执行整个命令块，为新会话创建独立目录。

## 3. 换一个场景

修改示例中的 `--task` 即可切换任务。仿真命令使用完整任务 ID，评测命令在对应场景配置中使用简短代号。

| 场景 | 仿真任务 ID | 评测配置和代号 |
| --- | --- | --- |
| 超市 | `supermarket.A_get_drink` | `supermarket.yml` · `A1` |
| 厨房 | `kitchen.A_place_ingredient` | `kitchen.yml` · `A1` |
| 实验室 | `lab.A_pick_designated_tube` | `lab.yml` · `A1` |

**实验室环境。** 将指定版本的物理引擎依赖装到独立目录。直接运行实验室仿真时，在专用终端执行下面的 `export`。评测启动器会自动识别默认目录。

```bash
python -m pip install --no-deps --require-hashes --target .cache/mujoco-autobio/packages \
  -r roboevolve/engine/physics/mujoco_autobio/dependencies/requirements.txt
export PYTHONPATH="$PWD/.cache/mujoco-autobio/packages${PYTHONPATH:+:$PYTHONPATH}"
```

实验室液体任务使用 RoboEvolve 随包提供的 AutoBio 液面求解器 `roboevolve/scene/actor/actors/fluid/meshplane.so`（Linux x86-64）。安装主仓后即可加载，无需单独下载或设置路径。使用实验室 A3（`lab.A_single_aspiration`）检查液体仿真。

**混合布局。** 如果 Isaac Lab 提示缺少显式世界支持，先检查源码版本是否与[克隆器补丁](../script/patches/isaaclab-explicit-worlds.patch)兼容。仅当版本匹配且缺少 `SUPPORTS_EXPLICIT_WORLD_STRATEGY` 时，将 `ISAACLAB_ROOT` 设为 Isaac Lab 源码目录并应用一次补丁。

```bash
git -C "$ISAACLAB_ROOT" apply --check "$PWD/script/patches/isaaclab-explicit-worlds.patch" &&
git -C "$ISAACLAB_ROOT" apply "$PWD/script/patches/isaaclab-explicit-worlds.patch"
```

## 4. 评测策略

**使用 Codex 时必须通过评测宿主发起请求。** 绕过宿主的调用无法计入 Codex token 消耗。

下面的命令会预览目标任务及其前置任务，无需启动仿真或调用模型。

```bash
roborsibench plan --config plugin/RoboRSIBench/config/supermarket.yml --target C2 --include-task-graph
```

接下来可按[评测教程](https://github.com/Scalelab-Evolve/RoboRSIBench/blob/main/docs/README_zh.md)预检场景、运行策略并解读结果。

要接入自己的模型，请从 [Policy 接入与提交指南](https://github.com/Scalelab-Evolve/RoboRSIBench/blob/main/docs/policy_zh.md) 开始，用超市 A1 测试单个任务。

[Apache 2.0 许可](../LICENSE) · [资产署名和使用条款](https://www.modelscope.cn/datasets/byml2024/RoboRSIBenchAssets)

## Isaac Lab 路径与 OVRTX 画面核验

先确认运行时使用的 Isaac Lab 源目录。下列补丁涵盖 USD 直接查找、相机行序、刚体与相机路径解析以及 Newton 异构形状。相机资源路径补丁依赖相机行序补丁。先检查版本是否兼容，已应用或检查失败时请跳过相应补丁。应用后重启 Kit。

```bash
sdk="${ISAACLAB_ROOT:-$PWD/.cache/IsaacLab}"
for patch in isaaclab-direct-prim-lookup isaaclab-camera-row-order isaaclab-camera-resource-paths \
  isaaclab-physx-resource-paths isaaclab-newton-heterogeneous-shapes isaaclab-newton-frame-paths; do
  file="$PWD/script/patches/$patch.patch"
  git -C "$sdk" apply --check "$file" && git -C "$sdk" apply "$file"
done
```

默认渲染配置位于 `config/world/render/ovrtx.yml`。验证 OVRTX 时，检查场景重置后标签与仪表贴图是否随当前环境刷新，并对照物体边界确认刚体缩放仅应用一次。实验室的设备说明图由任务包随附。`ovrtx_256.yml` 为多卡示例，使用前须检查 GPU 编号及每个进程的环境数量。
