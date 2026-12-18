# RoboEvolve

[English](../README.md)

RoboEvolve 提供十个基于 ALOHA 双臂机器人的超市任务。每个任务包含可通过种子复现的场景、任务指令和基于仿真观测的 Check 评分逻辑。

## 安装

使用 Linux、Python 3.12、pip、uv、Git LFS、NVIDIA RTX 显卡及已配置的 Isaac SDK。将代码和 [ModelScope 资产](https://www.modelscope.cn/datasets/byml2024/RoboRSIBenchAssets) 克隆到同一父目录，随后在 RoboEvolve 根目录完成安装。参考环境为 Isaac Sim 6.1、[Isaac Lab 3.0.0](https://github.com/isaac-sim/IsaacLab/tree/657b75f2a676d8c86b6f5ebc34a4291ff11d2ad4)、PyTorch 2.11.0+cu128 和 Warp 1.17.0。启动前请阅读 Isaac Sim 使用条款。接受条款后，无界面运行可设置 `OMNI_KIT_ACCEPT_EULA=YES`。

```bash
git lfs install
git clone https://github.com/Scalelab-Evolve/RoboEvolve.git
git clone https://www.modelscope.cn/datasets/byml2024/RoboRSIBenchAssets.git
cd RoboEvolve
(cd ../RoboRSIBenchAssets && git lfs pull && sha256sum --check --quiet SHA256SUMS)
ln -sT ../RoboRSIBenchAssets assets
python -m pip install -e '.[supermarket,datasets-hdf5]'
uv pip install --python "$(command -v python)" --target .cache/ovdeps --group ovrtx --only-binary :all:
python -m venv .cache/pink
.cache/pink/bin/python -m pip install -r plugin/tool/planner/pink_planner/requirements.txt
```

资产链接只需创建一次。OVRTX 通过 NVIDIA 的 Python 软件源安装。渲染器和 Pink 规划器分别安装，避免覆盖仿真器的 USD 依赖。

使用上述 Isaac Lab 版本同时加载多种布局时，将 `ISAACLAB_ROOT` 指向 Isaac Lab 源码目录，然后应用一次[克隆器补丁](../script/patches/isaaclab-explicit-worlds.patch)。克隆器已提供 `SUPPORTS_EXPLICIT_WORLD_STRATEGY` 时可跳过。

```bash
git -C "$ISAACLAB_ROOT" apply "$PWD/script/patches/isaaclab-explicit-worlds.patch"
```

## 运行场景并查看评分

[A1 示例](../config/script/collect/supermarket_pink.yml)加载场景并运行 30 步评分检查。默认不发送机器人动作，因此任务未完成是预期结果。每次运行使用新的输出目录。物理仿真频率为 60 Hz，控制频率为 30 Hz。单渲染引擎可降低显存占用。

```bash
out="$PWD/runs/example-a1-48"
bash script/launch/roboevolve-python.sh -m script.collect_data \
  --config config/script/collect/supermarket_pink.yml --headless \
  --task kitchen.A_get_drink --seed 48 --set render.engines=1 \
  --trajectory-dir "$out" --report "$out/report.json"
```

查看输出目录中 `report.json` 的 `session_completed` 字段，确认仿真会话正常结束。`checks` 包含任务状态、得分和成功标志。在 `datasets/frames/data/episode0.hdf5` 中读取轨迹。可传入 `--set 'episode_ids=[42]'` 选择布局，在 [camera.yml](../config/world/sensor/camera.yml) 中调整相机分辨率。

接入自己的控制器时，在仓库根目录的 `my_policy.py` 中定义 `control(task, session)`，并在上述命令中加入 `--program my_policy:control`。采集器为每个环境调用一次该函数，额外关键字参数可由 `--session-options` 传入。

## 任务

[超市任务](../task/supermarket) 沿用 `kitchen.` 前缀以兼容既有任务 ID。任务和回合编号共同决定场景。完整指令见[中文任务说明](../task/supermarket/PROMPTS_ZH.md)。

| 编号 | 任务 ID | 目标 |
| --- | --- | --- |
| A1 | kitchen.A_get_drink | 从冷柜中层取指定饮料。 |
| A2 | kitchen.A_sort_drinks | 将放错位置的饮料归位。 |
| A3 | kitchen.A_restock_shelf | 补齐货架前排的米袋。 |
| A4 | kitchen.A_transfer_crate | 双臂配合，在柜台间搬运周转箱。 |
| A5 | kitchen.A_scan_checkout | 扫码并装袋指定商品。 |
| B1 | kitchen.B_get_drink | 在冷柜三层中找到并取出指定饮料。 |
| B2 | kitchen.B_rotate_shelf_stock | 将日期最早的米袋移到前排。 |
| B3 | kitchen.B_scan_inventory | 沿通道扫描三件商品。 |
| C1 | kitchen.C_get_dated_product | 取出指定品类和日期的商品。 |
| C2 | kitchen.C_open_freezer_get_drink | 打开冷柜门并取出指定饮料。 |
