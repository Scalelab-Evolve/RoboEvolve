# RoboEvolve

[简体中文](docs/README_zh.md)

RoboEvolve runs ten supermarket tasks with a dual-arm ALOHA robot. Each task defines a seeded scene, an instruction and a Check graph that scores progress from simulator observations.

## Installation

Use Linux with Python 3.12, pip, uv, Git LFS, an NVIDIA RTX GPU and the Isaac SDK. Clone the code and [ModelScope assets](https://www.modelscope.cn/datasets/byml2024/RoboRSIBenchAssets) into the same parent directory. Run the remaining steps from the RoboEvolve root. The reference setup uses Isaac Sim 6.1, [Isaac Lab 3.0.0](https://github.com/isaac-sim/IsaacLab/tree/657b75f2a676d8c86b6f5ebc34a4291ff11d2ad4), PyTorch 2.11.0+cu128 and Warp 1.17.0. Review the Isaac Sim terms before launching. For headless use, set `OMNI_KIT_ACCEPT_EULA=YES` after accepting the terms.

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

Create the asset link only once. OVRTX uses NVIDIA's Python index. Keep the renderer and the Pink planner in their separate environments to preserve the simulator’s USD bindings.

For multiple layouts on the referenced Isaac Lab revision, point `ISAACLAB_ROOT` to its source checkout and apply the [cloner patch](script/patches/isaaclab-explicit-worlds.patch) once. Skip this step if the cloner provides `SUPPORTS_EXPLICIT_WORLD_STRATEGY`.

```bash
git -C "$ISAACLAB_ROOT" apply "$PWD/script/patches/isaaclab-explicit-worlds.patch"
```

## Run a scene and inspect its score

The [A1 example](config/script/collect/supermarket_pink.yml) loads the scene and runs the checks for 30 steps without sending robot commands. The robot stays idle, so a failed task is expected. Use a fresh output directory. Simulation runs at 60 Hz and controls at 30 Hz. A single render engine reduces GPU memory usage.

```bash
out="$PWD/runs/example-a1-48"
bash script/launch/roboevolve-python.sh -m script.collect_data \
  --config config/script/collect/supermarket_pink.yml --headless \
  --task kitchen.A_get_drink --seed 48 --set render.engines=1 \
  --trajectory-dir "$out" --report "$out/report.json"
```

Inspect `session_completed` in `report.json` to verify execution. The `checks` section contains the task state, score and success flag. See `datasets/frames/data/episode0.hdf5` for the recording. To select a layout, pass `--set 'episode_ids=[42]'`. Configure camera resolution in [camera.yml](config/world/sensor/camera.yml).

To run your own controller, add `--program my_policy:control` to the command. Define `control(task, session)` in `my_policy.py` at the repository root. The collector invokes the function once per environment. Pass additional keyword arguments with `--session-options`.

## Tasks

The [supermarket tasks](task/supermarket) retain their `kitchen.` identifiers for compatibility. Scenes depend on the task and episode ID.

| Key | Task ID | Goal |
| --- | --- | --- |
| A1 | kitchen.A_get_drink | Pick a specified drink from the middle shelf. |
| A2 | kitchen.A_sort_drinks | Return a misplaced drink to its shelf. |
| A3 | kitchen.A_restock_shelf | Fill a gap in the front row of rice bags. |
| A4 | kitchen.A_transfer_crate | Move a crate between counters with both arms. |
| A5 | kitchen.A_scan_checkout | Scan and pack the requested item. |
| B1 | kitchen.B_get_drink | Find a drink across three freezer levels. |
| B2 | kitchen.B_rotate_shelf_stock | Move the earliest dated bags to the front. |
| B3 | kitchen.B_scan_inventory | Scan three products along an aisle. |
| C1 | kitchen.C_get_dated_product | Retrieve the requested product and date. |
| C2 | kitchen.C_open_freezer_get_drink | Open the freezer and retrieve a drink. |
