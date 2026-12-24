# RoboEvolve

English · [简体中文](docs/README_zh.md) · [Documentation](https://scalelab-evolve.github.io/docs/en/docs/roboevolve/)

Run a simulated robot in a supermarket, kitchen or laboratory. A seed selects the initial conditions. Each task's **Check** scores progress from simulator observations.

The first exercise loads a shelf, advances three steps with the robot idle and prints a score. It needs no policy or model account. To evaluate a policy, continue to [RoboRSIBench](https://github.com/Scalelab-Evolve/RoboRSIBench).

## 1. Prepare the simulator

Use Linux, an NVIDIA RTX GPU, Git LFS, `uv` and a Python 3.12 environment with **Isaac Sim and Isaac Lab already installed**. The reference setup uses Isaac Sim 6.1, Isaac Lab 3.0.0, PyTorch 2.11.0+cu128 and Warp 1.17.0. Activate that environment first. For headless use, set `OMNI_KIT_ACCEPT_EULA=YES` only after accepting the Isaac Sim terms.

Clone the benchmark at the revision selected by RoboEvolve. Run the rest of this guide from the RoboEvolve root. For an existing checkout, use `git submodule update --init -- plugin/RoboRSIBench` there.

```bash
git clone --recurse-submodules=plugin/RoboRSIBench https://github.com/Scalelab-Evolve/RoboEvolve.git
cd RoboEvolve
GIT_LFS_SKIP_SMUDGE=1 git clone https://www.modelscope.cn/datasets/byml2024/RoboRSIBenchAssets.git assets
(cd assets && git lfs install --local && git lfs pull && sha256sum --quiet -c SHA256SUMS)
```

Already have the dataset? Skip the asset clone and follow the [asset setup guide](https://www.modelscope.cn/datasets/byml2024/RoboRSIBenchAssets) to link it at `assets/`. A successful checksum check prints nothing.

Install the project and benchmark together. Keep the renderer and Pink planner separate from the simulator's Python packages.

```bash
python -m pip install -e '.[benchmark,datasets-hdf5]' -e ./plugin/RoboRSIBench
uv pip install --python "$(command -v python)" --target .cache/ovdeps --group ovrtx --only-binary :all:
python -m venv .cache/pink
.cache/pink/bin/python -m pip install -r plugin/tool/planner/pink_planner/requirements.txt
```

## 2. Run your first scene

The first launch can take several minutes while shaders compile. This command creates a fresh session directory with dataset recording disabled.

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

The reference run printed `True False [10.0]`. Read the values in order.

| Field | Meaning |
| --- | --- |
| `session_completed` | The simulator finished the session and produced a report. |
| `task_success` | The robot satisfied the task's completion criteria. An idle robot is expected to fail. |
| `checks[task].metadata.scores` | One progress score per environment. Partial credit is possible. |

Open `$out/report.json` for the current state and layout IDs. To reproduce a scene, keep the task ID, seed and asset revision fixed. Repeat the entire block for a fresh output directory.

## 3. Try another scene

Change `--task` in the example. Use the full ID with the simulator and the short key with the corresponding RoboRSIBench configuration.

| Scene | Simulator task ID | Benchmark selection |
| --- | --- | --- |
| Supermarket | `supermarket.A_get_drink` | `supermarket.yml` · `A1` |
| Kitchen | `kitchen.A_place_ingredient` | `kitchen.yml` · `A1` |
| Laboratory | `lab.A_pick_designated_tube` | `lab.yml` · `A1` |

**Laboratory setup.** Install the pinned physics packages in an isolated directory. Use the export below in a dedicated shell for direct laboratory runs. The benchmark launcher detects the default directory automatically.

```bash
python -m pip install --no-deps --require-hashes --target .cache/mujoco-autobio/packages \
  -r roboevolve/engine/physics/mujoco_autobio/dependencies/requirements.txt
export PYTHONPATH="$PWD/.cache/mujoco-autobio/packages${PYTHONPATH:+:$PYTHONPATH}"
```

RoboEvolve bundles the AutoBio liquid solver at `roboevolve/scene/actor/actors/fluid/meshplane.so` for Linux x86-64. Installation includes the extension. No separate download or path configuration is required. Use lab A3 (`lab.A_single_aspiration`) to check liquid simulation.

**Mixed layouts.** If Isaac Lab reports that explicit worlds are unavailable, check your source revision against the [cloner patch](script/patches/isaaclab-explicit-worlds.patch). For a compatible checkout lacking `SUPPORTS_EXPLICIT_WORLD_STRATEGY`, set `ISAACLAB_ROOT` to that checkout and apply the patch once.

```bash
git -C "$ISAACLAB_ROOT" apply --check "$PWD/script/patches/isaaclab-explicit-worlds.patch" &&
git -C "$ISAACLAB_ROOT" apply "$PWD/script/patches/isaaclab-explicit-worlds.patch"
```

## 4. Evaluate a policy

**All Codex calls must go through the evaluation host.** The benchmark cannot meter tokens for calls that bypass the host.

Preview a task and its prerequisites without starting the simulator or calling a model.

```bash
roborsibench plan --config plugin/RoboRSIBench/config/supermarket.yml --target C2 --include-task-graph
```

Follow the [evaluation tutorial](https://github.com/Scalelab-Evolve/RoboRSIBench#readme) to check scene loading, run a policy and interpret results.

To connect your own model, follow the [policy integration guide](https://github.com/Scalelab-Evolve/RoboRSIBench/blob/main/docs/policy.md) and test a single supermarket task.

[Apache 2.0 license](LICENSE) · [Asset credits and terms](https://www.modelscope.cn/datasets/byml2024/RoboRSIBenchAssets)

## Isaac Lab path lookup and OVRTX checks

Identify the Isaac Lab source checkout used by the runtime. The patches below cover USD lookup, camera row order, rigid-body and camera path resolution, and heterogeneous Newton shapes. Apply the camera row-order patch before camera resource paths. Check compatibility first. Skip each patch that is already applied or fails the check, then restart Kit after changes.

```bash
sdk="${ISAACLAB_ROOT:-$PWD/.cache/IsaacLab}"
for patch in isaaclab-direct-prim-lookup isaaclab-camera-row-order isaaclab-camera-resource-paths \
  isaaclab-physx-resource-paths isaaclab-newton-heterogeneous-shapes isaaclab-newton-frame-paths; do
  file="$PWD/script/patches/$patch.patch"
  git -C "$sdk" apply --check "$file" && git -C "$sdk" apply "$file"
done
```

Start with `config/world/render/ovrtx.yml`. After a reset, verify that each environment shows its own current labels and displays. Check rigid-body scale against object bounds to catch double scaling. The task package includes the laboratory control diagrams. Review GPU indices and the environment count per worker before using the multi-GPU example `ovrtx_256.yml`.
