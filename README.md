# RoboEvolve

English · [简体中文](docs/README_zh.md) · [Website](https://scalelab-evolve.github.io/roboevolve.github.io/?lang=en) · [Demos](https://scalelab-evolve.github.io/roboevolve.github.io/?lang=en#tasks) · [Leaderboard](https://scalelab-evolve.github.io/roboevolve.github.io/leaderboard.html?lang=en) · [Documentation](https://scalelab-evolve.github.io/docs/en/docs/roboevolve/) · [Releases](https://github.com/Scalelab-Evolve/RoboEvolve/releases)

RoboEvolve is a robot simulation platform for collecting expert demonstrations and evaluating policies. Each task defines its scene, language instruction and success criteria. Episode IDs let you replay a sampled layout with the same scene settings and seed.

## What's new

The **ALOHA Manipulation Suite** adds ten tasks with scripted experts and an [XPolicyLab evaluation profile](config/script/eval/roboevolve-v0.2.0.yml).

| Task family | Tasks | Default physics |
| --- | --- | --- |
| [Tabletop](task/tabletop) | Flip a switch, open a laptop or microwave, put objects in a drawer | Newton MJWarp |
| [Mobile](task/mobile) | Drop two bottles into a bin, place a pizza pan in an oven | Newton MJWarp |
| [AutoBio](task/autobio) | Loosen a tube cap, transfer a tube between racks | MuJoCo AutoBio |
| [Liquids and cloth](task/tabletop) | Pour a drink, fold a garment | LambdaSim |

For cloth and liquid tasks, run `bash roboevolve/engine/physics/lambdasim/setup-lambdasim.sh` in the simulator’s Python 3.12 environment. It installs the [LambdaSim](https://github.com/MooreThreads/MT-LambdaSim) 1.0.0 wheels in a project-local cache. NVIDIA GPUs require Vulkan 1.4.

The supermarket, kitchen and laboratory benchmarks use [RoboRSIBench](https://github.com/Scalelab-Evolve/RoboRSIBench). Its [asset pack](https://www.modelscope.cn/datasets/byml2024/RoboRSIBenchAssets) is separate from the ALOHA assets.

## Run an expert

Install the simulator, task assets and solver dependencies. From the repository root, run the switch expert without a policy server.

```bash
bash script/launch/collect.sh --task tabletop.turn_switch
```

See the [collection profile](config/script/collect/roboevolve-v0.2.0.yml) for task IDs and defaults. The documentation covers parallel collection, trajectory replay and policy evaluation.

## License

[Apache 2.0](LICENSE) · [Third-party notices](NOTICE). Assets, solver SDKs and policy weights are distributed separately under their own terms.
