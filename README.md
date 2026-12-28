# RoboEvolve

<p align="center">
  <a href="docs/images/teaser.jpg"><img src="docs/images/teaser.jpg" width="100%" alt="RoboEvolve · ScaleLab × Moore Threads · Ten ALOHA tasks spanning rigid and articulated objects, fluids and cloth"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="docs/README_zh.md">简体中文</a>
  &nbsp;|&nbsp; <a href="https://scalelab-evolve.github.io/roboevolve.github.io/?lang=en">Website</a>
  &nbsp;|&nbsp; <a href="https://scalelab-evolve.github.io/roboevolve.github.io/?lang=en#tasks">Demos</a>
  &nbsp;|&nbsp; <a href="https://scalelab-evolve.github.io/roboevolve.github.io/leaderboard.html?lang=en">Leaderboard</a>
  &nbsp;|&nbsp; <a href="https://scalelab-evolve.github.io/docs/en/docs/roboevolve/">Documentation</a>
  &nbsp;|&nbsp; <a href="https://scalelab-evolve.github.io/docs/en/docs/roboevolve/install/">Installation</a>
  &nbsp;|&nbsp; <a href="https://scalelab-evolve.github.io/docs/en/docs/roborsibench/">RoboRSIBench</a>
</p>

## 🤝 Joint Development · [ScaleLab](https://github.com/Scalelab-Evolve) × [Moore Threads](https://en.mthreads.com/)

**RoboEvolve** is a modular simulation platform for robot learning jointly developed by **ScaleLab** and **Moore Threads**. Researchers can collect expert demonstrations and evaluate policies on the same tasks using the same scenes, language instructions and success criteria.

The two teams integrated [LambdaSim](https://github.com/MooreThreads/MT-LambdaSim) from Moore Threads into RoboEvolve to simulate how fabric deforms as a robot folds a shirt and how liquid flows as it pours a drink.

## 📰 News

- **2026-12-25** · **v0.2.0 Preview** introduces the ALOHA Manipulation Suite. Its ten bimanual tasks span tabletop and mobile manipulation, lab automation, pouring and cloth folding. Each task includes a scripted expert.
- **2026-12-20** · **RoboRSIBench** evaluates how policies apply experience from practice to held-out trials across [30 tasks](https://scalelab-evolve.github.io/docs/en/docs/roborsibench/tasks/) in a supermarket, a kitchen and a laboratory. [Code repository](https://github.com/Scalelab-Evolve/RoboRSIBench) (access required)

## ✨ Highlights

- **From demonstrations to evaluation.** [Expert collection](config/script/collect/roboevolve-v0.2.0.yml) and [policy evaluation](config/script/eval/roboevolve-v0.2.0/base.yml) share one task list. Connect your own policy through [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab).
- **Reproducible scenes.** Vary objects and layouts across parallel environments. Recreate a starting layout with the same assets, scene settings, seed and episode ID.
- **Physics and rendering.** Choose a [physics backend](roboevolve/engine/physics) and a [renderer](roboevolve/engine/renderer) for each task. Pouring and folding use [LambdaSim](https://github.com/MooreThreads/MT-LambdaSim) by default.

## 🙏 Acknowledgments

RoboEvolve builds on [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [Newton](https://github.com/newton-physics/newton), and [LambdaSim](https://github.com/MooreThreads/MT-LambdaSim). We thank the following teams for their contributions.

- **[Manycore Tech Inc.](https://www.manycoretech.com/)** provided the table models used in our tasks. Its SpatialVerse Research Team released the [InteriorGS](https://huggingface.co/datasets/spatialverse/InteriorGS) 3D Gaussian Splatting (3DGS) point clouds used for scene backgrounds.
- **[AutoBio](https://github.com/autobio-bench/AutoBio)** provided the `meshplane` liquid solver used in laboratory tasks.

## ⚖️ License

RoboEvolve is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for third-party terms. Assets, solver SDKs and policy weights have their own licenses.
