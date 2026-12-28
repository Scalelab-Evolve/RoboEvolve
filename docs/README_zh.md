# RoboEvolve

<p align="center">
  <a href="images/teaser.jpg"><img src="images/teaser.jpg" width="100%" alt="RoboEvolve · ScaleLab × 摩尔线程 · 十项 ALOHA 双臂操作任务，涵盖刚体、关节物体、流体和柔性体"></a>
</p>

<p align="center">
  <a href="../README.md">English</a> · <strong>简体中文</strong>
  &nbsp;|&nbsp; <a href="https://scalelab-evolve.github.io/roboevolve.github.io/?lang=zh">项目主页</a>
  &nbsp;|&nbsp; <a href="https://scalelab-evolve.github.io/roboevolve.github.io/?lang=zh#tasks">任务演示</a>
  &nbsp;|&nbsp; <a href="https://scalelab-evolve.github.io/roboevolve.github.io/leaderboard.html?lang=zh">排行榜</a>
  &nbsp;|&nbsp; <a href="https://scalelab-evolve.github.io/docs/zh/docs/roboevolve/">使用文档</a>
  &nbsp;|&nbsp; <a href="https://scalelab-evolve.github.io/docs/zh/docs/roboevolve/install/">安装指南</a>
  &nbsp;|&nbsp; <a href="https://scalelab-evolve.github.io/docs/zh/docs/roborsibench/">RoboRSIBench</a>
</p>

## 🤝 项目共创 · [ScaleLab](https://github.com/Scalelab-Evolve) × [摩尔线程](https://www.mthreads.com/)

**RoboEvolve** 是 **ScaleLab** 与 **摩尔线程** 共同开发的模块化仿真平台，专为机器人学习设计。研究者可以在相同的场景、语言指令和成功判据下采集专家示范、评测机器人策略。

双方将摩尔线程的 [LambdaSim](https://github.com/MooreThreads/MT-LambdaSim) 集成到 RoboEvolve 中，模拟机器人折叠上衣时的布料形变和倾倒饮料时的液体流动。

## 📰 最新动态

- **2026-12-25** · **v0.2.0 预览版**新增 ALOHA 操作任务集。十项双臂任务涵盖桌面操作、移动操作、实验室自动化、液体倾倒和衣物折叠，每项都配有专家脚本。
- **2026-12-20** · **RoboRSIBench** 覆盖超市、厨房和实验室三个场景的 [30 项任务](https://scalelab-evolve.github.io/docs/zh/docs/roborsibench/tasks/)，评测机器人策略能否将练习中积累的经验用于盲考。[代码仓库](https://github.com/Scalelab-Evolve/RoboRSIBench)（需访问权限）

## ✨ 核心特性

- **采集与评测**　[专家采集](../config/script/collect/roboevolve-v0.2.0.yml)和[策略评测](../config/script/eval/roboevolve-v0.2.0/base.yml)共用一份任务清单。你可以通过 [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) 接入自己的策略。
- **场景复现**　在多个并行环境中随机采样物体和布局。使用相同的资产、场景配置、随机种子和回合编号，可以复现初始布局。
- **物理与渲染**　按任务选择[物理后端](../roboevolve/engine/physics)和[渲染器](../roboevolve/engine/renderer)。倒饮料和折叠上衣默认使用 [LambdaSim](https://github.com/MooreThreads/MT-LambdaSim)。

## 🙏 致谢

RoboEvolve 基于 [Isaac Lab](https://github.com/isaac-sim/IsaacLab)、[Newton](https://github.com/newton-physics/newton) 和 [LambdaSim](https://github.com/MooreThreads/MT-LambdaSim) 构建。感谢以下团队的支持。

- **[群核科技](https://www.manycoretech.com/)** 提供了任务场景中的桌子模型，其 SpatialVerse 研究团队开放了用于场景背景的 [InteriorGS](https://huggingface.co/datasets/spatialverse/InteriorGS) 3DGS 点云资产。
- **[AutoBio](https://github.com/autobio-bench/AutoBio)** 团队提供了实验室任务使用的 `meshplane` 流体求解器。

## ⚖️ 许可

RoboEvolve 采用 [Apache 2.0 许可证](../LICENSE)。第三方条款见 [NOTICE](../NOTICE)。资产、求解器 SDK 和策略权重适用各自的许可条款。
