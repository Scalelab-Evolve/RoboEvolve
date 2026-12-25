# RoboEvolve

[English](../README.md) · 简体中文 · [项目官网](https://scalelab-evolve.github.io/roboevolve.github.io/?lang=zh) · [任务演示](https://scalelab-evolve.github.io/roboevolve.github.io/?lang=zh#tasks) · [排行榜](https://scalelab-evolve.github.io/roboevolve.github.io/leaderboard.html?lang=zh) · [使用文档](https://scalelab-evolve.github.io/docs/zh/docs/roboevolve/) · [版本发布](https://github.com/Scalelab-Evolve/RoboEvolve/releases)

RoboEvolve 是用于采集专家示范和评测机器人策略的仿真平台。每个任务定义场景、语言指令和成功条件。使用相同的场景配置和种子时，可以使用 episode ID 复现采样得到的布局。

## 最新进展

**ALOHA 操作任务集**新增十项任务，每项都提供专家脚本，支持通过 [XPolicyLab 配置](../config/script/eval/roboevolve-v0.2.0.yml)评测策略。

| 任务类别 | 任务 | 默认物理求解器 |
| --- | --- | --- |
| [桌面操作](../task/tabletop) | 拨动开关、打开笔记本电脑、打开微波炉、将物品放入抽屉 | Newton MJWarp |
| [移动操作](../task/mobile) | 将两个瓶子投入垃圾桶、将披萨盘放入烤箱 | Newton MJWarp |
| [AutoBio](../task/autobio) | 拧松试管盖、在试管架之间转移试管 | MuJoCo AutoBio |
| [流体与布料](../task/tabletop) | 倒饮料、折叠衣物 | LambdaSim |

布料和流体任务需在仿真环境的 Python 3.12 下运行 `bash roboevolve/engine/physics/lambdasim/setup-lambdasim.sh`。脚本将 [LambdaSim](https://github.com/MooreThreads/MT-LambdaSim) 1.0.0 的 wheel 安装到项目缓存。NVIDIA GPU 需要支持 Vulkan 1.4。

超市、厨房和实验室的基准评测使用 [RoboRSIBench](https://github.com/Scalelab-Evolve/RoboRSIBench)。其[资产包](https://www.modelscope.cn/datasets/byml2024/RoboRSIBenchAssets)与 ALOHA 任务资产需分别准备。

## 运行专家采集

安装仿真环境、任务资产和求解器依赖后，在仓库根目录运行拨动开关的专家脚本。该示例无需启动策略服务。

```bash
bash script/launch/collect.sh --task tabletop.turn_switch
```

任务 ID 和默认参数见[采集配置](../config/script/collect/roboevolve-v0.2.0.yml)。使用文档介绍了并行采集、轨迹回放与策略评测。

## 许可

[Apache 2.0 许可证](../LICENSE) · [第三方声明](../NOTICE)。资产、求解器 SDK 和策略权重单独分发，适用各自的许可条款。
