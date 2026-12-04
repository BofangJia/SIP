<div align="center">

# Aligning Imagination to Action: Self-Imagination Post-Training for World Action Models

Bofang Jia<sup>1†</sup>, Xinyang Song<sup>1</sup>, Runxu He<sup>1</sup>, Wei Xiao<sup>2</sup>, Fengyin Ke<sup>1</sup>,
Haichao Liu<sup>1</sup>, Qi Zhang<sup>1</sup>, Bairan Zhang<sup>1</sup>, Zhenyu Wu<sup>3</sup>, Peizhi Tang<sup>1</sup>,
Minghui Lin<sup>4</sup>, Shizhe Zhang<sup>1</sup>, Jingsong Liang<sup>1</sup>, Jingbo Gao<sup>1</sup>, Yuquan Xue<sup>1</sup>,
Yudong Lin<sup>1</sup>, Wanhua Li<sup>1</sup>, Ziwei Wang<sup>1✉</sup>

<sup>1</sup>Nanyang Technological University, <sup>2</sup>Fudan University,
<sup>3</sup>Beijing University of Posts and Telecommunications, <sup>4</sup>National University of Singapore

<sup>†</sup>Project Lead, <sup>✉</sup>Corresponding Author

Official implementation of **[Aligning Imagination to Action: Self-Imagination Post-Training for World Action Models](https://arxiv.org/abs/2612.06153)**.

[![arXiv](https://img.shields.io/badge/arXiv-2612.06153-b31b1b)](https://arxiv.org/abs/2612.06153)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b)](https://arxiv.org/pdf/2612.06153)
[![HF Paper](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Paper-ffcc4d)](https://huggingface.co/papers/2612.06153)
[![Project Page](https://img.shields.io/badge/Project-Page-2f6feb)](https://bofangjia.github.io/SIP/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

</div>

## News

- **[2026-12-04]** Our [paper is now available on arXiv](https://arxiv.org/abs/2612.06153).
- **[2026-12-04]** Corrected LIBERO-Plus evaluation defaults: every model now uses the paper's
  220/280/300/520 control-step budgets. `--plus-budget extended` selects 400/400/400/700.
- **[2026-12-03]** 🚀 **Code and project page released.** SIP post-training of seven World Action Models on LIBERO,
  LIBERO-Plus and RoboTwin 2.0, with the fixed evaluation sets and paired comparisons.

## Overview

We introduce **Self-Imagination Post-Training (SIP)**, a post-training method that **aligns the imagination of a World
Action Model (WAM) to action** by supervising its world model with the futures it imagined in successful rollouts.

Each round has three steps: (1) **closed-loop rollouts**, in which the world model imagines a future, the frozen action
expert decodes an action chunk from it and each rollout receives one binary success label, (2) **success-conditioned
supervision**, which keeps the futures imagined in the successful rollouts as training targets, and (3)
**self-imagination flow matching**, which fits the world model to these targets with its native flow-matching objective
while the action expert stays frozen. SIP improves all seven base WAMs on LIBERO and RoboTwin 2.0, generalizes
zero-shot to unseen LIBERO-Plus perturbations, and raises the real-robot success rate of Long-WAM from **63.75% to
85.00%** in the standard setting.

This codebase includes:

- **[SIP post-training](docs/running.md)** of seven released WAMs: rollout collection on GPUs, packing of the
  successful rollouts, training of the world model's adapters and resumable rounds.
- **Benchmark protocols** for [LIBERO and LIBERO-Plus](docs/libero.md) (FastWAM-IDM, EasyWAM, GlanceWAM) and
  [RoboTwin 2.0](docs/robotwin.md) (FlowWAM, OpenWAM, Long-WAM, InternW0), with fixed evaluation sets and paired
  comparisons.

<p align="center">
  <a href="https://bofangjia.github.io/SIP/"><img src="website/static/images/teaser.png" alt="SIP aligns the imagination of a World Action Model to action." width="80%"></a>
</p>

## Installation

Requirements: Linux with conda and NVIDIA GPUs. Every command runs on 4 GPUs, and the paper used 4 RTX PRO 6000.

```bash
git clone https://github.com/BofangJia/SIP.git && cd SIP
cp setup/env.example.sh env.sh
```

`env.sh` holds the locations of one machine: SIP's data root, the base models' release checkouts and weights, LIBERO,
LIBERO-Plus, RoboTwin 2.0, the environments and the GPUs. `source env.sh` before every command. The benchmark guides
create the environments, install the simulators and download the base models.

## Get started

### SIP post-training

| Benchmark | What is included | Guide |
|---|---|---|
| LIBERO and LIBERO-Plus | Environment and simulators, FastWAM-IDM, EasyWAM and GlanceWAM, SIP rounds, evaluation on LIBERO and zero-shot on LIBERO-Plus | [LIBERO guide](docs/libero.md) |
| RoboTwin 2.0 | RoboTwin environment, FlowWAM, OpenWAM, Long-WAM and InternW0, SIP rounds, evaluation on 50 tasks, clean and randomized | [RoboTwin 2.0 guide](docs/robotwin.md) |

### Runs and code

All LIBERO-Plus results in the paper use 220/280/300/520 policy control steps for Spatial/Object/Goal/Long,
respectively. This is the default for FastWAM-IDM, EasyWAM and GlanceWAM. The optional `--plus-budget extended`
setting uses 400/400/400/700. Both exclude the 30 initial no-op steps; report the selected budgets and use matching
budgets for Base/SIP comparisons. See the [evaluation protocol and commands](docs/libero.md#4-evaluate-a-checkpoint).

| Topic | What is included | Guide |
|---|---|---|
| Running SIP | Commands, flags, rounds, the data directory, resuming and reports | [Running guide](docs/running.md) |
| Method and code map | The steps of a round, the hyperparameters and where each part of the paper is in the code | [Code map](docs/method.md) |

## Base models

SIP post-trains released models and reads them only: each runs from its release code, checked out at the listed commit
under `$SIP_BASELINE_CODE`, with its released weights under `$SIP_BASELINE_WEIGHTS`.

| `--model` | Benchmark | Release code | Weights |
|---|---|---|---|
| `fastwam` | LIBERO | `FastWAM`: [yuantianyuan01/FastWAM](https://github.com/yuantianyuan01/FastWAM) at 7faa711 | `yuanty/fastwam` under `$DIFFSYNTH_MODEL_BASE_PATH/fastwam_release` |
| `easywam` | LIBERO | `EasyWAM`: [OpenMOSS/EasyWAM](https://github.com/OpenMOSS/EasyWAM) at a778b6f | `EasyWAM-MoT-IDM-Wan22/` (the release's LIBERO MoT-IDM checkpoint) |
| `glance` | LIBERO | `GlanceWAM`: [linhanwang/GlanceWAM](https://github.com/linhanwang/GlanceWAM) at 6a51bdc | `GlanceWAM/checkpoints/glancewam_libero/`, `SkyReels-V2-DF-1.3B-540P-Diffusers/` |
| `flowwam` | RoboTwin 2.0 | `FlowWAM`: [YixiangChen515/FlowWAM](https://github.com/YixiangChen515/FlowWAM) at 68abaa2 | `FlowWAM/` (`YixiangChen/FlowWAM`) |
| `openwam` | RoboTwin 2.0 | `OpenWAM`: [OpenWAM-Official/OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) at a00c4ba | `OpenWAM-robotwin_dual_system_idm/` (`OpenWAM/robotwin_dual_system_idm`) |
| `longwam` | RoboTwin 2.0 | `LongLive`: [NVlabs/LongLive](https://github.com/NVlabs/LongLive) at 2aa857f | `Long-WAM-RoboTwin2.0-IDM/` (`Efficient-Large-Model/Long-WAM-RoboTwin2.0-IDM`) |
| `internw0` | RoboTwin 2.0 | `InternW0`: [InternRobotics/InternW0](https://github.com/InternRobotics/InternW0) at eceefc3 | `InternW0-RoboTwin-clean/` (the release's clean-data RoboTwin checkpoint), `dinov3-vitb16-pretrain-lvd1689m/` |

## Links

| Resource | Link |
|---|---|
| Paper | [arXiv](https://arxiv.org/abs/2612.06153) · [PDF](https://arxiv.org/pdf/2612.06153) · [Hugging Face paper page](https://huggingface.co/papers/2612.06153) |
| Project page | [bofangjia.github.io/SIP](https://bofangjia.github.io/SIP/) |

## Documentation

- [LIBERO and LIBERO-Plus: installation, training and evaluation](docs/libero.md)
- [RoboTwin 2.0: installation, training and evaluation](docs/robotwin.md)
- [Running SIP: commands, flags and the data directory](docs/running.md)
- [Method and code map](docs/method.md)

## Citation

If you use SIP in your research, please cite our [paper](https://arxiv.org/abs/2612.06153):

```bibtex
@article{jia2026sip,
  title  = {Aligning Imagination to Action: Self-Imagination Post-Training
            for World Action Models},
  author = {Jia, Bofang and Song, Xinyang and He, Runxu and Xiao, Wei and
            Ke, Fengyin and Liu, Haichao and Zhang, Qi and Zhang, Bairan and
            Wu, Zhenyu and Tang, Peizhi and Lin, Minghui and Zhang, Shizhe and
            Liang, Jingsong and Gao, Jingbo and Xue, Yuquan and Lin, Yudong and
            Li, Wanhua and Wang, Ziwei},
  journal = {arXiv preprint arXiv:2612.06153},
  year   = {2026},
  url    = {https://arxiv.org/abs/2612.06153}
}
```

## License

The code is released under the [MIT License](LICENSE). The base models' releases, LIBERO, LIBERO-Plus and RoboTwin 2.0
keep their own licenses. Model weights, datasets and simulator assets have their own terms.
