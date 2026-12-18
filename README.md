# Exo2EgoPose: Leveraging Exocentric Demonstrations for Vision-Language guided Egocentric 3D Hand Pose Forecasting

**ACM Multimedia 2026 (ACM MM ’26)**

Zhaofeng Shi, Heqian Qiu, Lanxiao Wang, Xiang Li, and Hongliang Li

[ACM paper](https://doi.org/10.1145/3767308.3835547) · [arXiv](https://arxiv.org/abs/2607.15890)

## Abstract

Perceiving multimodal cues and forecasting fine-grained actions from an egocentric (Ego) perspective is vital for applications like robot manipulation. However, previous studies either rely mainly on under-informed visual inputs to predict coarse human motions or follow the VRM/VLA paradigm, which suffers from insufficient robot data and the gap between human and robot embodiments. We observe that 3D hand pose naturally serves as a unified representation to bridge human-robot actions. Hence, we investigate an under-explored Vision-Language guided Egocentric 3D Hand Pose Forecasting (VL-EHPF) task, which aims to predict future Ego 3D hand poses from visual observations, a language instruction, and pose states. To overcome the limited field-of-view and highly dynamic motions in the Ego view, we propose a framework dubbed Exo2EgoPose, which innovatively leverages holistic and stable exocentric (Exo) demonstrations as guidance to compensate for partial and dynamic Ego-view cues. Specifically, we introduce a Dual-level Exocentric Reconstruction Module (DERM), which incorporates the paired Exo videos as supervision to reconstruct their video-level and chunked frame-level representations, thereby modeling spatial contexts and temporal dynamics. Then, the Global-to-Local Modulation Module (GLMM) utilizes the reconstructed hierarchical Exo representations for progressive feature refinement via attention mechanisms and adaptive modulation, enabling comprehensive Exo guidance for accurate Ego hand pose forecasting. Extensive experiments on AssemblyHands, Ego-Exo4D, and our newly constructed EgoMe-pose benchmarks show the superiority of our method, which outperforms state-of-the-art methods by a large margin. Moreover, it demonstrates an effective human-to-robot transfer capability and yields improvements on the CALVIN dataset. Code is available at https://github.com/ZhaofengSHI/Exo2EgoPose.

[ACM paper](https://doi.org/10.1145/3767308.3835547) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Release status

This is a preliminary code release. Full end-to-end verification is still in progress. The benchmark will be released separately.

## Requirements

Our Conda environment is based on the setup from [AR-VRM (ICCV 2025)](https://github.com/idejie/AR).

Use Python 3.10.6 with the CUDA 12.4 builds of PyTorch 2.4.0 and TorchVision 0.19.0. The Python dependencies are listed in [`requirements.txt`](requirements.txt).

```bash
conda create -n ar python=3.10.6 pip
conda activate ar
python -m pip install -r requirements.txt
```

## Training and evaluation

| Dataset | Train, then evaluate | Evaluate an existing checkpoint |
| --- | --- | --- |
| AssemblyHands | `bash pose_ah.sh` | `bash test_ah.sh` |
| Ego-Exo4D | `bash pose_ee4d.sh` | `bash test_ee4d.sh` |
| EgoMe-pose | `bash pose_egome.sh` | `bash test_egome.sh` |

## Citation

```bibtex
@inproceedings{shi2026exo2egopose,
  title={Exo2EgoPose: Leveraging exocentric demonstrations for vision-language guided egocentric 3D hand pose forecasting},
  author={Shi, Zhaofeng and Qiu, Heqian and Wang, Lanxiao and Li, Xiang and Li, Hongliang},
  booktitle={Proceedings of the 34th ACM International Conference on Multimedia},
  pages={8925--8934},
  year={2026}
}
```
