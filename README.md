<div align="center">

# BridgeTA

### Bridging the Representation Gap in Knowledge Distillation via Teacher Assistant for Bird's Eye View Map Segmentation

[![ICRA 2026](https://img.shields.io/badge/ICRA-2026-blue.svg)](https://ieeexplore.ieee.org/document/11696738)
[![IEEE Xplore](https://img.shields.io/badge/IEEE%20Xplore-11696738-00629B.svg?logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/document/11696738)
[![arXiv](https://img.shields.io/badge/arXiv-2508.09599-b31b1b.svg)](https://arxiv.org/abs/2508.09599)
[![Python](https://img.shields.io/badge/Python-3.8-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Built on BEVFusion](https://img.shields.io/badge/built%20on-BEVFusion-8A2BE2.svg)](https://github.com/mit-han-lab/bevfusion)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Beomjun Kim, Suhan Woo, Sejong Heo, Euntai Kim

**Accepted at ICRA 2026** · [Paper (IEEE Xplore)](https://ieeexplore.ieee.org/document/11696738) · [arXiv](https://arxiv.org/abs/2508.09599)

**A cost-effective KD framework that distills a LiDAR-Camera fusion teacher into a Camera-only student, with _zero_ extra inference cost.**

</div>

<p align="center">
  <img src="assets/overall_framework.png" width="92%" alt="BridgeTA overview"/>
</p>

## Highlights

- **Teacher Assistant (TA) for BEV distillation.** A TA network fuses the teacher's LiDAR BEV feature with the student's Camera BEV feature, forming an intermediate representation that bridges the modality gap.
- **Dual-path loss grounded in Young's Inequality.** The direct teacher→student path is split into teacher→TA and TA→student, and the optimal weight ε\* = ‖R<sup>TA</sup>−R<sup>T</sup>‖ / ‖R<sup>S</sup>−R<sup>TA</sup>‖ gives the tightest upper bound.
- **Multi-level distillation.** Feature-Level (FLD), Decoded-Level (DLD) and Logit-Level (LLD) distillation capture complementary information across the network.
- **Student architecture untouched.** Teacher and TA are used only in training, so inference cost is identical to the Camera-only baseline.

## Method

BridgeTA distills at three levels. For every level, the loss is the Young's-inequality dual path

```
L_level = (1 + ε*) · L_ta2s + (1 + 1/ε*) · L_t2ta
```

| Level | Teacher / TA / Student representation | Loss |
| :--- | :--- | :--- |
| **FLD** | F<sub>fus</sub><sup>T</sup> / F<sub>fus</sub><sup>TA</sup> / F<sub>cam</sub><sup>S</sup> | dual-path MSE |
| **DLD** | F<sub>dec</sub><sup>T</sup> / F<sub>dec</sub><sup>TA</sup> / F<sub>dec</sub><sup>S</sup> | dual-path MSE |
| **LLD** | L<sup>T<sub>T</sub></sup> / L<sup>TA<sub>TA</sub></sup> / L<sup>S<sub>S</sub></sup> | dual-path MSE (base) **+** KL on student features through teacher / TA heads (aux) |

The total objective is

```
L_total = L_seg + λ1 · L_FLD + λ2 · L_DLD + λ3 · L_LLD
```

### Where is it in the code?

| Paper | Code |
| :--- | :--- |
| Teacher / TA / Student | `encoders`, `fuser`, `decoder`, `heads` / `heads_ta` / `encoders_student`, `decoder_student`, `heads_student` |
| Dual-path loss with ε\* | `BridgeTA.dual_path_loss` in [`mmdet3d/models/fusion_models/BridgeTA.py`](mmdet3d/models/fusion_models/BridgeTA.py) |
| FLD / DLD / LLD | `loss/fld_*`, `loss/dld_*`, `loss/lld_base_*`, `loss/lld_aux_*` |
| λ1, λ2, λ3 | `lambda_fld`, `lambda_dld`, `lambda_lld` in [`configs/nuscenes/seg/BridgeTA.yaml`](configs/nuscenes/seg/BridgeTA.yaml) |

## Results

BEV map segmentation on the nuScenes validation set (IoU %, LC → C: LiDAR-Camera teacher to Camera-only student).

### Comparison with Camera-only methods

| Method | Drivable | Ped. Cross | Walkway | Stopline | Carpark | Divider | **mIoU** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LSS | 75.4 | 38.8 | 46.3 | 30.3 | 39.1 | 36.5 | 44.4 |
| CVT | 74.3 | 36.8 | 39.9 | 25.8 | 35.0 | 29.4 | 40.2 |
| BEVFusion-C | 81.7 | 54.8 | 58.4 | 47.4 | 50.7 | 46.4 | 56.6 |
| MapPrior | 81.7 | 54.6 | 58.3 | 46.7 | 53.3 | 45.1 | 56.7 |
| X-Align | 82.4 | 55.6 | 59.3 | 49.6 | 53.8 | 47.4 | 58.0 |
| MetaBEV | 83.3 | 56.7 | 61.4 | 50.8 | 55.5 | 48.0 | 59.3 |
| DDP | **83.6** | 58.3 | 61.6 | 52.4 | 51.4 | 49.2 | 59.4 |
| RGC | 81.7 | 57.1 | 60.5 | 51.7 | 53.8 | **53.5** | 59.7 |
| **BridgeTA (Ours)** | 83.3 | **58.6** | **62.9** | **53.6** | **56.6** | 50.1 | **60.8** |

### Comparison with KD methods

| Method | Modality | Drivable | Ped. Cross | Walkway | Stopline | Carpark | Divider | **mIoU** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SimDistill | LC → C | 82.4 | 57.3 | 61.3 | 51.1 | 54.4 | 48.3 | 59.2 |
| MapDistill | LC → C | 82.6 | 57.4 | 61.7 | 51.6 | 54.5 | 48.8 | 59.5 |
| **BridgeTA (Ours)** | LC → C | **83.3** | **58.6** | **62.9** | **53.6** | **56.6** | **50.1** | **60.8** |

## Getting Started

### Installation

- Python >= 3.8, < 3.9
- OpenMPI = 4.0.4 and mpi4py = 3.0.3 (for torchpack)
- Pillow = 8.4.0
- [PyTorch](https://github.com/pytorch/pytorch) >= 1.9, <= 1.10.2
- [mmcv](https://github.com/open-mmlab/mmcv) = 1.4.0, [mmdetection](https://github.com/open-mmlab/mmdetection) = 2.20.0
- [torchpack](https://github.com/mit-han-lab/torchpack), [tqdm](https://github.com/tqdm/tqdm), [nuscenes-devkit](https://github.com/nutonomy/nuscenes-devkit)

```bash
git clone https://github.com/kxxbeomjun/BridgeTA.git && cd BridgeTA
python setup.py develop
```

A [Dockerfile](docker/Dockerfile) is also provided:

```bash
cd docker && docker build . -t bridgeta
nvidia-docker run -it -v `pwd`/../data:/dataset --shm-size 16g bridgeta /bin/bash
```

### Data preparation

Download nuScenes (including the map expansion) and follow the [MMDetection3D instructions](https://github.com/open-mmlab/mmdetection3d/blob/master/docs/en/datasets/nuscenes_det.md):

```
BridgeTA
├── mmdet3d
├── tools
├── configs
├── data
│   └── nuscenes
│       ├── maps
│       ├── samples
│       ├── sweeps
│       ├── v1.0-trainval
│       ├── nuscenes_infos_train.pkl
│       └── nuscenes_infos_val.pkl
```

### Training

BridgeTA starts from a trained LiDAR-Camera fusion **teacher** and a trained Camera-only **student** (BEVFusion segmentation models). Set their paths in [`configs/nuscenes/seg/BridgeTA.yaml`](configs/nuscenes/seg/BridgeTA.yaml). The student backbone is initialized from the Swin-T pretrained weights `pretrained/swint-nuimages-pretrained.pth`, which you can download from the links in the [BEVFusion repository README](https://github.com/mit-han-lab/bevfusion) and place under `pretrained/`:

```yaml
teacher_ckpt_path: pretrained/teacher_ckpt_path
student_ckpt_path: pretrained/student_ckpt_path
lambda_fld: 2.0   # λ1
lambda_dld: 1.0   # λ2
lambda_lld: 1.0   # λ3
```

The checkpoints are loaded by key prefix, so the weights must be saved with the following prefixes:

| Checkpoint | Required key prefixes |
| :--- | :--- |
| Teacher (LiDAR-Camera fusion, BEVFusion format) | `encoders.`, `fuser.`, `decoder.`, `heads.` |
| Student (Camera-only) | `encoders_student.`, `decoder_student.`, `heads_student.` |

A standard BEVFusion Camera-only checkpoint uses `encoders.`, `decoder.` and `heads.`, so rename these keys to the `*_student.` prefixes before using it as the student checkpoint.

Then run distillation (the teacher and TA are frozen; the paper uses 2 GPUs, batch size 6, lr 1e-4, 20 epochs, cosine annealing):

```bash
torchpack dist-run -np 2 python tools/train.py configs/nuscenes/seg/BridgeTA.yaml
```

### Evaluation

Only the Camera branch of the student is used at test time:

```bash
torchpack dist-run -np 2 python tools/test.py configs/nuscenes/seg/BridgeTA.yaml [checkpoint].pth --eval map
```

## Citation

If you find BridgeTA useful, please consider citing:

```bibtex
@inproceedings{kim2026bridgeta,
  title         = {BridgeTA: Bridging the Representation Gap in Knowledge Distillation via Teacher Assistant for Bird's Eye View Map Segmentation},
  author        = {Kim, Beomjun and Woo, Suhan and Heo, Sejong and Kim, Euntai},
  booktitle     = {IEEE International Conference on Robotics and Automation (ICRA)},
  year          = {2026},
  eprint        = {2508.09599},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## Acknowledgements

BridgeTA is developed on top of [BEVFusion](https://github.com/mit-han-lab/bevfusion) and implemented with [MMDetection3D](https://github.com/open-mmlab/mmdetection3d).
