# SPAR: Spectral Probing for Adaptive Rank in Continual Learning

Official implementation of *Rethinking Directional Constraints in Continual Learning through Spectral Capacity* (ICLR 2027).

## Method Overview

SPAR (Spectral Probing for Adaptive Rank) controls the spectral capacity of task updates without explicit directional constraints.

**1. Spectral probing.** Before training task $t$, the model is directly fine-tuned for one epoch on the task (without LoRA). For each adapted layer, the update $\Delta W_t^{(\ell)} = W_{t,\mathrm{probe}}^{(\ell)} - W_{t-1}^{(\ell)}$ is decomposed by SVD, and its spectral demand is measured by

$$
s_t^{(\ell)} = \lVert \Delta W_t^{(\ell)} \rVert_F \cdot r_{\mathrm{eff},t}^{(\ell)}
$$

where $r_{\mathrm{eff}}$ is the entropy-based effective rank of the squared singular values. The probe is discarded and $W_{t-1}$ is restored.

**2. Demand-aware rank allocation.** Each layer keeps the cumulative score $S_t^{(\ell)} = \sum_{i \le t} s_i^{(\ell)}$ and allocates the task LoRA rank as

$$
r_t^{(\ell)} = \left\lfloor r_{\min} + (r_{\max}^{(\ell)} - r_{\min}) \frac{s_t^{(\ell)}}{S_t^{(\ell)}} \right\rceil, \quad r_{\min}=8, \quad r_{\max}^{(\ell)} = d_{\mathrm{out}}^{(\ell)}.
$$

**3. Task training.** LoRA is applied to the `attn.qkv` and `mlp.fc1` layers, trained with a bias-free cosine classifier, and merged into the backbone after each task. An optional classifier alignment (CA) stage refines the classifier with class-conditional Gaussian sampling.

## Code Structure

```
SPAR_release/
├── class_incremental_learning/   # CIL benchmark (based on PyCIL)
│   ├── models/                   # SPAR learner + base class
│   ├── utils/                    # Data loading, network definition, rank allocation
│   ├── backbone/                 # Classifier head
│   ├── exps/                     # Experiment configs (*.json)
│   └── main.py                   # Entry point
└── domain_incremental_learning/  # DIL benchmark (based on DUCT)
    ├── methods/                  # SPAR learner + base class
    ├── models/                   # Network definition + classifier head
    ├── utils/                    # Data loading, training utilities, rank allocation
    ├── configs/                  # Experiment configs (*.json)
    └── main.py                   # Entry point
```

## Requirements

```bash
conda env create -f environment.yml
conda activate spar
```

Or install manually with `pip install -r requirements.txt`.

## Datasets

Set the dataset root through environment variables (see the configs for the expected layout).

### Class-incremental learning

```bash
export CIL_DATA_ROOT=/path/to/your/data
```

Expected layout:

```
$CIL_DATA_ROOT/
├── imagenet-r/train/   # class subfolders (200 classes)
├── imagenet-r/test/
├── cub/train/          # 200 classes
├── cub/test/
├── cars196/train/      # 196 classes
├── cars196/val/
└── cifar100/           # downloaded automatically by torchvision
```

### Domain-incremental learning

```bash
export DIL_DATA_ROOT=/path/to/your/data
```

Expected layout:

```
$DIL_DATA_ROOT/
├── OfficeHome/         # Art/ Clipart/ Product/ Real_World/ with class subfolders
└── DomainNet/          # {clipart,infograph,painting,quickdraw,real,sketch}_{train,test}.txt
```

Each DomainNet txt file contains lines of `<relative_image_path> <label>`. Train/test txt lists for OfficeHome are generated automatically (70/30 split, seed-controlled).

## Quick Start

### Class-Incremental Learning

```bash
cd class_incremental_learning

# ImageNet-R / CIFAR-100 / CUB-200 / Cars-196 (without classifier alignment)
python main.py --config=./exps/spar_inr.json   --seed 1993 1994 1995
python main.py --config=./exps/spar_cifar.json --seed 1993 1994 1995
python main.py --config=./exps/spar_cub.json   --seed 1993 1994 1995
python main.py --config=./exps/spar_car.json   --seed 1993 1994 1995

# With classifier alignment (+CA)
python main.py --config=./exps/spar_inr_ca.json   --seed 1993 1994 1995
python main.py --config=./exps/spar_cifar_ca.json --seed 1993 1994 1995
python main.py --config=./exps/spar_cub_ca.json   --seed 1993 1994 1995
python main.py --config=./exps/spar_car_ca.json   --seed 1993 1994 1995
```

### Domain-Incremental Learning

```bash
cd domain_incremental_learning

python main.py --config configs/officehome_spar.json    --seed 1993 1994 1995
python main.py --config configs/domainnet_spar.json     --seed 1993 1994 1995

# With classifier alignment (+CA)
python main.py --config configs/officehome_spar_ca.json --seed 1993 1994 1995
python main.py --config configs/domainnet_spar_ca.json  --seed 1993 1994 1995
```

The Cars-196 classifier-alignment config (`exps/spar_car_ca.json`) enables self-distillation on old-class logits (`use_distill: true`, `distill_weight: 0.25`); all other configs train with the cross-entropy loss only. `run_train.sh` in each subproject runs the main configs.

## Results

Paper results (Last-Acc / Inc-Acc, mean over seeds 1993–1995):

| Setting | ImageNet-R | CIFAR-100 | CUB-200 | Cars-196 |
|---|---|---|---|---|
| SPAR (no CA) | 81.66 / 86.62 | 90.05 / 93.89 | 82.53 / 88.65 | 67.84 / 76.90 |
| SPAR + CA | 83.10 / 87.73 | 92.13 / 95.03 | 90.34 / 93.18 | 78.61 / 84.16 |

| Setting | Office-Home | DomainNet |
|---|---|---|
| SPAR (no CA) | 88.59 / 86.18 | 70.80 / 70.18 |
| SPAR + CA | 89.25 / 86.70 | 70.88 / 70.41 |

## Citation

```bibtex
@inproceedings{li2027rethinking,
  title={Rethinking Directional Constraints in Continual Learning through Spectral Capacity},
  author={Li, Longhua and Xu, Jiaze and Lv, Junhao and Zhu, Wenxuan and Qi, Lei and Geng, Xin},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```

## Acknowledgments

- The CIL framework is built upon [PyCIL](https://github.com/LAMDA-CL/PyCIL).
- The DIL framework is built upon [DUCT](https://github.com/Estrella-fugaz/CVPR25-Duct).

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
