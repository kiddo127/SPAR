# SPAR for Class-Incremental Learning

CIL implementation based on the [PyCIL](https://github.com/LAMDA-CL/PyCIL) framework.

## Requirements

```bash
conda env create -f ../environment.yml
conda activate spar
```

Or install dependencies manually:

```bash
pip install -r ../requirements.txt
```

## Dataset Preparation

Set `CIL_DATA_ROOT` to your data directory:

```bash
export CIL_DATA_ROOT=/path/to/your/data
```

Expected layout:

```
$CIL_DATA_ROOT/
├── imagenet-r/train/   # class subfolders
├── imagenet-r/test/
├── cub/train/
├── cub/test/
├── cars196/train/
├── cars196/val/
└── cifar100/           # downloaded automatically by torchvision
```

## Training

```bash
export CIL_DATA_ROOT=/path/to/your/data

# ImageNet-R (10 tasks, 20 initial / 20 incremental classes)
python main.py --config=./exps/spar_inr.json --seed 1993 1994 1995

# CIFAR-100 (10 tasks, 10 initial / 10 incremental classes)
python main.py --config=./exps/spar_cifar.json --seed 1993 1994 1995

# CUB-200 (10 tasks, 20 initial / 20 incremental classes)
python main.py --config=./exps/spar_cub.json --seed 1993 1994 1995

# Cars-196 (10 tasks, 20 initial / 20 incremental classes)
python main.py --config=./exps/spar_car.json --seed 1993 1994 1995
```

Classifier alignment (CA) variants are provided in `exps/*_ca.json`. The Cars-196
+CA config (`spar_car_ca.json`) enables self-distillation (`use_distill: true`,
`distill_weight: 0.25`); the other configs train with cross-entropy only.

Config files are in `exps/`. Key parameters:
- `init_cls`: number of classes in the first task
- `increment`: number of classes added per task
- `epochs`: training epochs per task
- `ca_epochs`: classifier alignment epochs
- `use_ca`: enable classifier alignment
- `bcb_lrscale`: backbone learning rate scale
- `use_distill` / `distill_weight`: self-distillation on old-class logits

## Code Structure

```
class_incremental_learning/
├── models/spar.py       # SPAR learner (spectral probing, LoRA training, classifier alignment)
├── models/base.py       # Base learner class
├── utils/inc_net.py     # Network definition (LoRAMlp, LoRAAttention, SPARNet)
├── utils/rank_scheduler.py  # Spectral demand score and rank allocation
├── utils/data.py        # Dataset classes
├── utils/data_manager.py
├── utils/factory.py     # Model factory
├── utils/toolkit.py     # Utility functions
├── backbone/linears.py  # Classifier head
├── trainer.py           # Training loop
├── main.py              # Entry point
└── exps/                # Experiment configs (*.json)
```

## Acknowledgments

Built upon [PyCIL](https://github.com/LAMDA-CL/PyCIL).
