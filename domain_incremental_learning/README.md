# SPAR for Domain-Incremental Learning

DIL implementation based on the [DUCT](https://github.com/Estrella-fugaz/CVPR25-Duct) framework.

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

Set `DIL_DATA_ROOT` to your data directory:

```bash
export DIL_DATA_ROOT=/path/to/your/data
```

### DomainNet

```
$DIL_DATA_ROOT/DomainNet/
├── clipart_train.txt
├── clipart_test.txt
├── infograph_train.txt
├── infograph_test.txt
├── painting_train.txt
├── painting_test.txt
├── quickdraw_train.txt
├── quickdraw_test.txt
├── real_train.txt
├── real_test.txt
├── sketch_train.txt
└── sketch_test.txt
```

Each txt file contains lines of `<relative_image_path> <label>`.

### Office-Home

```
$DIL_DATA_ROOT/OfficeHome/
├── Art/
├── Clipart/
├── Product/
└── Real_World/
```

The train/test split txt files are generated automatically (70/30 split).

## Training

```bash
export DIL_DATA_ROOT=/path/to/your/data

# Office-Home (4 domains)
python main.py --config configs/officehome_spar.json --seed 1993 1994 1995

# DomainNet (6 domains)
python main.py --config configs/domainnet_spar.json --seed 1993 1994 1995
```

Classifier alignment (CA) variants are provided in `configs/*_ca.json`.

Config files are in `configs/`. Key parameters:
- `task_name`: ordered list of domains
- `init_cls` / `increment`: number of classes per domain
- `total_sessions`: number of domains
- `epochs`: training epochs per task
- `ca_epochs`: classifier alignment epochs
- `use_ca`: enable classifier alignment
- `bcb_lrscale`: backbone learning rate scale

## Code Structure

```
domain_incremental_learning/
├── methods/spar.py  # SPAR learner (spectral probing, LoRA training, classifier alignment)
├── methods/base.py  # Base learner class
├── models/vit_inc.py  # Network definition (LoRAMlp, LoRAAttention, SPARNet)
├── models/linears.py  # Classifier head
├── utils/rank_scheduler.py  # Spectral demand score and rank allocation
├── utils/data.py    # Dataset classes
├── utils/data_manager.py
├── utils/factory.py # Model factory
├── utils/toolkit.py # Utility functions
├── trainer.py       # Training loop
├── main.py          # Entry point
└── configs/         # Experiment configs (*.json)
```

## Acknowledgments

Built upon [DUCT](https://github.com/Estrella-fugaz/CVPR25-Duct).
