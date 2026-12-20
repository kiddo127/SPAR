#!/bin/bash
# SPAR domain-incremental learning
# Set DIL_DATA_ROOT to your local dataset root, and PY to your python interpreter.
export DIL_DATA_ROOT=${DIL_DATA_ROOT:-/path/to/your/data}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PY=${PY:-python}

# Add the *_ca.json variants (e.g. configs/officehome_spar_ca.json) for classifier alignment.
for cfg in officehome_spar domainnet_spar; do
    $PY main.py --config configs/${cfg}.json
done
