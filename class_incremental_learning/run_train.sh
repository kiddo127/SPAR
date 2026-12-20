#!/bin/bash
# SPAR class-incremental learning
# Set CIL_DATA_ROOT to your local dataset root, and PY to your python interpreter.
export CIL_DATA_ROOT=${CIL_DATA_ROOT:-/path/to/your/data}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PY=${PY:-python}

# Add the *_ca.json variants (e.g. exps/spar_cub_ca.json) for classifier alignment.
for cfg in spar_inr spar_cifar spar_cub spar_car; do
    $PY main.py --config=./exps/${cfg}.json
done
