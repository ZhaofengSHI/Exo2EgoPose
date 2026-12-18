#!/usr/bin/env bash
set -e

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source /data1/zhaofeng/anaconda3/bin/activate
conda activate ar

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CUDA_VISIBLE_DEVICES="${TRAIN_CUDA_VISIBLE_DEVICES:-0,1,2,3}" \
    accelerate launch --config_file configs/multiple_ah.yaml --main_process_port 0 \
    train_pose.py --config configs/configs_ah.json

bash test_ah.sh
