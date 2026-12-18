#!/usr/bin/env bash
set -e

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source /data1/zhaofeng/anaconda3/bin/activate
conda activate ar

CUDA_VISIBLE_DEVICES="${TRAIN_CUDA_VISIBLE_DEVICES:-4,5,6,7}" \
    accelerate launch --config_file configs/multiple_ee4d.yaml --main_process_port 0 \
    train_pose.py --config configs/configs_ee4d.json

bash test_ee4d.sh
