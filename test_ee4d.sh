#!/usr/bin/env bash
set -e

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source /data1/zhaofeng/anaconda3/bin/activate
conda activate ar

CUDA_VISIBLE_DEVICES="${TEST_CUDA_VISIBLE_DEVICES:-0}" \
    accelerate launch --config_file configs/single_ee4d.yaml --main_process_port 0 \
    evaluate_pose_new_v2.py --config configs/configs_ee4d.json
