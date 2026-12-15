#!/usr/bin/env bash
set -euo pipefail

GPU_ID="0"
DATA_ROOT_TRAIN="/path/to/ssv2/videos"
DATA_ROOT_VAL="/path/to/ssv2/videos"
LABEL_CSV="/path/to/labels/something_v2_labels.csv"
MLM_LABEL="/path/to/labels/ssv2_mlm_labels.txt"

NUM_FRAMES=8
BATCH_SIZE=32
ACCUM_STEPS=1
SAVE_DIR="output_dir/ssv2/dta_clip_vit_b16_${NUM_FRAMES}f"

mkdir -p "${SAVE_DIR}"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

CUDA_VISIBLE_DEVICES="${GPU_ID}" python main.py \
    --model dta_clip_vit_b16 \
    --dataset ssv2 \
    --data_root_train "${DATA_ROOT_TRAIN}" \
    --data_root_val "${DATA_ROOT_VAL}" \
    --label_csv "${LABEL_CSV}" \
    --mlm_label "${MLM_LABEL}" \
    --save_dir "${SAVE_DIR}" \
    --auto_resume \
    --auto_remove \
    --num_frames "${NUM_FRAMES}" \
    --sampling_rate 0 \
    --auto_augment rand-m7-n4-mstd0.5-inc1 \
    --num_spatial_views 3 \
    --num_temporal_views 1 \
    --batch_size "${BATCH_SIZE}" \
    --accumulation_steps "${ACCUM_STEPS}" \
    --epochs 50 \
    --warmup_epochs 2 \
    --head_lr_mult 3.5 \
    --label_smoothing 0.05 \
    --num_queries 8 \
    --satd_layers 2 \
    --sape_type sincos \
    --use_mdb \
    --alpha 0.3 \
    --alpha_s 0.3 \
    --lambda_mlm 0.5 \
    --lambda_distill 0 \
    --eval_freq 2 \
    --save_freq 1 \
    2>&1 | tee "${SAVE_DIR}/${TIMESTAMP}.log"
