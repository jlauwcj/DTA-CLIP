#!/usr/bin/env bash
set -euo pipefail

GPU_ID="0"
DATA_ROOT_TRAIN="/path/to/kinetics400/train"
DATA_ROOT_VAL="/path/to/kinetics400/val"
LABEL_CSV="/path/to/labels/kinetics_400_labels.csv"
MLM_LABEL="/path/to/labels/k400_mlm_labels.txt"

NUM_FRAMES=8
BATCH_SIZE=32
ACCUM_STEPS=1
SAVE_DIR="output_dir/k400/dta_clip_vit_b16_${NUM_FRAMES}f"

mkdir -p "${SAVE_DIR}"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

CUDA_VISIBLE_DEVICES="${GPU_ID}" python main.py \
    --model clip_vit_base_patch16_multimodal_adapter12x384 \
    --dataset k400 \
    --data_root_train "${DATA_ROOT_TRAIN}" \
    --data_root_val "${DATA_ROOT_VAL}" \
    --label_csv "${LABEL_CSV}" \
    --mlm_label "${MLM_LABEL}" \
    --save_dir "${SAVE_DIR}" \
    --auto_resume \
    --auto_remove \
    --num_frames "${NUM_FRAMES}" \
    --sampling_rate 16 \
    --resize_type random_short_side_scale_jitter \
    --scale_range 1.0 1.15 \
    --mirror \
    --num_spatial_views 4 \
    --num_temporal_views 3 \
    --batch_size "${BATCH_SIZE}" \
    --accumulation_steps "${ACCUM_STEPS}" \
    --epochs 12 \
    --warmup_epochs 2 \
    --head_lr_mult 2.0 \
    --label_smoothing 0.1 \
    --num_queries 8 \
    --satd_layers 2 \
    --sape_type sincos \
    --use_tcq \
    --use_fgc \
    --alpha 1.0 \
    --alpha_s 0.5 \
    --alpha_c 0.1 \
    --lambda_mlm 0.5 \
    --lambda_distill 2.0 \
    --eval_freq 12 \
    --save_freq 4 \
    2>&1 | tee "${SAVE_DIR}/${TIMESTAMP}.log"
