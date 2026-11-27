#!/bin/bash
# MARS — MSRVTT
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUBLAS_WORKSPACE_CONFIG=:4096:8

GPUS=${GPUS:-0,1}
NPROC=${NPROC:-2}
PORT=${PORT:-53378}
DATA_ROOT=${DATA_ROOT:-./data}
MODEL_PATH=${MODEL_PATH:-./pretrained/VideoChat-Flash-Qwen2-7B_res448}
OUTPUT_DIR=${OUTPUT_DIR:-./checkpoint/mars_msrvtt}
USE_WANDB=${USE_WANDB:-0}

LAYERS="-28 -27 -26 -25 -24 -23 -22 -21 \
        -20 -19 -18 -17 -16 -15 -14 -13 \
        -12 -11 -10 -9 -8 -7 -6 -5 \
        -4 -3 -2 -1"

WANDB_ARGS=""
[ "$USE_WANDB" = "1" ] && WANDB_ARGS="--use_wandb --wandb_project MARS --wandb_run_name mars_msrvtt"

CUDA_VISIBLE_DEVICES=$GPUS torchrun \
    --nproc_per_node=$NPROC --master_port=$PORT \
    -m mars.main \
    --dataset MSRVTT \
    --data_root $DATA_ROOT --model_path $MODEL_PATH \
    --batch_size 16 --batch_size_eval 8 --accum_iter 16 \
    --epochs 3 --lr 1e-4 --warmup_epochs 1 \
    --lora_r 128 --lora_alpha 256 --lora_drop 0.05 \
    --gradient_checkpointing \
    --temperature 0.05 \
    --M 3 --lambda_div 0.1 --div_kind cosine \
    --multi_positive \
    --multi_layer_indices $LAYERS \
    --use_weighted_sum --ws_lr_mult 100.0 --ws_temperature 1.0 \
    --lambda_hn 0.05 --hn_margin 0.04 \
    --hn_topk 1 \
    $WANDB_ARGS \
    --output_dir $OUTPUT_DIR
