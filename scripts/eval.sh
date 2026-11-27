#!/bin/bash
# MARS — evaluation
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUBLAS_WORKSPACE_CONFIG=:4096:8

DATASET=${DATASET:-DiDeMo}
M=${M:-4}
CKPT=${CKPT:?set CKPT=/path/to/checkpoint_best.pth}
GPUS=${GPUS:-0,1}
NPROC=${NPROC:-2}
PORT=${PORT:-53390}
DATA_ROOT=${DATA_ROOT:-./data}
MODEL_PATH=${MODEL_PATH:-./pretrained/VideoChat-Flash-Qwen2-7B_res448}
OUTPUT_DIR=${OUTPUT_DIR:-./checkpoint/mars_eval_${DATASET}}
NUM_WORKERS=${NUM_WORKERS:-8}

LAYERS="-28 -27 -26 -25 -24 -23 -22 -21 \
        -20 -19 -18 -17 -16 -15 -14 -13 \
        -12 -11 -10 -9 -8 -7 -6 -5 \
        -4 -3 -2 -1"

CUDA_VISIBLE_DEVICES=$GPUS torchrun \
    --nproc_per_node=$NPROC --master_port=$PORT \
    -m mars.main \
    --dataset $DATASET \
    --data_root $DATA_ROOT --model_path $MODEL_PATH \
    --batch_size 8 --batch_size_eval 8 --accum_iter 20 \
    --epochs 5 --lr 2e-4 --warmup_epochs 1 \
    --num_workers $NUM_WORKERS \
    --lora_r 128 --lora_alpha 256 --lora_drop 0.05 \
    --gradient_checkpointing \
    --temperature 0.05 \
    --M $M --lambda_div 0.1 --div_kind cosine \
    --multi_layer_indices $LAYERS \
    --use_weighted_sum --ws_lr_mult 100.0 --ws_temperature 1.0 \
    --lambda_hn 0.05 --hn_margin 0.04 \
    --hn_topk 1 \
    --output_dir $OUTPUT_DIR \
    --eval --resume $CKPT
