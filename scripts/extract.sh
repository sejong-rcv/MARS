#!/bin/bash
# MARS — feature extraction
set -e

DATASET=${DATASET:-DiDeMo}
DATA_ROOT=${DATA_ROOT:-./data}
MODEL_PATH=${MODEL_PATH:-./pretrained/VideoChat-Flash-Qwen2-7B_res448}
NUM_CHUNK=${NUM_CHUNK:-4}
GPUS=${GPUS:-0,1,2,3}
BATCH_SIZE=${BATCH_SIZE:-16}
NUM_FRAMES=${NUM_FRAMES:-16}

IFS=',' read -r -a GPU_ARR <<< "$GPUS"
if [ "${#GPU_ARR[@]}" -ne "$NUM_CHUNK" ]; then
    echo "GPUS lists ${#GPU_ARR[@]} device(s) but NUM_CHUNK=$NUM_CHUNK; they must match." >&2
    exit 1
fi

for i in $(seq 0 $((NUM_CHUNK - 1))); do
    CUDA_VISIBLE_DEVICES=${GPU_ARR[$i]} python extract.py \
        --dataset "$DATASET" \
        --data_root "$DATA_ROOT" \
        --model_path "$MODEL_PATH" \
        --num_frames "$NUM_FRAMES" \
        --batch_size "$BATCH_SIZE" \
        --num_chunk "$NUM_CHUNK" \
        --chunk_idx "$i" &
done
wait
echo "done: $(ls "$DATA_ROOT/$DATASET/features" | wc -l) features in $DATA_ROOT/$DATASET/features"
