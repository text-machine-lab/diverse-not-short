#!/bin/bash
set -e

# model/chckpoint to evaluate
model_name_or_path="meta-llama/Llama-3.1-8B-Instruct"
save_filename="/home/public/vdeshpan/diverse-not-short/data/eval_responses/${model_name_or_path}/eval_responses.json"

# generate responses to eval from the above model/checkpoint
CUDA_VISIBLE_DEVICES=7 python evaluation_scripts/measure_diversity.py \
    --model_name_or_path ${model_name_or_path} \
    --device_index 0 \
    --eval_batch_size 768 \
    --save_filename ${save_filename}