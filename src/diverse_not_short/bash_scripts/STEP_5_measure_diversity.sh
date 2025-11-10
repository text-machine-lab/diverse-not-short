#!/bin/bash
set -e

# Measure diversity and quality of the responses generated in STEP 4
eval_batch_size=32
model_being_evaluated="meta-llama/Llama-3.1-8B-Instruct"
path_eval_responses="/home/public/vdeshpan/diverse-not-short/data/eval_responses/${model_being_evaluated}/eval_responses.json"
path_decile_map="/home/public/vdeshpan/diverse-not-short/data/decile_map.csv"
CUDA_VISIBLE_DEVICES=7 python evaluation_scripts/measure_diversity.py \
    --path_eval_responses "${path_eval_responses}" \
    --model_name "${model_being_evaluated}" \
    --path_decile_map "${path_decile_map}" \
    --eval_batch_size ${eval_batch_size}