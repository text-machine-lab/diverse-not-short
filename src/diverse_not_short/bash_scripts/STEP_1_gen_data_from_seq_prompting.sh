#!/bin/bash
set -e

# generate pairs of stories with sequential prompting and measure diversity for generated responses
CUDA_VISIBLE_DEVICES=7 python data_generation_filtration_scripts/generate_data.py \
    --model_name_or_path "meta-llama/Llama-3.1-8B-Instruct" \
    --reward_model_name_or_path "RLHFlow/ArmoRM-Llama3-8B-v0.1" \
    --device_index 0 \
    --num_word_tuples 2 \
    --max_prompt_len 1024 \
    --eval_batch_size 16 \
    --num_return_sequences 8 \
    --max_new_tokens 512 \
    --temperature 1.0 \
    --path_save "/home/public/vdeshpan/diverse-not-short/data" \
    --filename_wordlist "/home/public/vdeshpan/diverse-not-short/src/diverse_not_short/util_scripts/wordlist_train.json" \
    --seed 0