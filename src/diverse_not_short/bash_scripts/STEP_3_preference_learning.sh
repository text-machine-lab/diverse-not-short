#!/bin/bash
set -e

model_name_or_path="allenai/OLMo-2-1124-7B-Instruct"
dataset_name="data/filtered_pref_data/${model_name_or_path}_filtered_pref_data.json"
learning_rate=1e-5
beta=0.1
per_device_train_batch_size=2
global_batch_size=64
lora_r=16
lora_alpha=16
data_cap_size=3000

CUDA_VISIBLE_DEVICES=0 python ft_scripts/ft_dpo.py \
    --model_name_or_path "${model_name_or_path}" \
    --dataset_name "${dataset_name}" \
    --learning_rate ${learning_rate} \
    --beta ${beta} \
    --per_device_train_batch_size ${per_device_train_batch_size} \
    --global_batch_size ${global_batch_size} \
    --lora_r ${lora_r} \
    --lora_alpha ${lora_alpha} \
    --data_cap_size ${data_cap_size}