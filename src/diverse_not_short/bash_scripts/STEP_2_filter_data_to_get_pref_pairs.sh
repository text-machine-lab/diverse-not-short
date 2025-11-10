#!/bin/bash
set -e

base_path="/home/public/vdeshpan/diverse-not-short"
model_name_or_path="meta-llama/Llama-3.1-8B-Instruct"
# filter the generated data to curate preference learning dataset
python data_generation_filtration_scripts/filter_data.py \
    --path_read_dir "${base_path}/data/raw_data/${model_name_or_path}" \
    --path_save_file "${base_path}/data/filtered_pref_data/${model_name_or_path}_filtered_pref_data.json" \
    --filter_rule "dns-lite" \
    --cap_size 3000