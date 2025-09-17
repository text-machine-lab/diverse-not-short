# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
# Full training
python trl/scripts/dpo.py \
    --dataset_name trl-lib/ultrafeedback_binarized \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --learning_rate 5.0e-7 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing \
    --logging_steps 25 \
    --eval_strategy steps \
    --eval_steps 50 \
    --output_dir Qwen2-0.5B-DPO \
    --no_remove_unused_columns

# LoRA:
python trl/scripts/dpo.py \
    --dataset_name trl-lib/ultrafeedback_binarized \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --learning_rate 5.0e-6 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing \
    --logging_steps 25 \
    --eval_strategy steps \
    --eval_steps 50 \
    --output_dir Qwen2-0.5B-DPO \
    --no_remove_unused_columns \
    --use_peft \
    --lora_r 32 \
    --lora_alpha 16
"""

import argparse

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser

from trl import (
    DPOConfig,
    DPOTrainer,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.trainer.utils import SIMPLE_CHAT_TEMPLATE

# our imports
import os
import json
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
import time
import ipdb
from datasets import Dataset
import wandb
from peft import LoraConfig, TaskType
from util_scripts import data_utils, model_utils


# Define and parse arguments.
@dataclass
class ScriptArguments:
    """
    The name of the Casual LM model we wish to fine with SFTTrainer
    """

    # model and data -----------------------------------------------------------------------------------------------------------
    model_name_or_path: Optional[str] = field(default="meta-llama/Llama-3.1-8B-Instruct", metadata={"help": "the model name"})
    dataset_name: Optional[str] = field(default=None, metadata={"help": "the dataset name"})
    save_path: Optional[str] = field(default="/home/public/vdeshpan/creativity/results/07May2025", metadata={"help": "Save model at this path."})

    # main hyperparameters -----------------------------------------------------------------------------------------------------
    # Adam
    weight_decay: Optional[float] = field(default=0.00, metadata={"help": "the weight decay"})
    learning_rate: Optional[float] = field(default=1e-4, metadata={"help": "the learning rate"})
    lr_warmup_ratio: Optional[float] = field(default=0.1, metadata={"help": "the learning rate warmup"})
    # DPO
    loss_type: Optional[str] = field(default="sigmoid", metadata={"help": "sigmoid is from the original DPO paper"})
    beta: Optional[float] = field(default=0.1, metadata={"help": "Higher values of beta means less deviation from the reference policy"})
    # training
    per_device_train_batch_size: Optional[int] = field(default=32, metadata={"help": "the batch size"})
    global_batch_size: Optional[int] = field(default=1024, metadata={"help": "the global batch size"})
    max_seq_length: Optional[int] = field(default=512, metadata={"help": "Input sequence length"})
    gradient_accumulation_steps: Optional[int] = field(
        default=None, metadata={"help": "the number of gradient accumulation steps"}
    )
    num_train_epochs: Optional[int] = field(default=1, metadata={"help": "the number of training epochs"})
    max_steps: Optional[int] = field(default=1e5, metadata={"help": "the number of training steps"})
    # lora
    lora_r: Optional[int] = field(default=128, metadata={"help": "the r parameter of the LoRA adapters"})
    lora_alpha: Optional[int] = field(default=128, metadata={"help": "the alpha parameter of the LoRA adapters"})
    lora_dropout: Optional[float] = field(default=0.05, metadata={"help": "the dropout rate of the LoRA adapters"})

    # logging -------------------------------------------------------------------------------------------------------------------
    log_with: Optional[str] = field(default="wandb", metadata={"help": "use 'wandb' to log with wandb"})
    logging_steps: Optional[int] = field(default=1, metadata={"help": "the number of logging steps"})
    wandb_project: Optional[str] = field(default="DPO-Creativity", metadata={"help": "The name of the wandb project"})

    # fairly fixed things -------------------------------------------------------------------------------------------------------
    save_total_limit: Optional[int] = field(default=0, metadata={"help": "Limits total number of checkpoints."})

    # custom arguments
    seed: Optional[int] = field(default=0, metadata={"help": "fixing seed value for reproducibility"})
    subsample_data: Optional[int] = field(default=None, metadata={"help": "the number of samples to subsample"})
    save_final_model: Optional[bool] = field(default=False, metadata={"help": "Save model after training is complete."})
    pad_to_multiple_of: Optional[int] = field(default=8, metadata={"help": "the number of workers"})


def main():
    # args
    parser = HfArgumentParser(ScriptArguments)
    script_args = parser.parse_args_into_dataclasses()[0]

    # load models/policies
    policy, tokenizer = model_utils.load_model(model_name_or_path=script_args.model_name_or_path)

    # PEFT config for training
    peft_config = LoraConfig(
        r=script_args.lora_r, lora_alpha=script_args.lora_alpha,
        lora_dropout=script_args.lora_dropout,
        target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM,
    )

    # read data
    with open(script_args.dataset_name, "r") as f:
        data = json.load(f)
    if script_args.subsample_data is not None:
        for k_, v_ in data.items():
            # take first "subsample_data" samples
            data[k_] = v_[:script_args.subsample_data]

    # convert to dataset
    dataset = {"prompt": [], "chosen": [], "rejected": []}
    for idx in range(len(data["chosen"])):
        msg = [
            {"role": "system", "content": data["system_prompt"][idx]},
            {"role": "user", "content": data["user_prompt"][idx]},
        ]
        # add the generation prompt for the input prompt and keep the response clean (just chosen/resjected)
        prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        dataset["prompt"].append(prompt)
        dataset["chosen"].append(data["chosen"][idx])
        dataset["rejected"].append(data["rejected"][idx])
    train_dataset = Dataset.from_dict(dataset)

    # adjust the max steps
    script_args.gradient_accumulation_steps = script_args.global_batch_size // script_args.per_device_train_batch_size
    script_args.max_steps = min(script_args.max_steps, len(train_dataset) // script_args.gradient_accumulation_steps)
    script_args.num_warmup_steps = max(50, script_args.max_steps // 20)

    # start the wandb run
    wandb.init(project=script_args.wandb_project, config=script_args)
    run_name = wandb.run.name
    script_args.save_path = os.path.join(script_args.save_path, run_name)
    os.makedirs(script_args.save_path, exist_ok=True)

    # training args
    training_args = DPOConfig(
        # DPO specific
        loss_type=script_args.loss_type,
        beta=script_args.beta,

        # training
        do_train=True,
        learning_rate=script_args.learning_rate,
        num_train_epochs=script_args.num_train_epochs,
        max_steps=script_args.max_steps,
        lr_scheduler_type="cosine",
        warmup_ratio=script_args.lr_warmup_ratio,
        weight_decay=script_args.weight_decay,

        # evaluation
        do_eval=False,

        # batch size
        per_device_train_batch_size=script_args.per_device_train_batch_size,
        gradient_accumulation_steps=script_args.gradient_accumulation_steps,

        # model/results saving
        save_strategy="steps",
        save_total_limit=script_args.save_total_limit,
        output_dir=script_args.save_path,

        # logging
        report_to=script_args.log_with,
        logging_steps=script_args.logging_steps,

        # misc
        seed=script_args.seed,
    )

    # Initialize the DPO trainer
    trainer = DPOTrainer(
        model=policy,
        ref_model=None,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=tokenizer,
        peft_config=peft_config,
        args=training_args,
    )

    # Log the training arguments
    data_utils.log_rank_0(f"Model name: {script_args.model_name_or_path}")
    data_utils.log_rank_0(f"Dataset name: {script_args.dataset_name}")
    data_utils.log_rank_0(f"Train data size: {len(train_dataset)}")
    data_utils.log_rank_0(f"Global batch size: {script_args.global_batch_size}")
    data_utils.log_rank_0(f"Per device batch size: {script_args.per_device_train_batch_size}")
    data_utils.log_rank_0(f"Learning rate: {script_args.learning_rate}")
    data_utils.log_rank_0(f"Beta: {script_args.beta}")
    trainer.train()

    if training_args.eval_strategy != "no":
        # @TODO: we can patch in our eval
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # Save and push to hub
    trainer.save_model(os.path.join(training_args.output_dir, "checkpoint-final"))


if __name__ == "__main__":
    main()