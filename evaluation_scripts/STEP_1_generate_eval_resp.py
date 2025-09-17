import pandas as pd
import os
import json
from tqdm import tqdm
import argparse
import ipdb

from transformers import (GenerationConfig, set_seed)

from evaluation_scripts import system_prompts
from util_scripts import model_utils, data_utils

# some variables
os.environ["TOKENIZERS_PARALLELISM"] = "false"
TASK_2_MAX_NEW_TOKENS = {
    "RAT": 8, # one word generation
    "CDAT": 32, # five words generation
    "DAT": 64, # 10 words generation + 3 special tokens per word
    "PGT": 64, # 14 special tokens + 6 words generation
    "CWT": 512, # 5 sentences ~ 75-150 words
    "AUT": 512, # 10-15 sentences ~ 150-250 words
}
TASK_2_SEEDS = {
    "RAT": [0],
    "CDAT": [0],
    "DAT": [i for i in range(0, 100)],
    "PGT": [i for i in range(0, 100)],
    "CWT": [i for i in range(0, 10)],
    "AUT": [i for i in range(0, 10)],
}
TASK_GROUPS = [
    ["RAT", "CDAT"],
    ["DAT", "PGT"],
    ["CWT", "AUT"],
]


def generate_responses_for_evaluation(
    generator_model_name_or_path:str=None,
    generator_model=None,
    tokenizer=None,
    device_index:int=None,
    eval_batch_size:int=512,
    save_outputs:bool=True,
    save_filename:str="responses_for_eval.json",

    # mostly fixed
    seed:int=0,
    max_prompt_len:int=512,
    num_return_sequences:int=1,
    do_sample:bool=True,
    temperature:float=1.0,
    top_k:int=None,
    top_p:float=None,
    num_beams:int=1,
):
    """
    Generate responses for evaluation using the specified model.
    Args:
        generator_model_name_or_path (str): Path to the generator model.
        generator_model: Pre-loaded generator model (optional).
        tokenizer: Pre-loaded tokenizer (optional).
        device_index (int): Device index to use.
        eval_batch_size (int): Batch size for evaluation.
        save_outputs (bool): Whether to save the generated responses.
        save_filename (str): Filename to save the generated responses.
        seed (int): Random seed for reproducibility.
        max_prompt_len (int): Maximum length of the input prompt.
        num_return_sequences (int): Number of sequences to return per prompt.
        do_sample (bool): Whether to use sampling for generation.
        temperature (float): Temperature for sampling.
        top_k (int): Top-k sampling parameter.
        top_p (float): Top-p (nucleus) sampling parameter.
        num_beams (int): Number of beams for beam search.
    Returns:
        dict: A dictionary containing the generated responses and related information.
    """

    # load the model
    if (generator_model is None) or (tokenizer is None):
        if "checkpoint" in generator_model_name_or_path.lower():
            generator_model, tokenizer = model_utils.load_model_with_lora(
                model_name_or_path=generator_model_name_or_path,
                device_index=device_index,
            )
        else:
            generator_model, tokenizer = model_utils.load_model(
                model_name_or_path=generator_model_name_or_path,
                device_index=device_index,
            )
    generator_model.eval()

    # load the prompts for generating text
    prompts = system_prompts.prepare_evaluation_prompts(tokennizer=tokenizer)
    prompts_df = pd.DataFrame(prompts)

    # common generation config
    generation_config = GenerationConfig(
        max_new_tokens=512,
        pad_token_id=tokenizer.pad_token_id,
        num_return_sequences=num_return_sequences,
        do_sample=do_sample, temperature=temperature,
        top_k=top_k, top_p=top_p, num_beams=num_beams,
        use_cache=True, return_dict_in_generate=False,
    )

    # we conduct the inference as follows
    # inference-1: (RAT, C-DAT): max_new_tokens=32
    # inference-2: (DAT, Persona Generation): max_new_tokens=64
    # inference-3: (CWT, AUT): max_new_tokens=512
    all_generations = {k: [] for k in prompts.keys()}
    for add_k in ["generated_texts", "input_lens", "generation_lens"]:
        all_generations[add_k] = []

    # inference-rounds
    total_runs = 0
    for task_group in TASK_GROUPS:
        total_runs += len(TASK_2_SEEDS[task_group[-1]])
    p_bar = tqdm(total=total_runs, desc="Generating Responses...")
    #for task in prompts_df["tasks"].unique():
    for task_group in TASK_GROUPS:
        df_i = prompts_df[prompts_df["tasks"].isin(task_group)]#== task]
        indices = df_i.index
        list_prompts = df_i["inputs"].tolist()
        loader_ = data_utils.list_to_dataloader(
            list_of_strs=list_prompts, tokenizer=tokenizer,
            max_seq_len=max_prompt_len, batch_size=eval_batch_size)

        # change the generation config
        max_new_tokens = TASK_2_MAX_NEW_TOKENS[task_group[-1]]
        generation_config.max_new_tokens = max_new_tokens

        # generate the text
        #for seed in TASK_2_SEEDS[task]:
        for seed in TASK_2_SEEDS[task_group[-1]]:
            set_seed(seed)
            list_responses = model_utils.inference_(
                model=generator_model,
                tokenizer=tokenizer,
                dataloader=loader_,
                generation_config=generation_config,
                skip_special_tokens=False,
                verbose=False,
                seed=seed,
            )

            # save the generations
            for k_ in prompts.keys():
                v_ = [prompts[k_][i] for i in indices]
                all_generations[k_].extend(v_)
            for add_k in ["generated_texts", "input_lens", "generation_lens"]:
                all_generations[add_k].extend(list_responses[add_k])
            p_bar.update(1)
    p_bar.close()

    # save the generations
    if save_outputs:
        save_dir = os.path.dirname(save_filename)
        os.makedirs(save_dir, exist_ok=True)
        if "messages" in all_generations: all_generations.pop("messages")
        with open(save_filename, "w") as f:
            json.dump(all_generations, f, indent=4)

    return all_generations


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--model_name_or_path", type=str, default="", help="Path to the generator model.")
    args.add_argument("--device_index", type=int, default=0, help="Device index to use.")
    args.add_argument("--eval_batch_size", type=int, default=768, help="Batch size for evaluation.")
    args.add_argument("--save_filename", type=str, default=None, help="Filename to save the generated responses.")
    args = args.parse_args()

    # check if the generation exists
    save_filename = os.path.join(args.model_name_or_path, "responses_for_eval.json") if args.save_filename is None else args.save_filename
    if os.path.exists(save_filename):
        data_utils.log_rank_0(f"File {save_filename} already exists. Skipping generation.")
        exit(0)

    # generate
    _ = generate_responses_for_evaluation(
        generator_model_name_or_path=args.model_name_or_path,
        device_index=args.device_index,
        eval_batch_size=args.eval_batch_size,
        save_outputs=True,
        save_filename=save_filename,
    )