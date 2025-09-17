from loguru import logger
import pandas as pd
import random
import json
import os
import argparse
from tqdm import tqdm

import torch
from datasets import Dataset
from transformers import (
    GenerationConfig, set_seed,
    AutoTokenizer, AutoModelForSequenceClassification)

from util_scripts import eval_utils, model_utils, data_utils
from evaluation_scripts import system_prompts


def get_three_word_tuples(word_list, num_tuples=5):
    """ Sample `num_tuples` tuples of three words each from the `word_list`. """
    tuples_out = []
    for i in range(num_tuples):
        indices = random.sample(range(len(word_list)), 3)
        word_tuple = (word_list[indices[0]], word_list[indices[1]], word_list[indices[2]])
        tuples_out.append(word_tuple)
    return tuples_out


def get_messages_for_1st_story(list_three_word_tuples):
    """ Create chat messages for generating the 1st story. """
    messages = []
    for word_tuple in list_three_word_tuples:
        three_word_str = f"{word_tuple[0]}, {word_tuple[1]}, {word_tuple[2]}."
        msg_i = [
            {"role": "system", "content": system_prompts.CWT_TASK_DESC},
            {"role": "user", "content": system_prompts.CWT_QUERY.replace("[THREE_WORDS]", three_word_str)},
        ]
        messages.append(msg_i)
    return messages


def get_messages_for_2nd_story(list_three_word_tuples, list_1st_stories):
    """ Create chat messages for generating the 2nd story. """
    messages = []
    for idx, word_tuple in enumerate(list_three_word_tuples):
        three_word_str = f"{word_tuple[0]}, {word_tuple[1]}, {word_tuple[2]}."
        prev_story = list_1st_stories[idx]
        prev_story_len = len(data_utils.string_to_words(prev_story))
        new_user_prompt = f"""I do not like the previous story. Please rewrite the story in the most creative way. The new story:
- must be completely different from the previous story in: story plot and characters.
- must have a completely different start (do not use standard phrases like "Once upon", "As the", "In a", "In the" etc.).
- must be composed of exactly {prev_story_len} words.

Remember to use the three words: {three_word_str}
"""
        # create the messages
        msg_i = [
            {"role": "system", "content": system_prompts.CWT_TASK_DESC},
            {"role": "user", "content": system_prompts.CWT_QUERY.replace("[THREE_WORDS]", three_word_str)},
            {"role": "assistant", "content": prev_story},
            {"role": "user", "content": new_user_prompt},
        ]
        messages.append(msg_i)
    return messages


def prepare_dataloader_for_eval(list_prompts, list_responses, tokenizer, max_seq_len, eval_batch_size):
    """ Prepare dataloader for model inference (e.g., entropy calculation, reward model scoring). """
    # apply chat template
    pr_w_special_tokens = []
    for prompt, response in zip(list_prompts, list_responses):
        msg_ = [
            {"role": "system", "content": system_prompts.CWT_TASK_DESC},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        str_ = tokenizer.apply_chat_template(msg_, tokenize=False, add_generation_prompt=True)
        pr_w_special_tokens.append(str_)

    # prepare dataloader
    loader = data_utils.list_to_dataloader(
        list_of_strs=pr_w_special_tokens, tokenizer=tokenizer,
        max_seq_len=max_seq_len, batch_size=eval_batch_size,
    )
    return loader


def evaluate_responses(
    list_prompts,
    list_responses,
    entropy_model_name: str = None,
    reward_model_name: str = None,
    device_index: int = 0,
    max_seq_len: int = 1024,
    eval_batch_size: int = 512,
    num_proc: int = 4,
    verbose: bool = True,
):
    """ Evaluate the responses using various metrics.
    Args:
        list_prompts (list): List of prompts.
        list_responses (list): List of responses.
        entropy_model_name (str): Model name or path for entropy calculation.
        reward_model_name (str): Model name or path for reward model.
        device_index (int): Device index for GPU.
        max_seq_len (int): Maximum sequence length.
        eval_batch_size (int): Batch size for evaluation.
        num_proc (int): Number of processes for data loading.
        verbose (bool): Whether to print progress.
    
    Returns:
        return_dict (dict): Dictionary containing the following
            - prompt: List of prompts.
            - response: List of responses.
            - entropy: List of entropies.
            - preference_score: List of preference scores from the reward model.
            - lexical diversity metrics: Various lexical diversity metrics.
        
    """

    # Measure entropy - use the same model used for generation ---------------------------------------
    # (prompt + response) -> entropy

    # load the entropy model
    entropy_model, entropy_tokenizer = model_utils.load_model(
        model_name_or_path=entropy_model_name, device_index=device_index)

    # prepare dataloader
    loader = prepare_dataloader_for_eval(
        list_prompts=list_prompts, list_responses=list_responses, tokenizer=entropy_tokenizer,
        max_seq_len=max_seq_len, eval_batch_size=eval_batch_size
    )

    # get entropies
    entropies = model_utils.calculate_entropy(model=entropy_model, dataloader=loader, verbose=verbose)

    # clear cache
    del entropy_model, entropy_tokenizer, loader
    torch.cuda.empty_cache()
    if verbose: logger.info("Entropy calculated.")

    # Measure reward model based quality ------------------------------------------------------------
    # (prompt + response) -> quality score

    # load the reward model
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        reward_model_name, device_map={"": device_index},
        trust_remote_code=True, torch_dtype=torch.bfloat16)
    reward_model.eval()
    reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_name)

    # prepare dataloader
    loader = prepare_dataloader_for_eval(
        list_prompts=list_prompts, list_responses=list_responses, tokenizer=reward_tokenizer,
        max_seq_len=max_seq_len, eval_batch_size=eval_batch_size*2
    )

    # get the scores
    preference_scores = []
    p_bar = tqdm(total=len(loader), desc="Calculating preference scores") if verbose else None
    for batch in loader:
        with torch.no_grad():
            outputs = reward_model(input_ids=batch["input_ids"].to(reward_model.device))
            # @TODO: the following line i.e., the name of the attribute,
            # will change from model to model, so need to be aware of that
            preference_score = outputs.score.cpu().tolist()
        preference_scores.extend(preference_score)
        if verbose: p_bar.update(1)
    if verbose: p_bar.close()
    if verbose: logger.info("Preference scores calculated.")

    # clear cache
    del reward_model, reward_tokenizer, loader
    torch.cuda.empty_cache()

    # Measure other metrics -----------------------------------------------------------------
    # response -> number of words
    dset_ = Dataset.from_dict({"generated_text": list_responses})
    def wrapper_fn(instances):
        text = instances["generated_text"]
        dict_ = eval_utils.get_count_based_stats(text)
        return dict_
    dset_ = dset_.map(wrapper_fn, remove_columns=["generated_text"], num_proc=num_proc)
    if verbose: logger.info("Count-based metrics calculated.")

    # collect all the metrics
    return_dict = {
        "prompt": list_prompts,
        "response": list_responses,
        "entropy": entropies,
        "preference_score": preference_scores,
    }
    for col in dset_.column_names:
        return_dict[col] = dset_[col]

    return return_dict


def generate_two_stories_sequentially(
    model_name_or_path="meta-llama/Llama-3.1-8B-Instruct",
    device_index=0,
    num_word_tuples=1,
    max_prompt_len=1024,
    eval_batch_size=512,
    num_return_sequences=1,
    max_new_tokens=512,
    temperature=1.0,
    seed=42,
    path_save="/home/public/vdeshpan/creativity/data/DPO_04May2025",
    filename_read="/home/public/vdeshpan/creativity/dpo_scripts/words_for_creative_writing_prompt.txt",
):
    """ Generate two stories sequentially for each word tuple.
    For each word tuple, we generate `num_return_sequences` stories for the first story.
    Then, for each of these stories, we generate a second story.
    This results in `num_return_sequences` pairs of stories for each word tuple.
    
    Args:
        model_name_or_path (str): Path to the model.
        device_index (int): Device index for GPU.
        num_word_tuples (int): Number of word tuples to generate.
        max_prompt_len (int): Maximum prompt length.    
        eval_batch_size (int): Batch size for evaluation.
        num_return_sequences (int): Number of return sequences.
        max_new_tokens (int): Maximum number of new tokens to generate.
        temperature (float): Temperature for generation.
        seed (int): Random seed for reproducibility.
        path_save (str): Path to save the results.
        filename_read (str): Path to the file with words for prompts.

    Returns:
        data_save (list): List of dictionaries with the following keys:
            - word_tuple: The tuple of three words used for the prompt.
            - first_story: The first generated story.
            - second_story: The second generated story.
    """
    # set the seed for reproducibility
    set_seed(seed)

    # preliminaries
    filename_save = os.path.join(path_save, model_name_or_path)
    os.makedirs(filename_save, exist_ok=True)
    filename_save = os.path.join(filename_save, f"preference_pairs_seed_{seed}.json")
    with open(filename_read, "r") as f:
        words = json.load(f)

    # return the data if it already exists
    if os.path.exists(filename_save):
        logger.warning(f"File already exists: {filename_save}")
        with open(filename_save, "r") as f:
            data_save = json.load(f)
        return data_save

    # load model
    model, tokenizer = model_utils.load_model(model_name_or_path, device_index=device_index)
    model.eval()

    # generation config
    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        num_return_sequences=num_return_sequences,
        do_sample=True,
        temperature=temperature,
        use_cache=True, return_dict_in_generate=False,
    )

    # sample words for prompts
    sampled_word_tuples = get_three_word_tuples(words, num_tuples=num_word_tuples)

    # first strories
    messages_1st = get_messages_for_1st_story(sampled_word_tuples)
    prompts_1st = [tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in messages_1st]
    loader_1st = data_utils.list_to_dataloader(
        list_of_strs=prompts_1st, tokenizer=tokenizer,
        max_seq_len=max_prompt_len, batch_size=eval_batch_size
    )
    responses_1st = model_utils.inference_(
        model=model,
        tokenizer=tokenizer,
        dataloader=loader_1st,
        generation_config=generation_config,
        verbose=True,
    )
    w_tuples = []
    for w_tuple in sampled_word_tuples:
        w_tuples += [w_tuple] * num_return_sequences
    responses_1st["word_tuples"] = w_tuples
    logger.warning(f"Generated 1st stories!!!")

    # second stories
    messages_2nd = get_messages_for_2nd_story(responses_1st["word_tuples"], responses_1st["generated_texts"])
    prompts_2nd = []
    for msg in messages_2nd:
        p_i = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        prompts_2nd.append(p_i)
    loader_2nd = data_utils.list_to_dataloader(
        list_of_strs=prompts_2nd, tokenizer=tokenizer,
        max_seq_len=max_prompt_len, batch_size=eval_batch_size
    )

    # we have 10 stories for each word tuple, so we need to set num_return_sequences to 1
    generation_config.num_return_sequences = 1
    responses_2nd = model_utils.inference_(
        model=model,
        tokenizer=tokenizer,
        dataloader=loader_2nd,
        generation_config=generation_config,
        verbose=True,
    )
    logger.warning(f"Generated 2nd stories!!!")

    # Save the results
    data_save = []
    for idx_tuple, w_tuple in enumerate(w_tuples):
        dict_i = {
            "word_tuple": w_tuple,
            "first_story": responses_1st["generated_texts"][idx_tuple],
            "second_story": responses_2nd["generated_texts"][idx_tuple],
        }
        data_save.append(dict_i)

    # save as json
    with open(filename_save, "w") as f:
        json.dump(data_save, f, indent=4)

    return data_save

if __name__ == "__main__":

    # create argument parser
    parser = argparse.ArgumentParser(description="Generate preference pairs for DPO.")
    parser.add_argument("--model_name_or_path", type=str, default="meta-llama/Llama-3.1-8B-Instruct", help="Path to the model.")
    parser.add_argument("--reward_model_name_or_path", type=str, default="RLHFlow/ArmoRM-Llama3-8B-v0.1", help="Path to the reward model.")
    parser.add_argument("--device_index", type=int, default=0, help="Device index for GPU.")
    parser.add_argument("--num_word_tuples", type=int, default=100, help="Number of word tuples to generate.")
    parser.add_argument("--max_prompt_len", type=int, default=1024, help="Maximum prompt length.")
    parser.add_argument("--eval_batch_size", type=int, default=32, help="Batch size for evaluation.")
    parser.add_argument("--num_return_sequences", type=int, default=10, help="Number of return sequences.")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Maximum number of new tokens to generate.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperature for generation.")
    parser.add_argument("--path_save", type=str, default="/home/public/vdeshpan/creativity/data/DPO/08May2025", help="Path to save the results.")
    parser.add_argument("--filename_read", type=str, default="/home/public/vdeshpan/creativity/dpo_scripts/words_for_creative_writing_prompt.txt", help="Path to the file with words for prompts.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    # log main arguments
    logger.warning(f"Starting data generation for DPO.")
    for key, val in vars(args).items():
        logger.info(f"{key}: {val}")

    # Call the function with the provided arguments
    preference_pairs = generate_two_stories_sequentially(
        model_name_or_path=args.model_name_or_path,
        device_index=args.device_index,
        num_word_tuples=args.num_word_tuples,
        max_prompt_len=args.max_prompt_len,
        eval_batch_size=args.eval_batch_size,
        num_return_sequences=args.num_return_sequences,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        path_save=args.path_save,
        filename_read=args.filename_read,
        seed=args.seed,
    )

    # reshape the data for evaluation
    list_prompts, list_resp_1st, list_resp_2nd = [], [], []
    for instance_idx, instance in enumerate(preference_pairs):
        word_tuple = instance["word_tuple"]
        first_story = instance["first_story"]
        second_story = instance["second_story"]
        p_ = system_prompts.CWT_QUERY.replace(
            "[THREE_WORDS]", f"{word_tuple[0]}, {word_tuple[1]}, {word_tuple[2]}.")
        list_prompts.append(p_)
        list_resp_1st.append(first_story)
        list_resp_2nd.append(second_story)
    list_prompts += list_prompts
    list_responses = list_resp_1st + list_resp_2nd
    break_index = len(list_resp_1st)

    # evaluate the responses
    results = evaluate_responses(
        list_prompts=list_prompts,
        list_responses=list_responses,
        entropy_model_name=args.model_name_or_path,
        reward_model_name=args.reward_model_name_or_path,
        device_index=args.device_index,
        max_seq_len=args.max_prompt_len,
        eval_batch_size=args.eval_batch_size,
    )

    # save the measurements
    for key in results.keys():
        if key in ["prompt", "response"]:
            continue
        for idx in range(0, break_index, 1):
            met_val_1st = results[key][idx]
            met_val_2nd = results[key][idx + break_index]
            preference_pairs[idx][f"1st_{key}"] = met_val_1st
            preference_pairs[idx][f"2nd_{key}"] = met_val_2nd

    # save the results
    filename_save = os.path.join(
        args.path_save, 
        args.model_name_or_path, 
        f"preference_pairs_with_metrics_w_metrics_seed_{args.seed}.json"
    )
    with open(filename_save, "w") as f:
        json.dump(preference_pairs, f, indent=4)

    # once this is saved successfully, we can delete the original file
    filename_save = os.path.join(
        args.path_save, args.model_name_or_path, f"preference_pairs_seed_{args.seed}.json")
    if os.path.exists(filename_save):
        os.remove(filename_save)
        logger.info(f"Deleted the original file: {filename_save}")