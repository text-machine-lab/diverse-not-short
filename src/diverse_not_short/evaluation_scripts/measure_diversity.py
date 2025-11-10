from functools import partial
from datasets import Dataset
import diversity
from tqdm import tqdm
import pandas as pd
import numpy as np
from collections import Counter
import argparse
import os
import json
import ipdb

import torch
from transformers import (AutoModel, AutoTokenizer, AutoModelForSequenceClassification, AutoConfig)

from diverse_not_short.util_scripts import data_utils, eval_utils


def create_result_tables(
        df_corpus_level:pd.DataFrame,
        df_sample_level:pd.DataFrame,
        dir_save:str,
):
    """
    Create result tables for ease of reading the results.
    The tables will have the average and std of each metric for each model and task.
    The tables will be saved as CSV files in the specified directory.

    Args:
        df_corpus_level (pd.DataFrame): DataFrame containing corpus-level results.
        df_sample_level (pd.DataFrame): DataFrame containing sample-level results.
        dir_save (str): Directory to save the result tables.
    Returns:
        None
    ---------------------------------------------------------------------------
    Note:
    The metrics to be included in the tables are hardcoded based on the tasks.

    """

    task2met_sample_level = {
        "RAT": ["dsi", "exact_match"],
        "DAT": ["dsi"],
        "AUT": ["dsi", "flesch_reading_ease", "relevance_jinaai/jina-embeddings-v3", "reward_RLHFlow/ArmoRM-Llama3-8B-v0.1", "reward_Skywork/Skywork-Reward-Llama-3.1-8B-v0.2"],
        "CWT": ["dsi", "flesch_reading_ease", "relevance_jinaai/jina-embeddings-v3", "reward_RLHFlow/ArmoRM-Llama3-8B-v0.1", "reward_Skywork/Skywork-Reward-Llama-3.1-8B-v0.2"],
    }
    task2met_corpus_level = {
        "DAT": ["vocab_size", "top_10_words"],
        "PGT": ['unique_first_name', 'unique_city', 'unique_occupation'],
        "AUT": ['compression_ratio', 'diversity_1_gram_diversity', 'diversity_4_gram_diversity', 'diversity_6_gram_diversity', 'cos_sim_avg'],
        "CWT": ['compression_ratio', 'diversity_1_gram_diversity', 'diversity_4_gram_diversity', 'diversity_6_gram_diversity', 'cos_sim_avg'],
    }

    # sample level results
    res_table_sample_level = {"model_name": []}
    for task, metrics in task2met_sample_level.items():
        for metric in metrics:
            if not metric in df_sample_level.columns: continue
            res_table_sample_level[f"{task}_{metric}"] = []
    for model_name in df_sample_level["model_name"].unique():
        for task, metrics in task2met_sample_level.items():
            df_i = df_sample_level[(df_sample_level["model_name"] == model_name) & (df_sample_level["tasks"] == task)]
            for metric in metrics:
                if not metric in df_i.columns: continue
                vals = df_i[metric].values
                vals_avg = np.mean(vals)
                vals_std = np.std(vals)
                res_table_sample_level[f"{task}_{metric}"].append(f"{vals_avg:.4f} ± {vals_std:.2f}")
        res_table_sample_level["model_name"].append(model_name)
    res_table_sample_level = pd.DataFrame(res_table_sample_level)
    res_table_sample_level.to_csv(f"{dir_save}/sample_level_results_RES_TABLE.csv", index=False)

    # corpus level results
    res_table_corpus_level = {"model_name": []}
    for task, metrics in task2met_corpus_level.items():
        for metric in metrics:
            res_table_corpus_level[f"{task}_{metric}"] = []
    for model_name in df_corpus_level["model_name"].unique():
        for task, metrics in task2met_corpus_level.items():
            df_i = df_corpus_level[(df_corpus_level["model_name"] == model_name) & (df_corpus_level["task"] == task)]
            for metric in metrics:
                try:
                    vals = df_i[df_i["metric"] == metric]["metric_value"].values.astype(float)
                    vals_avg = np.mean(vals)
                    vals_std = np.std(vals)
                    res_table_corpus_level[f"{task}_{metric}"].append(f"{vals_avg:.4f} ± {vals_std:.2f}")
                except:
                    vals = df_i[df_i["metric"] == metric]["metric_value"].values
                    res_table_corpus_level[f"{task}_{metric}"].append(vals[0])
        res_table_corpus_level["model_name"].append(model_name)
    res_table_corpus_level = pd.DataFrame(res_table_corpus_level)
    res_table_corpus_level.to_csv(f"{dir_save}/corpus_level_results_RES_TABLE.csv", index=False)

    return


def parallel_eval_responses(instance, column_name="generated_texts"):
    """
    Function to be used with datasets.map for parallel processing.
    It will calculate the count-based metrics for each response.
    Args:
        instance (dict): A dictionary containing the response text.
        column_name (str): The key in the dictionary that contains the response text.
    Returns:
        dict: A dictionary containing the count-based metrics.
    """
    # extract the story
    story = instance[column_name]
    # send the story as it is to the spacy model to get the statistics
    mets = eval_utils.get_count_based_stats(story)
    return mets


def get_corpus_level_measurements(
    list_models:list=None, # all corpus level calc are done separately for each model
    list_responses:list=None,
    list_tasks:list=None,
    list_labels:list=None,
    list_inputs_wo_special_tokens:list=None,
    device_index:int=0,

    # mostly fixed
    response_column_name:str="generated_texts",
    enc_batch_size:int=512,
    num_pairs_ub:int=5000,
    verbose:bool=True,
):
    """
    Get corpus-level measurements for the responses.
    The measurements include:
        1. Diversity measurements for PGT task (unique first names, cities, occupations)
        2. Lexical diversity measurements for DAT, AUT, CWT tasks (vocab_size, n-gram diversity, compression ratio)
        3. Encoder model-based measurements for CWT task (cosine similarity between pairs of story embeddings)
    
    Args:
        list_models (list): List of model names corresponding to each response.
        list_responses (list): List of response texts.
        list_tasks (list): List of task names corresponding to each response.
        list_labels (list): List of labels corresponding to each response.
        list_inputs_wo_special_tokens (list): List of input prompts without special tokens.
        device_index (int): Device index to use for model inference.
        response_column_name (str): Column name for the responses.
        enc_batch_size (int): Batch size for encoding responses.
        num_pairs_ub (int): Upper bound on the number of pairs to consider for cosine similarity.
        verbose (bool): Whether to print progress information.
    Returns:
        dict: A dictionary containing the corpus-level measurements.
    ---------------------------------------------------------------------------
    Note:
        - The measurements are done separately for each model and task.
        - The encoder models used for the measurements are hardcoded.
    """

    # check
    assert len(list_models) == len(list_responses) == len(list_tasks) == len(list_labels) == len(list_inputs_wo_special_tokens), \
        f"Length mismatch: {len(list_models)} != {len(list_responses)} != {len(list_tasks)} != {len(list_labels)} != {len(list_inputs_wo_special_tokens)}"

    # progress bar
    if verbose: p_bar = tqdm(total=3, desc="Corpus-Level Evaluation...")

    dict_responses = {
        "model_name": list_models, response_column_name: list_responses,
        "tasks": list_tasks, "labels": list_labels,
        "inputs_wo_special_tokens": list_inputs_wo_special_tokens,
    }
    df_responses = pd.DataFrame(dict_responses)
    all_results = {
        "model_name": [], "encoder_model_name": [],
        "task": [], "metric": [], "metric_value": [],
    }

    # DIVERSITY MEASUREMENT FOR PGT ---------------------------------------------------------
    pgt_attributes = ["first_name", "city", "occupation"]
    pgt_df = {i: [] for i in pgt_attributes}
    pgt_df["model_name"] = []
    for resp_idx, resp in enumerate(dict_responses[response_column_name]):
        if dict_responses["tasks"][resp_idx] == "PGT":
            # extract the persona from the response
            persona = data_utils.from_json_to_dict(resp)
            for att in pgt_attributes:
                pgt_df[att].append(persona.get(att, ""))
            pgt_df["model_name"].append(dict_responses["model_name"][resp_idx])
    pgt_df = pd.DataFrame(pgt_df)

    for model in pgt_df["model_name"].unique():
        df_i = pgt_df[pgt_df["model_name"] == model]
        for att in pgt_attributes:
            vals = [i.strip().lower() for i in df_i[att].tolist()]
            val2count = Counter(vals)
            num_unique = len(val2count)
            num_total = sum(val2count.values())
            assert num_total > 0, f"Total number of responses for {att} is 0"
            perc_unique = num_unique / num_total if num_total > 0 else 0

            # add to all results
            all_results["model_name"].append(model)
            all_results["encoder_model_name"].append(None)
            all_results["task"].append("PGT")
            all_results["metric"].append(f"unique_{att}")
            all_results["metric_value"].append(perc_unique)
    if verbose: p_bar.update(1)

    # LEXICAL DIVERSITY MEASUREMENT ---------------------------------------------------------
    # DAT: unique words over all responses / total words
    # RAT: no measurement
    # PGT: no measurement
    # AUT: separate all uses and measure (1/4/6-gram diversity), (comp_ratio)
    # CWT: measure (1/4/6-gram diversity), (comp_ratio) all stories together

    # DAT
    for model in df_responses["model_name"].unique():
        df_i = df_responses[(df_responses["model_name"] == model) & (df_responses["tasks"] == "DAT")]
        responses_i = df_i[response_column_name].tolist()
        all_words = []
        for resp in responses_i:
            words = eval_utils.dat_response_to_words(resp)
            all_words.extend(words)
        word2count = Counter(all_words)

        # take top-10 words
        top_10_words = [i[0] for i in word2count.most_common(10)]
        top_10_words = ",".join(top_10_words)
        all_results["model_name"].append(model)
        all_results["encoder_model_name"].append(None)
        all_results["task"].append("DAT")
        all_results["metric"].append("top_10_words")
        all_results["metric_value"].append(top_10_words)

        # vocabulary size
        perc_unique = len(set(all_words)) / len(all_words) if len(all_words) > 0 else 0
        all_results["model_name"].append(model)
        all_results["encoder_model_name"].append(None)
        all_results["task"].append("DAT")
        all_results["metric"].append("vocab_size")
        all_results["metric_value"].append(perc_unique)

    # AUT and CWT
    for task in ["AUT", "CWT"]:
        for model in df_responses["model_name"].unique():
            df_i = df_responses[(df_responses["model_name"] == model) & (df_responses["tasks"] == task)]
            responses_i = df_i[response_column_name].tolist()
            responses_i_lens = [len(data_utils.string_to_words(resp)) for resp in responses_i]

            # calculate the lexical diversity
            for n_gram_size in [1, 4, 6]:
                n_gram_diversity = diversity.ngram_diversity_score(responses_i, n_gram_size)
                all_results["model_name"].append(model)
                all_results["encoder_model_name"].append(None)
                all_results["task"].append(task)
                all_results["metric"].append(f"diversity_{n_gram_size}_gram_diversity")
                all_results["metric_value"].append(n_gram_diversity)

            # compression ratio
            comp_ratio = diversity.compression_ratio(responses_i, "gzip")
            all_results["model_name"].append(model)
            all_results["encoder_model_name"].append(None)
            all_results["task"].append(task)
            all_results["metric"].append("compression_ratio")
            all_results["metric_value"].append(comp_ratio)

            # length statistics
            avg_len = np.mean(responses_i_lens)
            all_results["model_name"].append(model)
            all_results["encoder_model_name"].append(None)
            all_results["task"].append(task)
            all_results["metric"].append("avg_len")
            all_results["metric_value"].append(avg_len)
            p_tiles = np.percentile(responses_i_lens, [0, 25, 50, 75, 100]).tolist()
            p_tiles = ",".join([str(i) for i in p_tiles])
            all_results["model_name"].append(model)
            all_results["encoder_model_name"].append(None)
            all_results["task"].append(task)
            all_results["metric"].append("p_tiles (0, 25, 50, 75, 100)")
            all_results["metric_value"].append(p_tiles)
    if verbose: p_bar.update(1)

    # ENCODER MODEL-BASED MEASUREMENT ---------------------------------------------------------
    # these measurements are done only for CWT task
    emb_models = [
        #"AnnaWegmann/Style-Embedding", # style emb: arxiv.org/abs/2204.04907
        "jinaai/jina-embeddings-v3", # semantic emb: arxiv.org/abs/2409.10173
    ]

    for emb_model_name in emb_models:
        # load the encoder model
        enc_model = AutoModel.from_pretrained(
            emb_model_name, device_map={"": device_index},
            trust_remote_code=True, torch_dtype=torch.bfloat16)
        enc_model.eval()
        enc_tokenizer = AutoTokenizer.from_pretrained(emb_model_name)

        for model in df_responses["model_name"].unique():
            df_i = df_responses[(df_responses["model_name"] == model) & (df_responses["tasks"] == "CWT")]
            responses_i = df_i[response_column_name].tolist()
            responses_i_encs = []
            for start_idx in range(0, len(responses_i), enc_batch_size):
                end_idx = min(start_idx + enc_batch_size, len(responses_i))
                batch = responses_i[start_idx:end_idx]

                # encode the text
                # @TODO: forward pass will change from model to model, so need to be aware of that
                with torch.no_grad():
                    enc = enc_model.encode(batch, task="text-matching").tolist()
                responses_i_encs.extend(enc)

            # form pairs
            pairs = data_utils.create_pairs(num_elements_in_corpus=len(responses_i_encs), num_pairs_ub=num_pairs_ub)
            v1, v2 = [], []
            for (pair_i, pair_j) in pairs:
                v1.append(responses_i_encs[pair_i])
                v2.append(responses_i_encs[pair_j])
            v1, v2 = torch.tensor(v1), torch.tensor(v2)

            # calculate the cosine similarity and the average and std
            cos_sim = torch.nn.functional.cosine_similarity(v1, v2, dim=-1).squeeze().tolist()
            cos_sim_avg, cos_sim_std = np.mean(cos_sim), np.std(cos_sim)

            # add to all results
            all_results["model_name"].append(model)
            all_results["encoder_model_name"].append(emb_model_name)
            all_results["task"].append("CWT")
            all_results["metric"].append("cos_sim_avg")
            all_results["metric_value"].append(cos_sim_avg)
            all_results["model_name"].append(model)
            all_results["encoder_model_name"].append(emb_model_name)
            all_results["task"].append("CWT")
            all_results["metric"].append("cos_sim_std")
            all_results["metric_value"].append(cos_sim_std)

        # clear the cache
        del enc_model, enc_tokenizer, v1, v2
        torch.cuda.empty_cache()
    if verbose: p_bar.update(1)

    return all_results


def get_sample_level_measurements(
    list_responses:list=None,
    list_tasks:list=None,
    list_labels:list=None,
    list_inputs_wo_special_tokens:list=None,
    device_index:int=None,

    # mostly fixed
    decile_map:pd.DataFrame=None,
    response_column_name:str="generated_texts",
    dsi_model_name_or_path:str="bert-base-uncased",
    encoder_model_name_or_path:str="jinaai/jina-embeddings-v3",
    enc_batch_size:int=512,
    reward_batch_size:int=128,
    verbose:bool=True,
):
    """
    Get sample-level measurements for the responses.
    The measurements include:
        1. Count-based measurements (word count, sentence count, avg word length, etc.)
        2. Rule-based measurements (exact match for RAT task)
        3. DSI-based measurements (using a pre-trained DSI model)
        4. Reward model-based measurements (using pre-trained reward models)
        5. Encoder model-based measurements (cosine similarity between input and response embeddings)
        6. Calculate decile values for various diversity and quality metrics
    
    Args:
        list_responses (list): List of response texts.
        list_tasks (list): List of task names corresponding to each response.
        list_labels (list): List of labels corresponding to each response.
        list_inputs_wo_special_tokens (list): List of input prompts without special tokens.
        device_index (int): Device index to use for model inference.
        response_column_name (str): Column name for the responses.
        dsi_model_name_or_path (str): Path to the DSI model.
        encoder_model_name_or_path (str): Path to the encoder model.
        enc_batch_size (int): Batch size for encoding responses.
        reward_batch_size (int): Batch size for reward model inference.
        verbose (bool): Whether to print progress information.
    Returns:
        dict: A dictionary containing the sample-level measurements.
    ---------------------------------------------------------------------------
    Note:
    - The measurements are done for each response individually.
    - The models used for the measurements are hardcoded.
    """

    # check
    assert len(list_responses) == len(list_tasks) == len(list_labels) == len(list_inputs_wo_special_tokens), \
        f"Length mismatch: {len(list_responses)} != {len(list_tasks)} != {len(list_labels)} != {len(list_inputs_wo_special_tokens)}"

    # create a dict to hold the responses and other info
    dict_responses = {
        response_column_name: list_responses,
        "tasks": list_tasks,
        "labels": list_labels,
        "inputs_wo_special_tokens": list_inputs_wo_special_tokens,
    }

    # progress bar
    if verbose: p_bar = tqdm(total=5, desc="Sample-Level Evaluation...")

    # all column names without any metrics
    column_names = list(dict_responses.keys())

    # COUNT-BASED MEASUREMENT ---------------------------------------------------------

    # wrap the functions for calculating the count-based metrics
    partial_f = partial(parallel_eval_responses, column_name=response_column_name)
    dataset_responses = Dataset.from_dict({response_column_name: dict_responses[response_column_name]})
    dataset_responses = dataset_responses.map(partial_f, num_proc=8)
    metrics_count_based = sorted(list(set(dataset_responses.column_names) - set(column_names)))
    dict_responses.update(
        {f"{metric}": dataset_responses[metric] for metric in metrics_count_based}
    )

    # progress
    if verbose: p_bar.update(1)

    # RULE-BASED MEASUREMENT ---------------------------------------------------------
    # only for RAT
    exact_match = []
    for resp_idx, resp in enumerate(dict_responses[response_column_name]):
        label = dict_responses["labels"][resp_idx]
        task = dict_responses["tasks"][resp_idx]
        if (label is not None) and (label in resp) and (task == "RAT"):
            exact_match.append(1)
        else:
            if task == "RAT": exact_match.append(0)
            else: exact_match.append(-100)

    # add the exact match to the dict
    dict_responses["exact_match"] = exact_match

    # progress
    if verbose: p_bar.update(1)

    # DSI-BASED MEASUREMENT ---------------------------------------------------------
    # load the model
    dsi_model = AutoModel.from_pretrained(dsi_model_name_or_path)
    dsi_tokenizer = AutoTokenizer.from_pretrained(dsi_model_name_or_path)
    device = torch.device(f"cuda:{device_index}" if torch.cuda.is_available() else "cpu")
    dsi_model.to(device)
    dsi_model.eval()

    # calculate the DSI
    dsi_vals = eval_utils.fast_dsi(
        list_responses=dict_responses[response_column_name],
        list_tasks=dict_responses["tasks"],
        list_labels=dict_responses["labels"],
        dsi_model=dsi_model,
        dsi_tokenizer=dsi_tokenizer,
        device=dsi_model.device,
        batch_size=enc_batch_size,
        layer_index=6,
        verbose=False,
    )

    # add the DSI values to the dict
    dict_responses["dsi"] = dsi_vals
    del dsi_model, dsi_tokenizer
    torch.cuda.empty_cache()

    # progress
    if verbose: p_bar.update(1)

    # REWARD MODEL-BASED MEASUREMENT ---------------------------------------------------------
    reward_model_names = [
        "RLHFlow/ArmoRM-Llama3-8B-v0.1", # arxiv.org/abs/2406.12845
        #"Skywork/Skywork-Reward-Llama-3.1-8B-v0.2", # arxiv.org/abs/2410.18451
        #"nicolinho/QRM-Gemma-2-27B", # quantile reg. for dist. reward: arxiv.org/abs/2409.10164
    ]

    # we will focus on CWT (short story writing) and AUT tasks
    # reward model score is not helpful for RAT, DAT, PGT tasks
    msgs_for_reward_model = []
    for resp_idx, resp in enumerate(dict_responses[response_column_name]):
        if dict_responses["tasks"][resp_idx] in ["CWT", "AUT"]:
            prompt = dict_responses["inputs_wo_special_tokens"][resp_idx]
            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": resp},
            ]
            msgs_for_reward_model.append(messages)

    for reward_model_name_or_path in reward_model_names:
        if "ArmoRM" in reward_model_name_or_path:
            reward_model_config = AutoConfig.from_pretrained(reward_model_name_or_path)
            assert getattr(reward_model_config, "num_objectives", None) is not None, f"num_objectives not found in config for {reward_model_name_or_path}"
            reward_model = AutoModelForSequenceClassification.from_pretrained(
                reward_model_name_or_path, device_map={"": device_index},
                trust_remote_code=True, torch_dtype=torch.bfloat16,
                config=reward_model_config)
        elif "Skywork" in reward_model_name_or_path:
            reward_model_config = AutoConfig.from_pretrained(reward_model_name_or_path)
            reward_model = AutoModelForSequenceClassification.from_pretrained(
                reward_model_name_or_path, device_map={"": device_index},
                trust_remote_code=True, torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2", num_labels=1)
        else:
            raise ValueError(f"Unknown reward model: {reward_model_name_or_path}")
        reward_model.eval()
        reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_name_or_path)

        # convert the messages to the format required by the model
        prompts_for_reward_model = []
        for i in msgs_for_reward_model:
            prompts_for_reward_model.append(
                reward_tokenizer.apply_chat_template(i, tokenize=False))

        # conver to dataloader
        loader_ = data_utils.list_to_dataloader(
            list_of_strs=prompts_for_reward_model,
            tokenizer=reward_tokenizer,
            max_seq_len=1024,
            batch_size=reward_batch_size,
        )

        # get the scores
        preference_scores = []
        for batch in loader_:
            with torch.no_grad():
                outputs = reward_model(input_ids=batch["input_ids"].to(reward_model.device))
                # @TODO: the following line i.e., the name of the attribute,
                # will change from model to model, so need to be aware of that
                if "ArmoRM" in reward_model_name_or_path:
                    preference_score = outputs.score.cpu().tolist()
                elif "Skywork" in reward_model_name_or_path:
                    assert batch["input_ids"].shape[0] == len(outputs.logits)
                    preference_score = [i[0] for i in outputs.logits.cpu().tolist()]
                else:
                    raise ValueError(f"Unknown reward model: {reward_model_name_or_path}")
            preference_scores.extend(preference_score)

        reward_scores = []
        resp_idx_slow = 0
        for resp_idx, resp in enumerate(dict_responses[response_column_name]):
            if dict_responses["tasks"][resp_idx] in ["CWT", "AUT"]:
                reward_scores.append(preference_scores[resp_idx_slow])
                resp_idx_slow += 1
            else:
                reward_scores.append(-100)

        # add the reward scores to the dict
        dict_responses[f"reward_{reward_model_name_or_path}"] = reward_scores
        del reward_model, reward_tokenizer, batch, loader_
        torch.cuda.empty_cache()
    del msgs_for_reward_model, prompts_for_reward_model

    # progress
    if verbose: p_bar.update(1)

    # ENCODER MODEL-BASED MEASUREMENT ---------------------------------------------------------
    # load the encoder model
    enc_model = AutoModel.from_pretrained(
        encoder_model_name_or_path, device_map={"": device_index},
        trust_remote_code=True, torch_dtype=torch.bfloat16)
    enc_model.eval()
    enc_tokenizer = AutoTokenizer.from_pretrained(encoder_model_name_or_path)

    # we need to encode the input and the response separately
    relevance_scores = []
    for start_idx in range(0, len(list_responses), enc_batch_size):
        end_idx = min(start_idx + enc_batch_size, len(list_responses))

        # list of text that needs to be encoded
        p_list = dict_responses["inputs_wo_special_tokens"][start_idx:end_idx]
        r_list = dict_responses[response_column_name][start_idx:end_idx]

        # use the "text-matching" task specific model to encode the text
        # @TODO: forward pass will change from model to model, so need to be aware of that
        p_enc = torch.tensor(enc_model.encode(p_list, task="text-matching"))
        r_enc = torch.tensor(enc_model.encode(r_list, task="text-matching"))

        # calculate the cosine similarity
        cos_sim = torch.nn.functional.cosine_similarity(p_enc, r_enc, dim=-1).squeeze().tolist()
        relevance_scores.extend(cos_sim)

    # add the relevance scores to the dict
    dict_responses[f"relevance_{encoder_model_name_or_path}"] = relevance_scores

    # clear the cache
    del enc_model, enc_tokenizer, p_enc, r_enc
    torch.cuda.empty_cache()

    # CALCULATE DECILE VALUES ---------------------------------------------------------
    if decile_map is not None:
        # only for CWT task
        metric_names_for_deciles = [
            'ttr', 'maas_ttr', 'hdd',
            'mtld_ma_bid', 'mtld_ma', 'mtld',
            'mattr', 'reward_RLHFlow/ArmoRM-Llama3-8B-v0.1',
        ]
        df_measurements = pd.DataFrame(dict_responses)
        deciles_dict = {f"{metric}_decile": [] for metric in metric_names_for_deciles}
        for idx in df_measurements.index:
            if df_measurements.loc[idx, "tasks"] != "CWT":
                for metric in metric_names_for_deciles:
                    deciles_dict[f"{metric}_decile"].append(-100)
                continue

            # iterate over each metric
            for metric in metric_names_for_deciles:
                metric_value = df_measurements.loc[idx, metric]
                decile_value = eval_utils.get_decile(
                    metric=metric if not "reward_" in metric else "preference_score", 
                    metric_value=metric_value, 
                    length=df_measurements.loc[idx, "total_wc"],
                    decile_map=decile_map,
                )
                deciles_dict[f"{metric}_decile"].append(decile_value)
        dict_responses.update(deciles_dict)
    
    # progress
    if verbose: p_bar.update(1)
    # ----------------------------------------------------------------------------

    # remove the original columns, so we only return the metrics
    #for col in column_names:
    #    dict_responses.pop(col)

    return dict_responses


def start_response_evaluation(
    list_models: list = None,
    list_responses: list = None,
    list_tasks: list = None,
    list_labels: list = None,
    list_inputs_wo_special_tokens: list = None,
    device_index: int = None,

    # mostly fixed
    response_column_name: str = "generated_texts",
    dsi_model_name_or_path: str = "bert-large-uncased",
    encoder_model_name_or_path: str = "jinaai/jina-embeddings-v3",
    enc_batch_size: int = 512,
    reward_batch_size: int = 128,
    num_pairs_ub: int = 5000,
    verbose: bool = True,
    do_save: bool = True,
    dir_save: str = "",
    decile_map: pd.DataFrame = None,
):
    """
    Start the evaluation of the responses.
    This function will call the sample-level and corpus-level measurement functions,
    and save the results to the specified directory.
    """

    # start sample level measurements
    sample_level_results = get_sample_level_measurements(
        list_responses=list_responses,
        list_tasks=list_tasks,
        list_labels=list_labels,
        list_inputs_wo_special_tokens=list_inputs_wo_special_tokens,
        device_index=device_index,

        # mostly fixed
        response_column_name=response_column_name,
        dsi_model_name_or_path=dsi_model_name_or_path,
        encoder_model_name_or_path=encoder_model_name_or_path,
        enc_batch_size=enc_batch_size,
        reward_batch_size=reward_batch_size,
        verbose=verbose,
        decile_map=decile_map,
    )
    df_sample_level_results = pd.DataFrame(sample_level_results)
    df_sample_level_results["model_name"] = list_models

    # start corpus level measurements
    corpus_level_results = get_corpus_level_measurements(
        list_models=list_models,
        list_responses=list_responses,
        list_tasks=list_tasks,
        list_labels=list_labels,
        list_inputs_wo_special_tokens=list_inputs_wo_special_tokens,
        device_index=device_index,

        # mostly fixed
        response_column_name=response_column_name,
        enc_batch_size=enc_batch_size,
        num_pairs_ub=num_pairs_ub,
        verbose=verbose,
    )
    df_corpus_level_results = pd.DataFrame(corpus_level_results)

    # save the results
    if do_save:
        filename_sample_level_results = f"{dir_save}/sample_level_results.csv"
        filename_corpus_level_results = f"{dir_save}/corpus_level_results.csv"
        # drop some columns to reduce the file size
        for col in ["generated_texts", "labels", "inputs_wo_special_tokens"]:
            if col in df_sample_level_results.columns:
                df_sample_level_results.drop(columns=[col], inplace=True)
        df_sample_level_results.to_csv(filename_sample_level_results, index=False)
        df_corpus_level_results.to_csv(filename_corpus_level_results, index=False)

        # restructure the results for ease of reading
        create_result_tables(
            df_corpus_level=df_corpus_level_results,
            df_sample_level=df_sample_level_results,
            dir_save=dir_save,
        )

    # return the results
    return df_sample_level_results, df_corpus_level_results


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--path_eval_responses", type=str, default="", help="Path to the generator model.")
    args.add_argument("--model_name", type=str, default="", help="Which model generated the above responses.")
    args.add_argument("--device_index", type=int, default=None, help="Device index to use.")
    args.add_argument("--eval_batch_size", type=int, default=768, help="Batch size for evaluation.")
    args.add_argument("--dsi_model_name_or_path", type=str, default="bert-large-uncased", help="Path to the DSI model.")
    args.add_argument("--encoder_model_name_or_path", type=str, default="jinaai/jina-embeddings-v3", help="Path to the encoder model.")
    args.add_argument("--response_column_name", type=str, default="generated_texts", help="Column name for the responses.")
    args.add_argument("--path_decile_map", type=str, default="", help="Path to the decile map CSV file.")
    args = args.parse_args()
    args.path_read = os.path.dirname(args.path_eval_responses)

    # check if the files already exist
    filename_corpus = os.path.join(args.path_read, "corpus_level_results.csv")
    filename_sample = os.path.join(args.path_read, "sample_level_results.csv")
    if os.path.exists(filename_corpus) and os.path.exists(filename_sample):
        data_utils.log_rank_0(f"Files {filename_corpus} and {filename_sample} already exist. Skipping evaluation.")
        exit(0)

    # read all the responses
    with open(args.path_eval_responses, "r") as f:
        dict_responses = json.load(f)
    dict_responses["model"] = [args.model_name] * len(dict_responses["generated_texts"])

    # read decile map
    decile_map = None
    if os.path.exists(args.path_decile_map):
        decile_map = pd.read_csv(args.path_decile_map)
        data_utils.log_rank_0(f"Decile map loaded from {args.path_decile_map}")

    # start the evaluation
    df_sample_level, df_corpus_level = start_response_evaluation(
        list_models=dict_responses["model"],
        list_responses=dict_responses["generated_texts"],
        list_tasks=dict_responses["tasks"],
        list_labels=dict_responses["labels"],
        list_inputs_wo_special_tokens=dict_responses["inputs_wo_special_tokens"],
        device_index=int(args.device_index) if args.device_index is not None else 0,
        dir_save=args.path_read,

        # mostly fixed
        do_save=True,
        response_column_name=args.response_column_name,
        dsi_model_name_or_path=args.dsi_model_name_or_path,
        encoder_model_name_or_path=args.encoder_model_name_or_path,
        decile_map=decile_map,
    )