import pandas as pd
import numpy as np
import os
import json
from tqdm import tqdm
import ipdb
from loguru import logger
import argparse

from diverse_not_short.evaluation_scripts import system_prompts
from diverse_not_short.util_scripts.data_utils import NumpyEncoder


def check_word_tuple(df_filtered):
    """Check if the words in the word tuple are present in both responses (1st and 2nd story)."""
    keep_rows = []
    for idx in df_filtered.index:
        words = df_filtered.loc[idx, "word_tuple"]
        if type(words) == str:
            words = words.replace("[", "").replace("]", "").split(",")
        words = [word.strip() for word in words]
        resp_1 = df_filtered.loc[idx, "first_story"]
        resp_2 = df_filtered.loc[idx, "second_story"]
        keep_row = True
        for word in words:
            if (word not in resp_1) or (word not in resp_2):
                keep_row = False
                break
        keep_rows.append(keep_row)
    df_filtered = df_filtered.loc[keep_rows, :]

    return df_filtered


def filter_rule_DivPO(
    list_data:list[dict],
    quality_metric:str = "preference_score",
    diversity_metric:str = "entropy",
):
    """
    Filter the data based on the DivPO method: https://arxiv.org/abs/2501.18101.
    Briefly, our implementation of the method works as follows: For all responses to a fixed prompt (word tuple):
        1. Rank the responses according to the quality (preference score)
        2. Top x% forms the "chosen" pool, bottom x% forms the "rejected" pool (here, top-25 and bottom-25 are first and last quartile, respectively)
        3. Sort chosen and rejected pools by diversity (entropy, higher values indicate more diversity)
        4. Preference pair = (chosen: most diverse from chosen pool, rejected: least diverse from rejected pool)

    Args:
        list_data (list[dict]): List of dictionaries containing the data
    Returns:
        pd.DataFrame: Filtered dataframe
    """
    final_cols = [
        "word_tuple", "first_story", "second_story",
        "1st_entropy", "2nd_entropy",
        "1st_total_wc", "2nd_total_wc",
        "1st_preference_score", "2nd_preference_score",
    ]
    df_all = pd.DataFrame(list_data)

    # find unique word tuples
    df_all["word_tuple_str"] = df_all["word_tuple"].apply(lambda x: str(x))
    unique_word_tuples = df_all["word_tuple_str"].unique().tolist()

    # create a dictionary to store the filtered data
    df_filtered = {k_: [] for k_ in final_cols}
    p_bar = tqdm(total=len(unique_word_tuples), desc="DivPO Filtering...")
    for word_tuple in unique_word_tuples:
        indices = df_all[df_all["word_tuple_str"] == word_tuple].index
        all_responses = df_all.loc[indices, "first_story"].tolist() + df_all.loc[indices, "second_story"].tolist()
        all_rewards = df_all.loc[indices, f"1st_{quality_metric}"].tolist() + df_all.loc[indices, f"2nd_{quality_metric}"].tolist()
        all_diversity = df_all.loc[indices, f"1st_{diversity_metric}"].tolist() + df_all.loc[indices, f"2nd_{diversity_metric}"].tolist()
        all_wc = df_all.loc[indices, "1st_total_wc"].tolist() + df_all.loc[indices, "2nd_total_wc"].tolist()
        df_i = {
            "responses": all_responses, "quality": all_rewards,
            "diversity": all_diversity, "total_wc": all_wc}
        df_i = pd.DataFrame(df_i)

        # find percentiles
        p_25, p_75 = np.percentile(df_i["quality"], 25), np.percentile(df_i["quality"], 75)

        # find positive pool
        positive_pool = df_i[df_i["quality"] >= p_75].sort_values(by="diversity", ascending=False)
        negative_pool = df_i[df_i["quality"] <= p_25].sort_values(by="diversity", ascending=True)

        # add to the filtered data
        df_filtered["word_tuple"].append(df_all.loc[indices[0], "word_tuple"])

        # rejected response is stored in "1st"
        df_filtered["first_story"].append(negative_pool["responses"].values[0])
        df_filtered["1st_entropy"].append(negative_pool["diversity"].values[0])
        df_filtered["1st_total_wc"].append(negative_pool["total_wc"].values[0])
        df_filtered["1st_preference_score"].append(negative_pool["quality"].values[0])

        # chosen response is stored in "2nd"
        df_filtered["second_story"].append(positive_pool["responses"].values[0])
        df_filtered["2nd_entropy"].append(positive_pool["diversity"].values[0])
        df_filtered["2nd_total_wc"].append(positive_pool["total_wc"].values[0])
        df_filtered["2nd_preference_score"].append(positive_pool["quality"].values[0])
        p_bar.update(1)
    p_bar.close()

    # to dataframe
    df_filtered = pd.DataFrame(df_filtered)

    return df_filtered


def filter_rule_dns(
    list_data:list[dict],
    length_buffer:int = 5, 
    quality_metric:str = "maas_ttr", # or "preference_score"
    diversity_metric:str = "ttr", # or "entropy"
):
    """
    Filter the data based on the following rules:
        RULE-1: quality of the second story must be >= 50 percentile
        RULE-2: diversity of "chosen" must be >= "rejected"
        RULE-3: quality of "chosen" must be >= "rejected"
        RULE-4: difference in the length of the two stories must be <= length_buffer
    
    Note: 
        - For D-NS, we use preference_score as the quality metric and entropy as the diversity metric
        - For D-NS-Lite, we use maas_ttr as the quality metric and ttr as the diversity metric 

    Args:
        list_data (list[dict]): List of dictionaries containing the data
        length_buffer (int, optional): Maximum allowed difference in length (num. of words) between the two stories. Defaults to 5.
        quality_metric (str, optional): Metric to use for quality filtering. Defaults to "maas_ttr".
        diversity_metric (str, optional): Metric to use for diversity filtering. Defaults to "ttr".
    Returns:
        pd.DataFrame: Filtered dataframe

    """
    # convert to dataframe for easy filtering
    df_all = pd.DataFrame(list_data)

    # filtering the data
    # RULE-1 ======================================================================
    # RULE-1: quality of the second story must be >= 50 percentile
    quality_threshold = max(
        np.percentile(df_all[f"1st_{quality_metric}"].values, 50),
        np.percentile(df_all[f"2nd_{quality_metric}"].values, 50)
    )
    df_all = df_all[df_all[f"2nd_{quality_metric}"].values >= quality_threshold]

    # RULE-2 =======================================================================
    # RULE-2: diversity of "chosen" must be >= "rejected"
    diversity_diff = df_all[f"2nd_{diversity_metric}"].values - df_all[f"1st_{diversity_metric}"].values
    df_filtered = df_all[diversity_diff >= 0.0]

    # RULE-3 =======================================================================
    # RULE-3: quality of "chosen" must be >= "rejected"
    quality_diff = df_filtered[f"2nd_{quality_metric}"].values - df_filtered[f"1st_{quality_metric}"].values
    df_filtered = df_filtered[quality_diff >= 0.0]

    # RULE-4 =======================================================================
    # RULE-4: difference in the length of the two stories must be <= length_buffer
    len_diff = np.abs(df_filtered["2nd_total_wc"].values - df_filtered["1st_total_wc"].values)
    df_filtered = df_filtered[len_diff <= length_buffer]

    # safe check - make sure that the three words to be included in the stories
    # are actually present in the stories
    df_filtered = check_word_tuple(df_filtered)

    # the prompt words should be present in the responses
    final_cols = [
        "word_tuple", "first_story", "second_story",
        "1st_total_wc", "2nd_total_wc",
        f"1st_{diversity_metric}", f"2nd_{diversity_metric}",
        f"1st_{quality_metric}", f"2nd_{quality_metric}",
        "1st_entropy", "2nd_entropy",
        "1st_preference_score", "2nd_preference_score",
    ]
    df_filtered = df_filtered.loc[:, final_cols]

    return df_filtered


def df_to_json(df_in:pd.DataFrame, do_shuffle:bool = True):
    """Convert the dataframe to a json format suitable for training with DPO."""
    json_out = {
        "word_tuple": [],
        "system_prompt": [],
        "user_prompt": [],
        "chosen": [],
        "rejected": [],
        "delta_entropy": [],
        "delta_total_wc": [],
        "delta_preference_score": [],
    }

    list_indices = df_in.index.tolist()
    if do_shuffle:
        np.random.shuffle(list_indices)

    for idx in list_indices:
        w_tuple = df_in.loc[idx, "word_tuple"]
        if type(w_tuple) == str:
            w_tuple = w_tuple.replace("[", "").replace("]", "").split(",")
        w_tuple = [word.strip() for word in w_tuple]
        w_str = f"{w_tuple[0]}, {w_tuple[1]}, {w_tuple[2]}"
        user_prompt = system_prompts.CWT_QUERY.replace("[THREE_WORDS]", w_str)

        # calculate deltas
        delta_entropy = df_in.loc[idx, "2nd_entropy"] - df_in.loc[idx, "1st_entropy"]
        delta_total_wc = df_in.loc[idx, "2nd_total_wc"] - df_in.loc[idx, "1st_total_wc"]
        delta_preference_score = df_in.loc[idx, "2nd_preference_score"] - df_in.loc[idx, "1st_preference_score"]

        # add to json
        json_out["word_tuple"].append(df_in.loc[idx, "word_tuple"])
        json_out["system_prompt"].append(system_prompts.CWT_TASK_DESC)
        json_out["user_prompt"].append(user_prompt)
        json_out["chosen"].append(df_in.loc[idx, "second_story"])
        json_out["rejected"].append(df_in.loc[idx, "first_story"])
        json_out["delta_entropy"].append(delta_entropy)
        json_out["delta_total_wc"].append(delta_total_wc)
        json_out["delta_preference_score"].append(delta_preference_score)

    return json_out


def filter_responses(
    path_read_dir:str,
    path_save_file:str = None,
    filter_rule:str = "dns-lite", # or "dns" or "divpo"
    cap_size:int = 3000,
):
    # read the data
    files = os.listdir(path_read_dir)
    data = []
    for file in files:
        if (file.endswith(".json")) and ("w_metrics" in file):
            with open(os.path.join(path_read_dir, file), 'r') as f:
                data.extend(json.load(f))

    # filter the data
    if filter_rule == "dns-lite":
        diversity_metric = "ttr"
        quality_metric = "maas_ttr"
        df_filtered = filter_rule_dns(data, length_buffer=5, quality_metric=quality_metric, diversity_metric=diversity_metric)
        if cap_size is not None:
            df_filtered["delta_diversity"] = df_filtered[f"2nd_{diversity_metric}"].values - df_filtered[f"1st_{diversity_metric}"].values
            top_indices = df_filtered.sort_values(by=["delta_diversity"], ascending=False).index[:cap_size]
            df_filtered = df_filtered.loc[top_indices, :].reset_index(drop=True)
            
    elif filter_rule == "dns":
        diversity_metric = "entropy"
        quality_metric = "preference_score"
        df_filtered = filter_rule_dns(data, length_buffer=5, quality_metric=quality_metric, diversity_metric=diversity_metric)
        if cap_size is not None:
            df_filtered["delta_diversity"] = df_filtered[f"2nd_{diversity_metric}"].values - df_filtered[f"1st_{diversity_metric}"].values
            top_indices = df_filtered.sort_values(by=["delta_diversity"], ascending=False).index[:cap_size]
            df_filtered = df_filtered.loc[top_indices, :].reset_index(drop=True)

    elif filter_rule == "divpo":
        diversity_metric = "entropy"
        quality_metric = "preference_score"
        df_filtered = filter_rule_DivPO(data, quality_metric=quality_metric, diversity_metric=diversity_metric)
        if cap_size is not None:
            df_filtered["delta_diversity"] = df_filtered[f"2nd_{diversity_metric}"].values - df_filtered[f"1st_{diversity_metric}"].values
            top_indices = df_filtered.sort_values(by=["delta_diversity"], ascending=False).index[:cap_size]
            df_filtered = df_filtered.loc[top_indices, :].reset_index(drop=True)
        
    else:
        raise ValueError(f"Unknown filter rule: {filter_rule}")

    # reformat the data to make it ready for DPO training
    dict_filtered = df_to_json(df_filtered)

    # log the size of the data before and after filtering
    logger.info(f"Size of data before filtering: {len(data)}")
    logger.info(f"Size of data after filtering: {len(df_filtered)}")

    # save the data
    with open(path_save_file, 'w') as f:
        json.dump(dict_filtered, f, indent=4, cls=NumpyEncoder)

    return


def arg_parser():
    parser = argparse.ArgumentParser(description="Filter the generated data based on quality and diversity metrics.")
    parser.add_argument("--path_read_dir", type=str, required=True, help="Path to the directory containing the generated data files.")
    parser.add_argument("--path_save_file", type=str, required=True, help="Path to save the filtered data file.")
    parser.add_argument("--filter_rule", type=str, default="dns-lite", choices=["dns-lite", "dns", "divpo", None], help="Filtering rule to apply.")
    parser.add_argument("--cap_size", type=int, default=3000, help="Maximum size of the filtered dataset.")

    # some additional arguments for specifying the keys related to "response", "diversity", "quality", and "length"
    parser.add_argument("--prompt_key", type=str, default="word_tuple", help="Key for the prompt in the data dictionary.")
    parser.add_argument("--1st_response_key", type=str, default="first_story", help="Key for the first response in the data dictionary.")
    parser.add_argument("--2nd_response_key", type=str, default="second_story", help="Key for the second response in the data dictionary.")
    parser.add_argument("--1st_diversity_metric", type=str, default=None, help="Key to find diversity measurement of the first response in a pair to be compared.")
    parser.add_argument("--2nd_diversity_metric", type=str, default=None, help="Key to find diversity measurement of the second response in a pair to be compared.")
    parser.add_argument("--1st_quality_metric", type=str, default=None, help="Key to find quality measurement of the first response in a pair to be compared.")
    parser.add_argument("--2nd_quality_metric", type=str, default=None, help="Key to find quality measurement of the second response in a pair to be compared.")
    parser.add_argument("--1st_length_metric", type=str, default="1st_total_wc", help="Key to find length measurement of the first response in a pair to be compared.")
    parser.add_argument("--2nd_length_metric", type=str, default="2nd_total_wc", help="Key to find length measurement of the second response in a pair to be compared.")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = arg_parser()
    os.makedirs(os.path.dirname(args.path_save_file), exist_ok=True)
    if args.filter_rule is not None:
        filter_responses(
            path_read_dir=args.path_read_dir,
            path_save_file=args.path_save_file,
            filter_rule=args.filter_rule,
            cap_size=args.cap_size,
        )
    else:
        # users can leverage filter_rule_dns() to conduct filtering with custom keys
        raise NotImplementedError("Custom filtering with user-specified keys is not implemented in the main function.")