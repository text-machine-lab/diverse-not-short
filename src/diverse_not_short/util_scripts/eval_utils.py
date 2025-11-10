import numpy as np
import pandas as pd
import string
import spacy
import textdescriptives as td
from nltk.tokenize.punkt import PunktSentenceTokenizer
from tqdm import tqdm
import ipdb
from lexical_diversity import lex_div as ld

import torch
from transformers import set_seed

from diverse_not_short.util_scripts import data_utils

# Load the SpaCy model only once
SPACY_PIPE = spacy.load("en_core_web_sm")
SPACY_PIPE.add_pipe("textdescriptives/all")


def dat_response_to_words(string_in):
    """
    This function converts a model response for DAT (Distant Association Task) prompt to a list of words.

    Input:
        string_in: str

    Output:
        list_out: list of str
    """
    w_clean = []
    # if numbering is present (it should be present according to the prompt)
    if "1." in string_in and "2." in string_in:
        words = string_in.split("1. ")[-1]
        words = words.split(". ")
        for w in words:
            # remove all punctuations
            w = w.strip().translate(str.maketrans('', '', string.punctuation))
            # remove all characters that are not alphabets
            w = ''.join([i for i in w if i.isalpha()])
            # add to list if not empty
            if w != "": w_clean.append(w.lower())

    # if numbering is not present
    else:
        words = string_in.split(",")
        for w in words:
            # split according to whitespace and select the last word (this will likely word because word would be just before ",")
            w = w.split(" ")[-1].strip()
            # remove all punctuations
            w = w.translate(str.maketrans('', '', string.punctuation))
            # remove all characters that are not alphabets
            w = ''.join([i for i in w if i.isalpha()])
            # add to list if not empty
            if w != "": w_clean.append(w.lower())

    return w_clean


def rat_response_to_word(string_in):

    """
    With this function we try to locate the predicted 4th word for RAT response.
    """
    if ":" in string_in:
        # according to the prompt, word should appear after :
        word = string_in.split(":")[1].strip()
        # if we have multiple words, we take the first one
        if " " in word: word = word.split(" ")[0]
        # remove all punctuations
        word = word.translate(str.maketrans('', '', string.punctuation))
    else:
        word = string_in

    return [word]


def cwt_response_to_sentences(string_in):
    """
    This function converts a model response for CWT (Creative Writing Task) prompt to a list of sentences.

    Input:
        string_in: str

    Output:
        list_out: list of str
    """
    segmenter = PunktSentenceTokenizer() # initialize segmenter: does sentence segmentation, returns list
    sentences = segmenter.tokenize(string_in)

    return sentences


def aut_response_to_uses(string_in):
    """
    This function converts a model response for AUT (Alternate Uses Task) prompt to a list of sentences.

    Input:
        string_in: str

    Output:
        list_out: list of str
    """
    uses_clean = []
    # if numbering is present (it should be present according to the prompt)
    if "1." in string_in and "2." in string_in:
        cur_str = string_in
        for use_idx in range(10, -1, -1):
            use_idx_str = f"{use_idx}."
            if use_idx_str in cur_str:
                parts = cur_str.split(f"{use_idx}.")
                cur_str, use = parts[0], parts[-1]
                use = use.strip()
                uses_clean.append(use)

        # reverse the list
        uses_clean = uses_clean[::-1]

        # remove any empty strings
        uses_clean = [use for use in uses_clean if use != ""]

    # otherwise, just consider word windows as use (I am not sure if this is a good idea)
    if uses_clean == []:
        words_in = data_utils.string_to_words(string_in)
        window_len = 16
        for start_idx in range(0, len(words_in), window_len):
            end_idx = min(len(words_in), start_idx + window_len)
            window_str = " ".join(words_in[start_idx:end_idx])
            uses_clean.append(window_str)
            if end_idx >= len(words_in): break

    return uses_clean


def pgt_response_to_words(string_in):
    """
    This function converts a model response for PGT (Personal Goal Task) prompt to a list of words.
    """

    words = []
    for seg in string_in.split(","):
        if ":" in seg:
            word = seg.split(":")[1].strip()
            words.append(word)

    if len(words) == 0:
        string_in = string_in.translate(str.maketrans('', '', string.punctuation))
        words = [string_in]

    return words


def segment_response(response:str, task:str):

    """
    In this function, we use task specific functions to segment the response.
    if the input response object is of type list then we assume that it's already segmented and return it as is.
    """
    if type(response) == list:
        Warning("Input is list instaead of string, assuming that the segmentation is done and returning as is.")
        return response

    # split the response as needed
    task = task.lower()
    if task == "dat":
        segmented_response = dat_response_to_words(response)
    elif task == "cwt":
        segmented_response = cwt_response_to_sentences(response)
    elif task == "aut":
        segmented_response = aut_response_to_uses(response)
    elif task == "rat":
        segmented_response = rat_response_to_word(response)
    elif task == "pgt":
        segmented_response = pgt_response_to_words(response)
    else:
        print("Unknown task")

    # remove any empty strings
    segmented_response = [seg for seg in segmented_response if seg != ""]
    if segmented_response == []:
        segmented_response = [response]

    # check
    assert len(segmented_response) > 0, f"Segmentation failed for task: {task}, response: {response}, segmented_response: {segmented_response}"

    return segmented_response


def get_count_based_stats(text):

    D = {}
    doc = SPACY_PIPE(text)

    # basic stats
    D['total_wc'] = doc._.descriptive_stats['n_tokens']
    D['avg_word_len'] = doc._.descriptive_stats['token_length_mean']
    D['n_sentences'] = doc._.descriptive_stats['n_sentences']
    D['sentence_length_mean'] = doc._.descriptive_stats['sentence_length_mean']
    D['ttr'] = doc._.descriptive_stats['proportion_unique_tokens']
    D['syllables_per_token_mean'] = doc._.descriptive_stats['syllables_per_token_mean']
    D['stopwords_frac'] = doc._.quality.n_stop_words.value/D['total_wc'] if D['total_wc'] > 0 else 0

    # readability, difficulty, coherence
    D['flesch_reading_ease'] = doc._.readability['flesch_reading_ease']
    D['flesch_kincaid_grade'] = doc._.readability['flesch_kincaid_grade']
    D['dependency_distance_mean'] = doc._.dependency_distance['dependency_distance_mean']
    D['first_order_coherence'] = doc._.coherence['first_order_coherence']
    D['second_order_coherence'] = doc._.coherence['second_order_coherence']

    # some lexical diversity measures
    D["maas_ttr"] = ld.maas_ttr(text)
    D["hdd"] = ld.hdd(text)
    D["mtld_ma_bid"] = ld.mtld_ma_bid(text)
    D["mtld_ma"] = ld.mtld_ma_wrap(text)
    D["mtld"] = ld.mtld(text)
    D["mattr"] = ld.mattr(text)

    return D


def get_decile(
        metric:str, 
        metric_value:float, 
        length:int,
        decile_map:pd.DataFrame,
    ):

    """
    Given a measurement (of diversity or some other metric) and the length of the response (number of words),
    this function returns the decile (0-9) of the measurement based on the decile map (decile_map). The decile
    map is pre-calculate using a large corpus of model responses.
    decile_map must have the following columns:
        - metric: str, name of the metric
        - total_wc: int, length of the response (number of words)
        - 10%, 20%, ..., 90%: float, decile values for the metric

    Input:
        metric: str, name of the metric (should be one of the columns in decile_map)
        metric_value: float, value of the metric for which we want to find the decile
        length: int, length of the response (number of words)
        decile_map: pd.DataFrame, decile map containing the decile values for different lengths

    Output:
        decile: int, decile (0-9) of the metric_value for the given length
    """

    # focus on the specified metric
    df_ = decile_map[decile_map['metric'] == metric]

    # check if "length" is present in the decile map
    # if not, consider the closest length
    wc_set = set(df_["total_wc"].values.tolist())
    if length in wc_set:
        df_ = df_[df_["total_wc"] == length]
    else:
        # find closest length
        df_["diff"] = np.abs(df_.loc[:, "total_wc"].values - length)
        df_ = df_.sort_values(by="diff")
        df_ = df_.head(1)
    assert df_.shape[0] == 1, f"Error: {metric} {length} not found in decile map"

    # iterate over deciles to find the appropriate decile
    decile = -1
    for t_ in ["10%", "20%", "30%", "40%", "50%", "60%", "70%", "80%", "90%"]:
        decile += 1
        if metric_value <= df_[t_].values[0]:
            break

    return decile


def encode_for_dsi(
        dsi_model,
        dataloader,
        layer_index,
        ignore_token_ids,
        is_label=False,
):
    """
    This function is used in the DSI calculation.
    Given the text segments (dataloader) and the encoder model,
    this function returns the hidden states of the encoder model from the specified layer.

    Input:
        dsi_model: transformer model (e.g., BERT)
        dataloader: dataloader containing the text segments to be encoded
        layer_index: index of the layer from which to extract the hidden states
        ignore_token_ids: list of token ids to be ignored (e.g., special tokens, punctuations)
        is_label: if True, the function returns the mean of the hidden states.
                (this is used for AUT and RAT kind of tasks where the responses needs to be far or close to a target label.)
    Output:
        flat_encodings: list of tensors containing the hidden states of the text segments

    """
    flat_encodings = []
    for batch in dataloader:
        with torch.no_grad():
            input_ids = batch["input_ids"].to(dsi_model.device)
            attention_mask = batch["attention_mask"].to(dsi_model.device)
            outputs = dsi_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True)

            # hidden representation and stats
            encodings = outputs.hidden_states[layer_index]

        # add embeddings for each element in the batch, one by one
        bsz, seq_len, hidden_dim = encodings.shape
        for i in range(bsz):
            t_ = []
            for j in range(seq_len):
                if batch["input_ids"][i, j] in ignore_token_ids: continue
                t_.append(encodings[i, j, :].unsqueeze(0).unsqueeze(0)) # keep the first dimension, later for concat

            # @TODO: what if t_ is empty? i.e., all tokens are in ignore_token_ids
            # (I don't know if having just zero tensor is a good idea in this case)
            if len(t_) == 0:
                t_ = torch.zeros(1, 1, hidden_dim).to(dsi_model.device) if not is_label else torch.zeros(1, hidden_dim).to(dsi_model.device)
            else:
                t_ = torch.cat(t_, dim=1) if not is_label else torch.cat(t_, dim=1).mean(dim=1, keepdim=False)
            flat_encodings.append(t_)

    return flat_encodings


def fast_dsi(
    list_responses,
    list_tasks,
    list_labels,
    dsi_model,
    dsi_tokenizer,
    device,
    max_length=64, # this length applies to each segment and segments are longer (2-3 sentences) in AUT
    batch_size=512,
    seed=0,
    layer_index=6,
    verbose=True,
    cosine_batch_size=4096,
):
    """
    This function calculates the Divergent Semantic Integration (DSI) score for a list of model responses.
    This function is built on top of the DSI function shared in the original paper that proposed DSI.
    Reference paper:
    Johnson, D.R., Kaufman, J.C., Baker, B.S. et al. https://doi.org/10.3758/s13428-022-01986-2

    Input:
        list_responses: list of str, model responses
        list_tasks: list of str, tasks corresponding to the model responses
        list_labels: list of str or None, labels corresponding to the model responses (if applicable
                    e.g., in AUT and RAT tasks)
        dsi_model: transformer model (e.g., BERT)
        dsi_tokenizer: tokenizer corresponding to the dsi_model
        device: torch device
        max_length: int, maximum length of the input sequence to the dsi_model
        batch_size: int, batch size for the dataloader
        seed: int, random seed
        layer_index: int, index of the layer from which to extract the hidden states
        verbose: bool, whether to print progress
        cosine_batch_size: int, batch size for the cosine similarity computation (this is to avoid memory issues)
    Output:
        dsi_vals: list of float, DSI scores for each model response

    """
    set_seed(seed)
    if verbose: p_bar = tqdm(total=4, desc="DSI computation...")

    # make a list of ignore_tokens
    ignore_tokens = []
    for s_t in dsi_tokenizer.special_tokens_map.values():
        if type(s_t) == str: ignore_tokens.append(s_t)
        elif type(s_t) == list: ignore_tokens.extend(s_t)
        else: ValueError("Unknown special token type")
    assert type(ignore_tokens) == list, "ignore_tokens must be a list"
    ignore_tokens += [i for i in string.punctuation]
    for t_ in ignore_tokens: assert type(t_) == str, f"ignore_tokens must be a list of strings: {type(t_)} of {type(t_[0])}"
    ignore_token_ids = dsi_tokenizer.convert_tokens_to_ids(ignore_tokens)

    # segmentation according to the task
    flat_segments = []
    list_responses_segmented_lens = []
    for resp_idx, resp_ in enumerate(list_responses):
        resp_seg = segment_response(resp_, list_tasks[resp_idx])
        assert len(resp_seg) > 0, f"Segmentation failed for task: {list_tasks[resp_idx]}, response: {resp_}, segmented_response: {resp_seg}"
        flat_segments.extend(resp_seg)
        list_responses_segmented_lens.append(len(resp_seg))

    # tokenize and create dataloader for encoding
    loader_responses = data_utils.list_to_dataloader(
        list_of_strs=flat_segments, tokenizer=dsi_tokenizer,
        max_seq_len=max_length, batch_size=batch_size,
    )
    if verbose: p_bar.update(1)

    # Encoding --------------------------------------------------------------------------------------------------------
    # encode the segments
    flat_segments_enc = encode_for_dsi(
        dsi_model=dsi_model, dataloader=loader_responses,
        layer_index=layer_index, ignore_token_ids=ignore_token_ids,
    )
    assert len(flat_segments_enc) == len(flat_segments), f"Length mismatch: {len(flat_segments_enc)} != {len(flat_segments)}"

    # we need to reshape the flat_encodings to match the original list_responses
    list_responses_enc = []
    end_indices = np.cumsum(list_responses_segmented_lens).tolist()
    start_idx = 0
    for end_idx in end_indices:
        list_responses_enc.append(torch.cat(flat_segments_enc[start_idx:end_idx], dim=1))
        start_idx = end_idx
    assert len(list_responses_enc) == len(list_responses), f"Length mismatch: {len(list_responses_enc)} != {len(list_responses)}"

    # progress
    if verbose: p_bar.update(1)

    # encode the labels if they are not None
    list_labels_non_null = [i for i in list_labels if i is not None]
    loader_labels = data_utils.list_to_dataloader(
        list_of_strs=list_labels_non_null, tokenizer=dsi_tokenizer,
        max_seq_len=max_length, batch_size=batch_size,
    )
    flat_labels_enc = encode_for_dsi(
        dsi_model=dsi_model, dataloader=loader_labels,
        layer_index=layer_index, ignore_token_ids=ignore_token_ids,
        is_label=True, # this arg is important
    )
    assert len(flat_labels_enc) == len(list_labels_non_null), f"Length mismatch: {len(flat_labels_enc)} != {len(list_labels_non_null)}"
    list_labels_enc = []
    label_idx_slow = 0
    for label_idx, label_ in enumerate(list_labels):
        if label_ is None: list_labels_enc.append(None)
        else:
            list_labels_enc.append(flat_labels_enc[label_idx_slow])
            label_idx_slow += 1
    assert len(list_labels_enc) == len(list_labels) == len(list_responses) == len(list_responses_enc), f"Length mismatch: {len(list_labels_enc)} != {len(list_labels)} != {len(list_responses)} != {len(list_responses_enc)}"

    # Pair Formation --------------------------------------------------------------------------------------------------
    if verbose: p_bar.update(1)

    vec_1s, vec_2s, resp_indices = [], [], []
    for resp_idx, resp_ in enumerate(list_responses_enc):
        assert resp_.dim() == 3, f"Expected 3D tensor, got {resp_.dim()}"
        _, num_tokens, hidden_dim = resp_.shape

        # if label is not present, calculate distance within the response itself
        if (list_labels[resp_idx] is None) and (num_tokens > 0):
            if num_tokens == 1:
                vec_1s.append(resp_[0, 0, :].unsqueeze(0))
                vec_2s.append(resp_[0, 0, :].unsqueeze(0))
                resp_indices.append(resp_idx)
            else:
                # consider all non-repeating (i,j) pairs in (num_tokens x num_tokens)
                for i in range(0, num_tokens):
                    for j in range(i+1, num_tokens):
                        vec_1s.append(resp_[0, i, :].unsqueeze(0))
                        vec_2s.append(resp_[0, j, :].unsqueeze(0))
                        resp_indices.append(resp_idx)

        # if label is present, calculate distance between response tokens and the label
        elif (list_labels[resp_idx] is not None) and (num_tokens > 0):
            for i in range(0, num_tokens):
                vec_1s.append(resp_[0, i, :].unsqueeze(0))
                vec_2s.append(list_labels_enc[resp_idx])
                resp_indices.append(resp_idx)
        else:
            ValueError(f"Response encoding is empty: {resp_} for task: {list_tasks[resp_idx]}, response: {list_responses[resp_idx]}")

    # DSI computation ----------------------------------------------------------------------------------------
    if verbose: p_bar.update(1)

    # these computations might be heavy for GPU so, batchify it
    start_idx = 0
    dsis = []
    for end_idx in range(cosine_batch_size, len(vec_1s)+cosine_batch_size, cosine_batch_size):
        end_idx = min(end_idx, len(vec_1s))
        v1 = torch.cat(vec_1s[start_idx:end_idx], dim=0).to(device)
        v2 = torch.cat(vec_2s[start_idx:end_idx], dim=0).to(device)
        dcos = 1 - torch.nn.functional.cosine_similarity(v1, v2, dim=-1)
        dcos = dcos.tolist()
        dsis.extend(dcos)
        start_idx = end_idx
        # clear memory
        del v1, v2, dcos

    # average the DSI for each response
    df_dsi = pd.DataFrame({"resp_idx": resp_indices, "dsi": dsis})
    df_dsi = df_dsi.groupby("resp_idx").mean().reset_index().sort_values("resp_idx")
    dsi_vals = df_dsi["dsi"].tolist()
    assert len(dsi_vals) == len(list_responses), f"Length mismatch: {len(dsi_vals)} != {len(list_responses)}"

    return dsi_vals