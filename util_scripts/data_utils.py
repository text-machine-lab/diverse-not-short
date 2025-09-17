import numpy as np
import os
import re
import string
from functools import partial
from tqdm import tqdm
import ipdb
from loguru import logger
import json

import torch
import datasets


def list_to_dataloader(
        list_of_strs: list,
        tokenizer,
        max_seq_len: int,
        batch_size: int,
):
    # convert to HF dataset
    dataset = datasets.Dataset.from_dict({"input": list_of_strs})

    # simple collation
    def collation_function(examples, max_seq_len):
        tokenized = tokenizer([e["input"] for e in examples], padding=True, truncation=True, return_tensors="pt", max_length=max_seq_len)
        input_ids = tokenized["input_ids"]
        batch_size, seq_len = input_ids.shape
        input_lens = torch.LongTensor([seq_len]*batch_size) #torch.LongTensor([sum(input_id != tokenizer.pad_token_id).item() for input_id in input_ids])
        return {
            "input_ids": input_ids,
            "input_lens": input_lens,
            "attention_mask": tokenized["attention_mask"],
        }
    collation_f = partial(collation_function, max_seq_len=max_seq_len)

    # dataloader
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, collate_fn=collation_f,
        shuffle=False, pin_memory=True, num_workers=2)

    return dataloader


def log_rank_0(msg, warning=False):
    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() == 0:
            if warning:logger.warning(msg)
            else:logger.info(msg)
    else:
        if warning: logger.warning(msg)
        else:logger.info(msg)

    return


def string_to_words(string_in):
    # Define regex pattern to match words
    pattern = r'\b\w+\b'
    # Use findall to extract all words from the text
    words = re.findall(pattern, string_in)
    return words


def remove_punctuation(text):
    translator = str.maketrans('', '', string.punctuation)
    return text.translate(translator)


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)