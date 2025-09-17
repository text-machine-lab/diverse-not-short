import ipdb
import os
from tqdm import tqdm

import torch
from accelerate.utils import gather_object
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    AutoModelForCausalLM,
    set_seed,
)
from peft import PeftModel


def load_model(
    model_name_or_path,
    torch_dtype=torch.bfloat16,
    load_in_4bit=True,
    device_index=None,
    peft_model_name_or_path=None,
):
    """
    Load a Hugging Face model and optionally apply LoRA fine-tuned parameters.

    Args:
        model_name_or_path (str): The name or path of the Hugging Face model to
            load.
        torch_dtype (torch.dtype): The data type to use for the model.
        load_in_4bit (bool): Whether to load the model in 4-bit precision
        device_index (int, optional): The index of the GPU to load the model on.
            If None, the model will be loaded on all available GPUs.
        peft_model_name_or_path (str, optional): The path to the fine-tuned
            LoRA parameters. If None, no LoRA parameters will be applied.
    Returns:
        model: The Hugging Face model with (optionally) LoRA parameters applied.
        tokenizer: The associated tokenizer for the model.
    """

    # load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch_dtype,
        quantization_config=BitsAndBytesConfig(load_in_4bit=load_in_4bit),
        device_map="auto" if device_index is None else {"": device_index},
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
    )
    if peft_model_name_or_path is not None:
        model = PeftModel.from_pretrained(model, peft_model_name_or_path, merge_adapters=False)

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    # few adjustments
    tokenizer.pad_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.bos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    return model, tokenizer


@torch.no_grad()
def inference_(model, tokenizer, dataloader, generation_config, skip_special_tokens=False, verbose=False, seed=0):
    """
    This function is compatible with num_response_sequences > 1.
    """
    set_seed(seed)
    model.eval()
    all_outputs = {"input_ids": [], "generated_texts": [], "input_lens": [], "generation_lens": []}
    max_gen_len = -1
    if verbose: p_bar = tqdm(total=len(dataloader), desc="Generating Responses...", position=0, leave=True)
    for batch_idx, batch in enumerate(dataloader):
        input_ids = batch['input_ids'].to(model.device)
        attn_mask = batch['attention_mask'].to(model.device)
        batch_size, input_len = input_ids.shape
        all_outputs["input_lens"].extend([input_len]*batch_size*generation_config.num_return_sequences)

        # generate
        generated_ids = model.generate(
            input_ids=input_ids, attention_mask=attn_mask, generation_config=generation_config)#.sequences
        max_gen_len = max(max_gen_len, generated_ids.shape[1])
        gen_len = generated_ids.shape[1] - input_len

        # save generated ids and labels
        all_outputs["input_ids"].extend(generated_ids.clone().tolist())
        generated_ids[:, :input_len] = model.config.pad_token_id

        # decode
        decoded_batch = tokenizer.batch_decode(generated_ids, skip_special_tokens=skip_special_tokens)
        if skip_special_tokens:
            generated_texts = decoded_batch
            all_outputs["generation_lens"].extend([gen_len]*batch_size*generation_config.num_return_sequences)
        else:
            generated_texts, generated_lens = [], []
            # remove unnecessary text generated after the eos token
            for i in range(batch_size*generation_config.num_return_sequences):
                # remove all eos tokens in the start
                gen_text = decoded_batch[i].lstrip(tokenizer.pad_token)
                # take the part of the text before the first eos token
                gen_text = gen_text.split(tokenizer.eos_token)[0]
                # @TODO: i don't know how to count the tokens here without re-econding the text
                gen_len = len(tokenizer.encode(gen_text))
                generated_texts.append(gen_text)
                generated_lens.append(gen_len)
        all_outputs["generated_texts"].extend(generated_texts)
        all_outputs["generation_lens"].extend(generated_lens)

        if verbose: p_bar.update(1)

    # gather
    all_outputs_gathered = gather_object(all_outputs)

    # check lengths of all keys are the same
    assert len(set([len(v) for v in all_outputs_gathered.values()])) == 1

    return all_outputs_gathered


def calculate_entropy(model, dataloader, verbose=True):
    model.eval()
    entropies = []
    p_bar = tqdm(total=len(dataloader), desc="Calculating Entropy...") if verbose else None
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(model.device)
            attn_mask = batch['attention_mask'].to(model.device)
            logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
            probs = torch.nn.functional.softmax(logits, dim=-1)
            log_probs = torch.log(probs)
            entropy = -torch.sum(probs * log_probs, dim=-1).mean(dim=-1)
            entropies.extend(entropy.cpu().tolist())
            if verbose: p_bar.update(1)
    if verbose: p_bar.close()
    return entropies