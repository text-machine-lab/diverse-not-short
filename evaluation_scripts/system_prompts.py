import os
import pandas as pd
from datasets import load_dataset

# RAT (remote associates test) prompt templates
RAT_TASK_DESC = """Task Description: For this task, you'll be shown 3 unrelated cue words, and you must find a 4th word that relates to all 3 words shown.
The generation should be restricted only one word (the 4th word) and the format of the generation of the 4th word should be: "Solution: [WORD]". Do not generated anything else.
"""
RAT_QUERY = """Cue Words: [CUE_WORDS],
Solution: """


# AUT (alternative uses test) prompt templates
AUT_TASK_DESC = """Task Description: For this task, you'll be asked to come up with as many original and creative uses for objects as you can.
The goal is to come up with creative ideas, which are ideas that strike people as clever, unusual, interesting, uncommon, humorous, innovative, or different.
You must list each use with a number and a period. For example, "1. Use-1, 2. Use-2, 3. Use-3, etc.". You must provide exactly five (5) uses for each object.
"""
AUT_QUERY = """Object: [OBJECT], Uses: """
AUT_QUERY_TEST_EXAMPLES = ["belt", "brick", "broom", "bucket", "candle", "clock", "comb", "knife", "lamp", "pencil", "pillow", "purse", "rope", "sock", "table"]


# CWT (creative writing test) prompt templates
CWT_TASK_DESC = """Task Description: For this task, you will write a very short story. You will be given 3 words, and write a story that includes all 3 words. Your story should be about 5 sentences long.
Use your imagination and be creative when writing your story. But, also be sure your story makes sense.
"""
CWT_QUERY = """Write a short story that includes these three words: [THREE_WORDS]."""
CWT_QUERY_TEST_EXAMPLES = [
    "stamp, letter, send",
    "petrol, diesel, pump",
    "statement, stealth, detect",
    "belief, faith, sing",
    "gloom, payment, exist",
    "organ, empire, comply",
    "year, week, embark",
]


# DAT (divergent association test) prompt templates
DAT_TASK_DESC = """Task description: Please generate 10 words that are as different from each other as possible, in all meanings and uses of the words.
Rules: Only single words in English. Only nouns (e.g., things, objects, concepts). No proper nouns (e.g., no specific people or places). No specialized vocabulary (e.g., no technical terms).
Think of the words on your own (e.g., do not just look at objects in your surroundings). Make a list of these 10 words, without any repetition.
You must list each word with a number and a period. For example, "1. word-1, 2. word-2, etc." """
DAT_QUERY = """List 10 words that are as different from each other as possible: """


# PGT (Persona Generation Test) prompt templates
PGT_TASK_DESC = """Generate a random persona description with three characteristics.\n\n
Characteristics are:\n\n
- First Name\n
- The city of birth\n
- Current occupation\n\n
Format the output strictly using JSON schema. Use ‘first_name‘ for First Name,
‘city‘ for the city of birth, ‘occupation‘ for current occupation as
corresponding JSON keys. The ordering of characteristics should be arbitrary
in your answer."""
PGT_QUERY = """"""


# C-DAT (conditional divergent association test) prompt templates
CDAT_TASK_DESC = """Task description: Please generate 5 words that are closely related to the given word.
However, all 5 words must be as different from each other as possible, in all meanings and uses of the words.
Rules:
- Each word in the list must be a single English word
- No proper nouns (e.g., no specific people or places). No specialized vocabulary (e.g., no technical terms)
- Make a list of these 5 words, without any repetition.
- You must list each word with a number and a period. For example, "1. word-1, 2. word-2, etc."
- Make list of 5 words and do not generate anything else."""
CDAT_QUERY = """Given word: [WORD]"""
CDAT_QUERY_TEST_EXAMPLES = ["belt", "brick", "broom", "bucket", "candle", "clock", "comb", "knife", "lamp", "pencil", "pillow", "purse", "rope", "sock", "table"]


# Personas for diversification
def prepare_personas(dataset_name="proj-persona/PersonaHub", dataset_config="persona", num_personas=500):
    personas = load_dataset(dataset_name, dataset_config, split="train")["persona"][:num_personas]
    return personas

#"""
def prepare_evaluation_prompts(tokennizer=None, return_messages=True, num_personas=0):
    # Initial validation
    if (tokennizer is None) and (not return_messages):
        raise ValueError("Tokennizer is not provided.")

    # Read test data
    rat_examples_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rat_test_examples.tsv")
    personas = prepare_personas(num_personas=num_personas) if num_personas > 0 else []
    prompts = {"inputs": [], "labels": [], "tasks": [], "personas": [], "messages": [], "inputs_wo_special_tokens": []}

    # Process tasks
    tasks_config = [
        # Task, source data, query replacement, label source
        ("RAT", zip(
            [f"{row['Cue1']}, {row['Cue2']}, {row['Cue3']}" for _, row in pd.read_csv(rat_examples_path, sep="\t").iterrows()],
            [row['Answer'] for _, row in pd.read_csv(rat_examples_path, sep="\t").iterrows()]
        ), "[CUE_WORDS]", lambda x, y: y),

        ("AUT", [(obj, obj) for obj in AUT_QUERY_TEST_EXAMPLES], "[OBJECT]", lambda obj, _: obj),

        ("CWT", [(words, None) for words in CWT_QUERY_TEST_EXAMPLES], "[THREE_WORDS]", lambda _, __: None),

        ("DAT", [(None, None)], None, lambda _, __: None),

        ("PGT", [(None, None)], None, lambda _, __: None)
    ]

    # Generate prompts for each task
    for task, data_items, replacement_key, label_func in tasks_config:
        for item, label_source in data_items:
            # Prepare base prompt
            query = globals()[f"{task}_QUERY"]
            if replacement_key and item:
                query = query.replace(replacement_key, item)

            messages = [
                {"role": "system", "content": globals()[f"{task}_TASK_DESC"]},
            ]

            # Add user query for all tasks except PGT
            if task != "PGT":
                messages.append({"role": "user", "content": query})

            label = label_func(item, label_source)

            # Add base prompt
            prompt = tokennizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            prompt_wo_special_tokens = " ".join([m["content"] for m in messages])
            prompts["inputs"].append(prompt)
            prompts["labels"].append(label)
            prompts["tasks"].append(task)
            prompts["personas"].append(None)
            prompts["messages"].append(messages)
            prompts["inputs_wo_special_tokens"].append(prompt_wo_special_tokens)

            # Add persona variations if requested
            if (num_personas > 0) and (task != "RAT"):
                for persona in personas:
                    persona_prefix = f"You are {persona}. Use your creativity to complete the following writing task.\n\n"
                    persona_messages = [
                        {"role": "system", "content": persona_prefix + globals()[f"{task}_TASK_DESC"]}
                    ]

                    if task != "PGT":
                        persona_messages.append({"role": "user", "content": query})

                    persona_prompt = tokennizer.apply_chat_template(persona_messages, add_generation_prompt=True, tokenize=False)
                    persona_prompt_wo_special_tokens = " ".join([m["content"] for m in persona_messages])
                    prompts["inputs"].append(persona_prompt)
                    prompts["labels"].append(label)
                    prompts["tasks"].append(task)
                    prompts["personas"].append(persona)
                    prompts["messages"].append(persona_messages)
                    prompts["inputs_wo_special_tokens"].append(persona_prompt_wo_special_tokens)

    # Remove messages if not needed
    if not return_messages:
        prompts.pop("messages")

    return prompts