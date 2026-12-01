"""GSM8K 评测与训练共用的数据处理。"""
import json
import re

import torch


SYSTEM = "You are a helpful assistant."
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def gold_answer(answer_text):
    return answer_text.split("####")[-1].strip().replace(",", "")


def extract_answer(text):
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        text = boxed[-1]
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if not numbers:
        return None
    return numbers[-1]


def is_correct(pred, gold):
    return pred is not None and abs(float(pred) - float(gold)) < 1e-6


def build_prompt(tokenizer, question):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question + SUFFIX},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def clean_answer(answer_text):
    steps, final = answer_text.split("####")
    steps = re.sub(r"<<[^>]*>>", "", steps).strip()
    return steps + "\nThe final answer is \\boxed{" + final.strip().replace(",", "") + "}."


def build_example(tokenizer, question, response):
    prompt_ids=tokenizer(build_prompt(tokenizer,question))["input_ids"]
    response_ids=tokenizer(response+"<|im_end|>")["input_ids"]
    labels=[-100]*len(prompt_ids)+response_ids
    input_ids=prompt_ids+response_ids
    return input_ids,labels


def collate(examples, pad_id=151643):
    max_len = max(len(input_ids) for input_ids, _ in examples)
    shape = (len(examples), max_len)
    input_ids_t = torch.full(shape, pad_id, dtype=torch.long)
    labels_t = torch.full(shape, -100, dtype=torch.long)
    attention_mask_t = torch.zeros(shape, dtype=torch.long)
    for i, (input_ids, labels) in enumerate(examples):
        assert len(input_ids) == len(labels), (i, len(input_ids), len(labels))
        length = len(input_ids)
        input_ids_t[i, :length] = torch.tensor(input_ids)
        labels_t[i, :length] = torch.tensor(labels)
        attention_mask_t[i, :length] = 1
    return input_ids_t, labels_t, attention_mask_t
