"""0.5B Base 的固定四样本基线，逐题输出沿用零样本格式。"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gsm8k_utils import SYSTEM, SUFFIX, clean_answer, extract_answer, gold_answer, is_correct, load_rows


EXAMPLES = [
    [
        "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
        "Natalia sold 48/2 = 24 clips in May.\nNatalia sold 48+24 = 72 clips altogether in April and May.\nThe final answer is \\boxed{72}."
    ],
    [
        "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
        "Weng earns 12/60 = $0.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = $10.\nThe final answer is \\boxed{10}."
    ],
    [
        "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?",
        "In the beginning, Betty has only 100 / 2 = $50.\nBetty's grandparents gave her 15 * 2 = $30.\nThis means, Betty needs 100 - 50 - 30 - 15 = $5 more.\nThe final answer is \\boxed{5}."
    ],
    [
        "Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of the remaining pages tomorrow, how many pages should she read?",
        "Maila read 12 x 2 = 24 pages today.\nSo she was able to read a total of 12 + 24 = 36 pages since yesterday.\nThere are 120 - 36 = 84 pages left to be read.\nSince she wants to read half of the remaining pages tomorrow, then she should read 84/2 = 42 pages.\nThe final answer is \\boxed{42}."
    ]
]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=1319)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    assert torch.cuda.device_count() == 1 and 0 < a.count <= 1319
    train = load_rows("data/gsm8k_train.jsonl")
    test = load_rows("data/gsm8k_test.jsonl")
    assert EXAMPLES == [[r["question"], clean_answer(r["answer"])] for r in train[:4]]
    assert not {q for q, _ in EXAMPLES} & {r["question"] for r in test}
    if a.output.exists():
        raise FileExistsError(a.output)
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to("cuda").eval()
    prefix = [{"role": "system", "content": SYSTEM}]
    for question, answer in EXAMPLES:
        prefix.extend([{"role": "user", "content": question + SUFFIX}, {"role": "assistant", "content": answer}])
    scratch = a.output.with_suffix(a.output.suffix + ".partial")
    correct = 0
    with scratch.open("w") as f:
        for i in range(0, a.count, a.batch):
            batch = test[i:min(a.count, i+a.batch)]
            prompts = [tok.apply_chat_template(prefix + [{"role":"user", "content": r["question"] + SUFFIX}],
                                               tokenize=False, add_generation_prompt=True) for r in batch]
            inputs = tok(prompts, padding=True, return_tensors="pt").to("cuda")
            ids = model.generate(**inputs, max_new_tokens=512, do_sample=False, repetition_penalty=1.0,
                                 eos_token_id=[151645, 151643], pad_token_id=151643)
            ids = ids[:, inputs.input_ids.shape[1]:]
            for row, text, length in zip(batch, tok.batch_decode(ids, skip_special_tokens=True),
                                         (ids != 151643).sum(dim=1).tolist(), strict=True):
                pred, gold = extract_answer(text), gold_answer(row["answer"])
                hit = is_correct(pred, gold)
                record = dict(question=row["question"], response=text, pred=pred, gold=gold, correct=hit, length=length)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                correct += hit
            print(i+len(batch), "/", a.count, flush=True)
    scratch.replace(a.output)
    print(f"four_shot correct={correct}/{a.count} accuracy={correct/a.count:.3%}")


if __name__ == "__main__":
    main()
