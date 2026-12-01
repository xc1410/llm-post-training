"""用同一份提示词和评分规则评测 GSM8K。"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gsm8k_utils import build_prompt, extract_answer, gold_answer, is_correct, load_rows


def check_scoring():
    assert extract_answer("She makes 9 * 2 = $18 every day.") == "18"
    assert extract_answer("The total is 1,234 apples.") == "1234"
    assert extract_answer(r"So the answer is \boxed{72}. Check: 70+2") == "72"
    assert extract_answer("It drops to -5 degrees.") == "-5"
    assert extract_answer("I do not know.") is None
    assert is_correct("3.50", "3.5") and not is_correct(None, "18") and not is_correct("17", "18")


@torch.inference_mode()
def generate_batch(model, tokenizer, questions, device):
    prompts = [build_prompt(tokenizer, question) for question in questions]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    out_ids = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=512,
        do_sample=False,
        repetition_penalty=1.0,
        eos_token_id=[151645, 151643],
        pad_token_id=151643,
    )
    new_ids = out_ids[:, inputs["input_ids"].shape[1]:]
    responses = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
    lengths = (new_ids != 151643).sum(dim=1).tolist()
    return responses, lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("out_path", type=Path)
    parser.add_argument("num_questions", type=int, nargs="?", default=1319)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1 or not 1 <= args.num_questions <= 1319:
        parser.error("batch-size 必须为正数，题数范围为 1–1319")

    check_scoring()
    test_rows = load_rows("data/gsm8k_test.jsonl")
    assert len(test_rows) == 1319, len(test_rows)
    assert gold_answer(test_rows[0]["answer"]) == "18"
    test_rows = test_rows[:args.num_questions]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype).to(device).eval()
    print(f"模型 {args.model_dir}，精度 {args.dtype}，batch {args.batch_size}，设备 {device}")
    results = []
    start = time.perf_counter()
    for i in range(0, len(test_rows), args.batch_size):
        rows = test_rows[i:i + args.batch_size]
        responses, lengths = generate_batch(model, tokenizer, [row["question"] for row in rows], device)
        for row, response, length in zip(rows, responses, lengths):
            pred = extract_answer(response)
            gold = gold_answer(row["answer"])
            results.append(dict(question=row["question"], response=response, pred=pred, gold=gold,
                                correct=is_correct(pred, gold), length=length))
        print(len(results), "/", len(test_rows), time.perf_counter() - start, flush=True)

    n = len(results)
    correct = sum(row["correct"] for row in results)
    print(f"准确率 {correct}/{n} = {correct/n:.3%}")
    print(f"平均回答长度 {sum(row['length'] for row in results)/n:.3f} token")
    print("写满 512 token", sum(row["length"] == 512 for row in results))
    with args.out_path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
