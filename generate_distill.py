"""用评测脚本的贪心生成给 GSM8K train 逐题生成教师解答。"""
import argparse
import fcntl
import json
import os
from importlib import import_module
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gsm8k_utils import extract_answer, gold_answer, is_correct, load_rows


generate_batch = import_module("02_eval_gsm8k").generate_batch
MODEL_DIR = "/data2/xc26/models/Qwen2.5-7B-Instruct"


def count_prefix(stream, rows, teacher, repair=False):
    """核对行号、题目和答案；中断留下的不完整末行可重新生成。"""
    stream.seek(0)
    n = 0
    while True:
        start = stream.tell()
        line = stream.readline()
        if not line:
            return n
        if not line.endswith(b"\n"):
            if not repair:
                raise ValueError("末行未写完")
            stream.seek(start)
            stream.truncate()
            return n
        record = json.loads(line)
        if n >= len(rows) or record["train_index"] != n or record["teacher"] != teacher:
            raise ValueError(f"第 {n} 行的序号或教师不匹配")
        if record["question"] != rows[n]["question"] or record["gold"] != gold_answer(rows[n]["answer"]):
            raise ValueError(f"第 {n} 行与训练集不匹配")
        response = record["response"]
        if not isinstance(response, str) or not 0 <= record["length"] <= 512:
            raise ValueError(f"第 {n} 行的回答格式错误")
        pred = extract_answer(response)
        if record["pred"] != pred or record["correct"] != is_correct(pred, record["gold"]):
            raise ValueError(f"第 {n} 行评分与教师回答不一致")
        n += 1


def run(args, rows):
    teacher = Path(MODEL_DIR).name
    final = args.output
    partial = Path(str(final) + ".partial")
    if final.exists():
        with final.open("rb") as f:
            n = count_prefix(f, rows, teacher)
        if n != len(rows):
            raise ValueError(f"已有正式输出行数异常：{n}")
        print("已完成", n, final)
        return

    with partial.open("a+b") as f:
        start = count_prefix(f, rows, teacher, repair=True)
        limit = min(args.stop_after, len(rows))
        print("已核对", start, "条；本次目标", limit, flush=True)
        if start < limit:
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("请用 CUDA_VISIBLE_DEVICES 指定一张 GPU")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
            tokenizer.padding_side = "left"
            model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to("cuda").eval()
            for i in range(start, limit, args.batch_size):
                batch = rows[i:min(i + args.batch_size, limit)]
                responses, lengths = generate_batch(model, tokenizer, [r["question"] for r in batch], "cuda")
                for j, (row, response, length) in enumerate(zip(batch, responses, lengths, strict=True)):
                    gold = gold_answer(row["answer"])
                    pred = extract_answer(response)
                    record = dict(train_index=i+j, teacher=teacher, question=row["question"], response=response,
                                  length=length, gold=gold, pred=pred, correct=is_correct(pred, gold))
                    f.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
                f.flush()
                os.fsync(f.fileno())
                print(i + len(batch), "/", len(rows), flush=True)
        n = count_prefix(f, rows, teacher)
        assert n == max(start, limit), (n, start, limit)
    if n == len(rows):
        partial.replace(final)
        print("已核对并保存", n, final)
    else:
        print("小样本已核对", n, partial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/distill_raw.jsonl"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--stop-after", type=int, default=7473)
    args = parser.parse_args()
    if args.batch_size <= 0 or not 1 <= args.stop_after <= 7473:
        parser.error("batch-size 必须为正，stop-after 范围为 1–7473")
    rows = load_rows("data/gsm8k_train.jsonl")
    assert len(rows) == 7473, len(rows)
    with Path(str(args.output) + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, rows)


if __name__ == "__main__":
    main()
