"""从合并的 SFT 模型采四次，保留每题第一对有效的正负回答。"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gsm8k_utils import build_prompt, extract_answer, gold_answer, is_correct, load_rows


@torch.inference_mode()
def sample_batch(model, tokenizer, rows, start):
    torch.manual_seed(1337 + start)
    prompts = [build_prompt(tokenizer, row["question"]) for row in rows for _ in range(4)]
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")
    generated = model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.8,
                               top_k=0, top_p=1.0, repetition_penalty=1.0,
                               eos_token_id=[151645, 151643], pad_token_id=151643)
    answers = generated[:, inputs.input_ids.shape[1]:]
    lengths = (answers != 151643).sum(dim=1).tolist()
    texts = tokenizer.batch_decode(answers, skip_special_tokens=True)
    records = []
    for i, row in enumerate(rows):
        right, wrong = [], []
        gold = gold_answer(row["answer"])
        clipped = 0
        for j in range(4 * i, 4 * i + 4):
            if lengths[j] == 512:
                clipped += 1
            elif is_correct(extract_answer(texts[j]), gold):
                right.append(texts[j])
            else:
                wrong.append(texts[j])
        pair = None
        if right and wrong:
            pair = {"question": row["question"], "chosen": right[0], "rejected": wrong[0]}
        records.append({"question": row["question"], "pair": pair, "correct": len(right), "truncated": clipped})
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--journal", type=Path, required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--expand-to", type=int)
    p.add_argument("--minimum", type=int, default=0)
    p.add_argument("--batch", type=int, default=16, help="每批题数，每题采四条")
    a = p.parse_args()
    train = load_rows("data/gsm8k_train.jsonl")
    limit = a.expand_to or a.n
    assert 0 < a.n <= limit <= len(train) and a.batch > 0
    if a.output.exists():
        raise FileExistsError(a.output)
    a.journal.mkdir(parents=True, exist_ok=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    model = tokenizer = None
    records, pairs = [], []
    target = a.n
    while len(records) < target:
        start = len(records)
        stop = min(start + a.batch, target)
        part = a.journal / f"batch_{start:04d}.json"
        if part.exists():
            saved = json.loads(part.read_text())
            assert saved["model"] == str(a.model.resolve())
            batch = saved["records"]
            assert 0 < len(batch) <= stop - start
        else:
            if model is None:
                assert torch.cuda.device_count() == 1
                tokenizer = AutoTokenizer.from_pretrained(a.model, padding_side="left")
                model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to("cuda").eval()
            batch = sample_batch(model, tokenizer, train[start:stop], start)
            saved = {"model": str(a.model.resolve()), "records": batch}
            tmp = part.with_suffix(".partial")
            tmp.write_text(json.dumps(saved, ensure_ascii=False))
            tmp.replace(part)
        assert [r["question"] for r in batch] == [r["question"] for r in train[start:start + len(batch)]]
        records.extend(batch)
        pairs.extend(r["pair"] for r in batch if r["pair"] is not None)
        print(f"questions={len(records)} samples={len(records)*4} pairs={len(pairs)}", flush=True)
        if len(records) == target and len(pairs) < a.minimum:
            target = limit
    assert len(pairs) >= a.minimum, (len(pairs), a.minimum)
    tmp = a.output.with_suffix(".partial")
    with tmp.open("w") as f:
        for row in pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(a.output)
    print(f"questions={len(records)} right={sum(r['correct'] for r in records)} truncated={sum(r['truncated'] for r in records)} pairs={len(pairs)} output={a.output}", flush=True)


if __name__ == "__main__":
    main()
