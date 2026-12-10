"""用 PEFT 在人工或教师解答上做一轮回答区间 SFT。"""
import argparse
import math
import random
import tempfile
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from gsm8k_utils import build_example, clean_answer, collate, load_rows


def save_merged(model, tokenizer, output):
    """先写同一文件系统内的临时目录，保存成功后才发布。"""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        ready = Path(staging) / "merged"
        merged = model.merge_and_unload(safe_merge=True)
        merged.save_pretrained(ready)
        tokenizer.save_pretrained(ready)
        assert (ready / "config.json").is_file() and any(ready.glob("*.safetensors"))
        ready.rename(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("output", type=Path)
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--micro-batch", type=int, default=2)
    a = p.parse_args()
    if a.output.exists() or not 1 <= a.micro_batch <= 8:
        p.error("检查输出目录和微批大小")
    torch.manual_seed(1337)
    rows = load_rows(a.data)
    order = list(range(len(rows)))
    random.Random(1337).shuffle(order)
    steps = math.ceil(len(order) / 8)
    if a.max_steps is not None:
        assert 1 <= a.max_steps <= steps
        steps = a.max_steps
    assert steps > 0 and torch.cuda.device_count() == 1
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    dtype = torch.float32 if a.dtype == "fp32" else torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype)
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                            lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
    model = model.to("cuda").train()
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    print(f"model={a.model} data={a.data} rows={len(rows)} dtype={a.dtype} batch=8 micro={a.micro_batch} steps={steps}", flush=True)
    start = time.perf_counter()
    for step in range(steps):
        examples = []
        for idx in order[step * 8:(step + 1) * 8]:
            row = rows[idx]
            answer = row["response"] if "response" in row else clean_answer(row["answer"])
            examples.append(build_example(tokenizer, row["question"], answer))
        tokens = sum(sum(t != -100 for t in labels[1:]) for _, labels in examples)
        assert tokens > 0
        optimizer.zero_grad()
        total_loss = 0.0
        for i in range(0, len(examples), a.micro_batch):
            ids, labels, mask = collate(examples[i:i + a.micro_batch])
            weight = (labels[:, 1:] != -100).sum().item() / tokens
            loss = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=labels.cuda(),
                         use_cache=False).loss * weight
            assert torch.isfinite(loss).item(), (step, loss.item())
            loss.backward()
            total_loss += loss.item()
        optimizer.step()
        if step % 50 == 0 or step + 1 == steps:
            print(f"step={step+1}/{steps} loss={total_loss:.6f} seconds={time.perf_counter()-start:.2f}", flush=True)
    model.eval()
    save_merged(model, tokenizer, a.output)
    print(f"saved={a.output} dtype={a.dtype} peak_GB={torch.cuda.max_memory_allocated()/1e9:.3f} seconds={time.perf_counter()-start:.2f}", flush=True)


if __name__ == "__main__":
    main()
