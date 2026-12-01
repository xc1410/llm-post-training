"""D18：用手写 LoRA 在 GSM8K 的人工解答上做一轮 SFT。"""
import argparse
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from gsm8k_utils import build_example, clean_answer, collate, load_rows
from lora import add_lora, merge_lora


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("out_dir")
    parser.add_argument("max_steps", type=int)
    args = parser.parse_args()
    batch_size = 8
    train_rows = load_rows("data/gsm8k_train.jsonl")
    assert len(train_rows) == 7473, len(train_rows)
    steps_per_epoch = (len(train_rows) + batch_size - 1) // batch_size
    if not 1 <= args.max_steps <= steps_per_epoch:
        parser.error(f"步数范围为 1–{steps_per_epoch}（一轮）")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1337)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float32)
    add_lora(model)
    model = model.to(device).train()
    examples = [build_example(tokenizer, row["question"], clean_answer(row["answer"]))
                for row in train_rows]
    order = list(range(len(examples)))
    random.Random(1337).shuffle(order)
    print(len(examples), order[:5])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    start = time.perf_counter()
    for step in range(args.max_steps):
        batch = [examples[i] for i in order[step*batch_size:(step+1)*batch_size]]
        input_ids_t, labels_t, attention_mask_t = collate(batch)
        input_ids_t = input_ids_t.to(device)
        labels_t = labels_t.to(device)
        attention_mask_t = attention_mask_t.to(device)
        logits_t = model(input_ids=input_ids_t, attention_mask=attention_mask_t, use_cache=False).logits
        loss_t = F.cross_entropy(logits_t[:, :-1, :].reshape(-1, logits_t.shape[2]),
                                 labels_t[:, 1:].reshape(-1), ignore_index=-100)
        optimizer.zero_grad()
        loss_t.backward()
        optimizer.step()
        if step % 50 == 0 or step == args.max_steps - 1:
            peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0
            print(step, loss_t.item(), time.perf_counter() - start, peak_gb, flush=True)

    merge_lora(model)
    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print("存好了", args.out_dir)


if __name__ == "__main__":
    main()
