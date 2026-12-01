"""D16：样本边界、右填充和错位交叉熵检查。"""
import argparse

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from gsm8k_utils import build_example, build_prompt, clean_answer, collate, load_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", nargs="?", default="/data/xc26/models/Qwen2.5-0.5B")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    train_rows = load_rows("data/gsm8k_train.jsonl")
    assert len(train_rows) == 7473, len(train_rows)
    row = train_rows[0]
    response = clean_answer(row["answer"])
    print(response)
    assert response == (
        "Natalia sold 48/2 = 24 clips in May.\n"
        "Natalia sold 48+24 = 72 clips altogether in April and May.\n"
        "The final answer is \\boxed{72}."
    )
    input_ids, labels = build_example(tokenizer, row["question"], response)
    n_prompt = len(tokenizer(build_prompt(tokenizer, row["question"]))["input_ids"])
    response_ids = tokenizer(response + "<|im_end|>")["input_ids"]
    print(len(input_ids), n_prompt, len(input_ids) - n_prompt)
    print(input_ids[n_prompt-3:n_prompt+3], labels[n_prompt-3:n_prompt+3])
    assert len(input_ids) == len(labels)
    assert input_ids[:n_prompt] == tokenizer(build_prompt(tokenizer, row["question"]))["input_ids"]
    assert labels[:n_prompt] == [-100] * n_prompt
    assert labels[n_prompt:] == input_ids[n_prompt:] == response_ids
    assert input_ids[-1] == 151645, input_ids[-1]

    examples = [build_example(tokenizer, item["question"], clean_answer(item["answer"]))
                for item in train_rows]
    lengths = sorted(len(example[0]) for example in examples)
    print(len(examples), lengths[-1], lengths[len(lengths)//2], sum(n > 384 for n in lengths))
    assert lengths[-1] <= 512, lengths[-1]
    input_ids_t, labels_t, attention_mask_t = collate(examples[:2])
    print(input_ids_t.shape, attention_mask_t.sum(dim=1))
    assert input_ids_t.shape == (2, 122), input_ids_t.shape
    assert attention_mask_t.sum(dim=1).tolist() == [122, 114]
    assert (labels_t[attention_mask_t == 0] == -100).all()
    assert (input_ids_t[attention_mask_t == 0] == tokenizer.pad_token_id).all()

    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float32).eval()
    with torch.no_grad():
        out = model(input_ids=input_ids_t, attention_mask=attention_mask_t, labels=labels_t)
        logits_t = out.logits
        loss_t = F.cross_entropy(logits_t[:, :-1, :].reshape(-1, logits_t.shape[2]),
                                 labels_t[:, 1:].reshape(-1), ignore_index=-100)
        hf_loss_t = out.loss
    diff = abs(loss_t.item() - hf_loss_t.item())
    print(logits_t.shape, loss_t.item(), hf_loss_t.item(), "绝对差", diff)
    assert diff < 1e-5, diff
    print("SFT 数据全过")


if __name__ == "__main__":
    main()
