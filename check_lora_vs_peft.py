"""用同一份非零 LoRA 权重对账手写实现与 PEFT 的完整模型输出。"""
import argparse

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM

from lora import add_lora


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", nargs="?", default="/data/xc26/models/Qwen2.5-0.5B")
    args = parser.parse_args()
    torch.manual_seed(1337)
    r, alpha = 8, 16
    targets = ("q_proj", "v_proj")

    manual = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float32)
    add_lora(manual, r=r, alpha=alpha)
    manual.eval()
    base = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float32)
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=r, lora_alpha=alpha,
                        target_modules=list(targets), lora_dropout=0.0, bias="none")
    peft = get_peft_model(base, config).eval()
    n_manual = sum(p.numel() for p in manual.parameters() if p.requires_grad)
    n_peft, _ = peft.get_nb_trainable_parameters()
    print("手写可训练参数", n_manual, "PEFT 可训练参数", n_peft)
    assert n_manual == n_peft == 540672, (n_manual, n_peft)

    ids_t = torch.tensor([[9707, 1879], [1879, 9707]])
    before_t = manual(input_ids=ids_t).logits
    pairs = zip(manual.model.layers, peft.get_base_model().model.layers, strict=True)
    for manual_layer, peft_layer in pairs:
        for name in targets:
            dst = getattr(manual_layer.self_attn, name)
            src = getattr(peft_layer.self_attn, name)
            a = src.lora_A["default"].weight
            b = src.lora_B["default"].weight
            b.normal_(mean=0.0, std=0.01)
            dst.lora_A.copy_(a)
            dst.lora_B.copy_(b)

    manual_t = manual(input_ids=ids_t).logits
    peft_t = peft(input_ids=ids_t).logits
    print("非零增量对手写 logits 的最大影响", (manual_t - before_t).abs().max().item())
    print("两种实现 logits 的最大绝对差", (manual_t - peft_t).abs().max().item())
    assert not torch.allclose(manual_t, before_t, atol=1e-4)
    assert torch.allclose(manual_t, peft_t, atol=1e-4, rtol=1e-5)
    print("LoRA 与 PEFT 对账通过")


if __name__ == "__main__":
    main()
