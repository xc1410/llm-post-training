"""D17：用 0.5B Base 的 CPU fp32 前向检查手写 LoRA。"""
import argparse

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from lora import LoRALinear, add_lora, merge_lora


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", nargs="?", default="/data/xc26/models/Qwen2.5-0.5B")
    args = parser.parse_args()
    torch.manual_seed(1337)
    base = nn.Linear(896, 896)
    base.requires_grad_(False)
    lora = LoRALinear(base)
    x_t = torch.randn((2, 5, 896))
    assert torch.equal(lora(x_t), base(x_t))
    n_train = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    print("单层可训练参数", n_train)
    assert n_train == 8 * (896 + 896), n_train

    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float32).eval()
    ids_t = torch.tensor([[9707, 1879]])
    before_t = model(ids_t).logits
    add_lora(model)
    after_t = model(ids_t).logits
    assert torch.equal(before_t, after_t)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("全模型可训练参数", n_train)
    assert n_train == 540672, n_train

    for layer in model.model.layers:
        for adapter in (layer.self_attn.q_proj, layer.self_attn.v_proj):
            adapter.lora_B.add_(torch.randn_like(adapter.lora_B) * 0.01)
    changed_t = model(ids_t).logits
    merge_lora(model)
    merged_t = model(ids_t).logits
    print("合并前后最大绝对差", (merged_t - changed_t).abs().max().item())
    assert not torch.allclose(changed_t, before_t, atol=1e-4) and torch.allclose(merged_t, changed_t, atol=1e-4)
    assert sum(p.numel() for p in model.parameters()) == 494032768
    print("LoRA 全过")


if __name__ == "__main__":
    main()
