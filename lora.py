"""手写 LoRA，目标层为 Qwen2 的 q_proj 和 v_proj。"""
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """D17 手敲：在原线性层上叠加可训练的低秩更新。"""

    def __init__(self, base, r=8, alpha=16):
        """保留 base，初始化 A、B 和缩放系数。"""
        raise NotImplementedError("D17: LoRALinear.__init__")

    def forward(self, x_t):
        """返回原层与低秩分支的输出之和。"""
        raise NotImplementedError("D17: LoRALinear.forward")


def add_lora(model, r=8, alpha=16):
    assert r > 0, r
    for p in model.parameters():
        p.requires_grad = False
    for layer in model.model.layers:
        attn = layer.self_attn
        attn.q_proj = LoRALinear(attn.q_proj, r, alpha)
        attn.v_proj = LoRALinear(attn.v_proj, r, alpha)


@torch.no_grad()
def merge_lora(model):
    for layer in model.model.layers:
        attn = layer.self_attn
        for name in ("q_proj", "v_proj"):
            adapter = getattr(attn, name)
            adapter.base.weight.add_((adapter.lora_B @ adapter.lora_A) * adapter.scale)
            setattr(attn, name, adapter.base)
