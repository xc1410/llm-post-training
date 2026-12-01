"""手写 LoRA，目标层为 Qwen2 的 q_proj 和 v_proj。"""
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """D17 手敲：在原线性层上叠加可训练的低秩更新。"""

    def __init__(self, base, r=8, alpha=16):
        """保留 base，初始化 A、B 和缩放系数。"""
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.zeros((r, base.in_features)))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r)))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        self.scale = alpha / r

    def forward(self, x_t):
        """返回原层与低秩分支的输出之和。"""
        low_rank_t=x_t@self.lora_A.T
        dela_t=low_rank_t@self.lora_B.T
        return self.base(x_t)+dela_t*self.scale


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
