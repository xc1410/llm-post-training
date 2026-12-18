"""绘制 GRPO 各组实验的四条训练曲线（奖励、训练采样准确率、回答长度、KL，10 步滑动平均），并统计零方差组占比。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gsm8k_utils import load_rows

PALETTE = {
    "A_sft_grpo": "#2a78d6",
    "B_base_grpo": "#8c8c8c",
    "C_sft_nofmt": "#2ca02c",
    "D_sft_drgrpo": "#eb6834",
    "E_rft_grpo": "#9467bd",
}


def smooth_10(values: list[float]) -> list[float]:
    return [sum(values[max(0, j - 9) : j + 1]) / len(values[max(0, j - 9) : j + 1]) for j in range(len(values))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("docs/grpo_trl_curves.png"))
    p.add_argument("specs", nargs="+", help="格式：标签=jsonl路径")
    a = p.parse_args()

    keys = ["reward", "acc", "length", "kl"]
    titles = ["Reward (10-step MA)", "Train Sample Acc", "Response Length (tokens)", "KL to Reference"]
    fallback_colors = ["#2a78d6", "#eb6834", "#2ca02c", "#8c8c8c", "#9467bd", "#d62728"]

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.8))
    for idx, spec in enumerate(a.specs):
        label, path_str = spec.split("=", 1)
        records = load_rows(path_str)
        assert len(records) > 0, path_str
        total_groups = sum(r.get("n_groups", 4) for r in records)
        zero_groups = sum(r["zero_groups"] for r in records)
        first50 = records[: min(50, len(records))]
        last50 = records[-min(50, len(records)) :]
        z_first = sum(r["zero_groups"] for r in first50) / sum(r.get("n_groups", 4) for r in first50)
        z_last = sum(r["zero_groups"] for r in last50) / sum(r.get("n_groups", 4) for r in last50)
        max_clip = max(r.get("clip_ratio", 0.0) for r in records)
        print(
            f"[{label}] steps={len(records)} zero_group_rate={zero_groups}/{total_groups} ({zero_groups/total_groups:.2%}, "
            f"first50={z_first:.2%}, last50={z_last:.2%}) max_clip_ratio={max_clip:.4f} "
            f"reward_start10={sum(r['reward'] for r in records[:10])/min(10,len(records)):.3f} "
            f"reward_end10={sum(r['reward'] for r in records[-10:])/min(10,len(records)):.3f}"
        )

        steps = [r["step"] for r in records]
        color = PALETTE.get(label, fallback_colors[idx % len(fallback_colors)])
        for i, key in enumerate(keys):
            vals = [float(r[key]) for r in records]
            axes[i].plot(steps, smooth_10(vals), color=color, linewidth=1.9, label=label)

    for i in range(4):
        axes[i].set_title(titles[i], fontsize=10.5)
        axes[i].set_xlabel("Step")
        axes[i].grid(color="#e0e0e0", linewidth=0.8)
        axes[i].legend(fontsize=8)

    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=140)
    print(f"已保存曲线图 {a.out}")


if __name__ == "__main__":
    main()
