"""用 TRL 1.14.2 的 GRPOTrainer 在 GSM8K 上训练 0.5B 模型（支持 GRPO / Dr. GRPO、格式奖励开关与逐题组统计）。"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from gsm8k_utils import build_prompt, extract_answer, gold_answer, is_correct, load_rows
from sft_peft import save_merged


def score_response(response: str, gold: str, format_bonus: float = 0.1) -> tuple[float, bool, bool]:
    """与评测同尺子的规则奖励：答对 +1.0，含 \\boxed{ 再加 format_bonus（封顶 1+format_bonus，防重复刷分）。"""
    pred = extract_answer(response)
    correct = bool(is_correct(pred, gold))
    has_box = ("\\boxed{" in response)
    r = float(correct) + float(format_bonus) * float(has_box)
    return r, correct, has_box


def check_reward_cases():
    """开训前先过参考项目拆解第五节的 6 类刁钻奖励用例。"""
    # 1. 答对且格式对
    assert score_response("Step 1...\nThe final answer is \\boxed{72}.", "72", 0.1)[0] == 1.1
    # 2. 答对但无 \boxed{}
    assert score_response("Step 1... so the answer is 72.", "72", 0.1)[0] == 1.0
    # 3. 两个 \boxed{}（与评测 extract_answer 口径严格一致：取最后一个 \boxed{}）
    r_wrong_last, c_wl, _ = score_response("First \\boxed{72}, wait \\boxed{71}.", "72", 0.1)
    r_right_last, c_rl, _ = score_response("First \\boxed{71}, correction \\boxed{72}.", "72", 0.1)
    assert (not c_wl and abs(r_wrong_last - 0.1) < 1e-6) and (c_rl and abs(r_right_last - 1.1) < 1e-6)
    # 4. 数值等价的不同写法：72.0、1,000、$72
    assert score_response("\\boxed{72.0}", "72", 0.1)[0] == 1.1
    assert score_response("\\boxed{1,000}", "1000", 0.1)[0] == 1.1
    assert score_response("\\boxed{$72}", "72", 0.1)[0] == 1.1
    # 5. 被截断未写出答案
    assert score_response("Let us compute step by step: x + y =", "72", 0.1)[0] == 0.0
    # 6. 同一个 \boxed{72} 重复写十遍 -> 仍然封顶 1.1 分，不会像连加正则那样刷出 >1.1 的分
    repeated = " ".join(["\\boxed{72}"] * 10)
    assert score_response(repeated, "72", 0.1)[0] == 1.1
    # 无格式分模式
    assert score_response("The final answer is \\boxed{72}.", "72", 0.0)[0] == 1.0
    assert score_response("Wrong \\boxed{71}.", "72", 0.0)[0] == 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", help="起步模型目录（SFT 合并模型或 Base）")
    p.add_argument("output", type=Path, help="训练后合并权重的保存目录")
    p.add_argument("--work", type=Path, required=True, help="TRL 临时工作目录")
    p.add_argument("--step-log", type=Path, required=True, help="每步训练曲线 JSONL 路径")
    p.add_argument("--loss-type", choices=["grpo", "dr_grpo"], default="grpo")
    p.add_argument("--format-bonus", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--prompts-per-step", type=int, default=4)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    a = p.parse_args()

    if a.output.exists():
        raise FileExistsError(a.output)
    assert torch.cuda.device_count() == 1, "请用 CUDA_VISIBLE_DEVICES 指定单卡"

    check_reward_cases()

    train_rows = load_rows("data/gsm8k_train.jsonl")
    random.Random(1337).shuffle(train_rows)
    needed_questions = a.max_steps * a.prompts_per_step
    assert needed_questions <= len(train_rows), (needed_questions, len(train_rows))

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 151643

    dataset_rows = [
        {
            "prompt": build_prompt(tok, r["question"]),
            "gold": gold_answer(r["answer"]),
        }
        for r in train_rows[:needed_questions]
    ]
    # 确认预渲染 prompt 含且仅含一次 system 起始标记
    assert dataset_rows[0]["prompt"].count("<|im_start|>system") == 1

    total_completions_per_step = a.prompts_per_step * a.num_generations
    assert total_completions_per_step % a.micro_batch == 0
    grad_accum = total_completions_per_step // a.micro_batch
    scale_rewards = "group" if a.loss_type == "grpo" else "none"

    torch.manual_seed(1337)
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype)
    model.generation_config.eos_token_id = [151645, 151643]
    model.generation_config.pad_token_id = 151643
    model.generation_config.repetition_penalty = 1.0

    rollout_records = []
    start_time = time.perf_counter()

    def gsm8k_reward_func(prompts, completions, gold, **kwargs):
        texts = [c if isinstance(c, str) else c[0]["content"] for c in completions]
        assert len(texts) == len(gold), (len(texts), len(gold))
        rewards, corrects, boxes = [], [], []
        for txt, g in zip(texts, gold):
            r, c, b = score_response(txt, g, a.format_bonus)
            rewards.append(r)
            corrects.append(c)
            boxes.append(b)
        G = a.num_generations
        n_groups = len(rewards) // G
        zero_groups = sum(
            len(set(round(x, 4) for x in rewards[i * G : (i + 1) * G])) == 1
            for i in range(n_groups)
        )
        rollout_records.append(
            {
                "rollout_idx": len(rollout_records),
                "n_completions": len(rewards),
                "n_groups": n_groups,
                "zero_groups": zero_groups,
                "reward": sum(rewards) / len(rewards),
                "acc": sum(corrects) / len(corrects),
                "boxed_rate": sum(boxes) / len(boxes),
                "elapsed_s": round(time.perf_counter() - start_time, 2),
            }
        )
        return rewards

    config = GRPOConfig(
        output_dir=str(a.work),
        per_device_train_batch_size=a.micro_batch,
        gradient_accumulation_steps=grad_accum,
        num_generations=a.num_generations,
        max_completion_length=512,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        loss_type=a.loss_type,
        scale_rewards=scale_rewards,
        beta=a.beta,
        epsilon=0.2,
        num_iterations=1,
        learning_rate=a.lr,
        lr_scheduler_type="constant",
        optim="adamw_torch",
        max_grad_norm=1.0,
        max_steps=a.max_steps,
        bf16=(a.dtype == "bf16"),
        fp16=False,
        gradient_checkpointing=True,
        logging_first_step=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        shuffle_dataset=False,
        seed=1337,
    )
    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )

    print(
        f"GRPO 启动 model={a.model} loss_type={a.loss_type} scale_rewards={scale_rewards} "
        f"format_bonus={a.format_bonus} beta={a.beta} lr={a.lr} steps={a.max_steps} "
        f"prompts/step={a.prompts_per_step} G={a.num_generations} micro={a.micro_batch} accum={grad_accum} dtype={a.dtype}",
        flush=True,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=gsm8k_reward_func,
        args=config,
        train_dataset=Dataset.from_list(dataset_rows),
        peft_config=lora,
        processing_class=tok,
    )
    trainer.train()

    step_logs = [entry for entry in trainer.state.log_history if "loss" in entry]
    assert len(step_logs) == a.max_steps, (len(step_logs), a.max_steps)

    a.step_log.parent.mkdir(parents=True, exist_ok=True)
    merged_records = []
    with a.step_log.open("w", encoding="utf-8") as lf:
        for idx, trl_rec in enumerate(step_logs):
            ro = rollout_records[idx] if idx < len(rollout_records) else {}
            length_val = trl_rec.get(
                "completions/mean_length",
                trl_rec.get("completion_length", 0.0),
            )
            kl_val = trl_rec.get("kl", 0.0)
            rec = {
                "step": idx,
                "reward": float(ro.get("reward", trl_rec.get("reward", 0.0))),
                "acc": float(ro.get("acc", 0.0)),
                "boxed_rate": float(ro.get("boxed_rate", 0.0)),
                "length": float(length_val),
                "zero_groups": int(ro.get("zero_groups", 0)),
                "n_groups": int(ro.get("n_groups", a.prompts_per_step)),
                "kl": float(kl_val),
                "entropy": float(trl_rec.get("entropy", 0.0)),
                "clip_ratio": float(trl_rec.get("clip_ratio/region_mean", 0.0)),
                "loss": float(trl_rec["loss"]),
                "seconds": float(ro.get("elapsed_s", 0.0)),
            }
            assert math.isfinite(rec["loss"]) and math.isfinite(rec["kl"]), rec
            merged_records.append(rec)
            lf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 校验第 0 步 LoRA B=0 时策略与冻结基座一致，KL 应接近 0
    assert abs(merged_records[0]["kl"]) < 1e-4, merged_records[0]

    total_time = time.perf_counter() - start_time
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    save_merged(trainer.accelerator.unwrap_model(trainer.model).eval(), tok, a.output)

    zero_frac = sum(r["zero_groups"] for r in merged_records) / sum(r["n_groups"] for r in merged_records)
    print(
        f"saved={a.output} steps={len(merged_records)} step0_kl={merged_records[0]['kl']:.6e} "
        f"last_kl={merged_records[-1]['kl']:.6f} first10_reward={sum(r['reward'] for r in merged_records[:10])/min(10,len(merged_records)):.4f} "
        f"last10_reward={sum(r['reward'] for r in merged_records[-10:])/min(10,len(merged_records)):.4f} "
        f"zero_group_rate={zero_frac:.3%} peak_GB={peak_gb:.3f} seconds={total_time:.2f} "
        f"sec_per_step={total_time/len(merged_records):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
