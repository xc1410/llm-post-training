"""项目一 TRL GRPO 正式实验四卡并行队列（4, 5, 6, 7 号卡，避开 0 号卡，跑齐 A/B/C/D 四组对比 + E 组 RFT+GRPO）。"""
import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

PY = "/home/xc26/miniforge3/envs/dl/bin/python"


def now_str():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")


def run_step(name: str, cmd: list[str], gpu: str, log_dir: Path, lock: threading.Lock, qlog: Path):
    ok_file = log_dir / f"{name}.ok"
    log_file = log_dir / f"{name}.log"
    if ok_file.is_file():
        with lock:
            with qlog.open("a", encoding="utf-8") as qf:
                qf.write(f"{now_str()} [GPU {gpu}] 跳过已完成 {name}\n")
        return

    cmd_str = " ".join(cmd)
    with lock:
        with qlog.open("a", encoding="utf-8") as qf:
            qf.write(f"{now_str()} [GPU {gpu}] 开始 {name}: CUDA_VISIBLE_DEVICES={gpu} {cmd_str}\n")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with log_file.open("w", encoding="utf-8") as lf:
        lf.write(f"{now_str()} CUDA_VISIBLE_DEVICES={gpu} {cmd_str}\n")
        lf.flush()
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=False)
        lf.write(f"\n{now_str()} rc={proc.returncode}\n")

    if proc.returncode != 0:
        with lock:
            with qlog.open("a", encoding="utf-8") as qf:
                qf.write(f"{now_str()} [GPU {gpu}] 失败 {name} rc={proc.returncode} log={log_file}\n")
        raise RuntimeError(f"{name} failed (rc={proc.returncode})")

    ok_file.write_text(f"CUDA_VISIBLE_DEVICES={gpu} {cmd_str}\n", encoding="utf-8")
    with lock:
        with qlog.open("a", encoding="utf-8") as qf:
            qf.write(f"{now_str()} [GPU {gpu}] 完成 {name}\n")


def train_and_eval_group(
    tag: str,
    start_model: str,
    loss_type: str,
    fmt_bonus: str,
    gpu: str,
    steps: int,
    log_dir: Path,
    lock: threading.Lock,
    qlog: Path,
):
    ckpt = f"/data2/xc26/checkpoints/grpo_trl_{tag}_0.5b"
    step_jsonl = f"outputs/grpo_trl_{tag}_log.jsonl"
    work_dir = str(log_dir / f"work_{tag}")
    eval_jsonl = f"outputs/grpo_trl_{tag}_1319.jsonl"

    if not Path(ckpt).exists():
        run_step(
            f"train_{tag}",
            [
                PY, "-u", "grpo_trl.py", start_model, ckpt,
                "--work", work_dir,
                "--step-log", step_jsonl,
                "--loss-type", loss_type,
                "--format-bonus", fmt_bonus,
                "--max-steps", str(steps),
                "--dtype", "bf16",
            ],
            gpu,
            log_dir,
            lock,
            qlog,
        )
    run_step(
        f"eval_{tag}",
        [PY, "-u", "02_eval_gsm8k.py", ckpt, eval_jsonl, "1319", "--dtype", "fp32", "--batch-size", "64"],
        gpu,
        log_dir,
        lock,
        qlog,
    )
    run_step(
        f"fmt_{tag}",
        [PY, "-u", "format_stats.py", eval_jsonl],
        gpu,
        log_dir,
        lock,
        qlog,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="4,5,6,7", help="四张空闲显卡号（严禁包含 0）")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--log-dir", type=Path, default=Path("logs/grpo_20261218_formal"))
    a = p.parse_args()

    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    assert len(gpus) == 4 and "0" not in gpus, f"需要 4 张非 0 空卡，当前={gpus}"

    a.log_dir.mkdir(parents=True, exist_ok=True)
    Path("outputs").mkdir(parents=True, exist_ok=True)
    qlog = a.log_dir / "queue.log"
    lock = threading.Lock()
    errors = []

    sft_human = "/data2/xc26/checkpoints/sft_peft_merged_0.5b"
    sft_rft = "/data2/xc26/checkpoints/sft_peft_distill_merged_0.5b"
    base_05b = "/data/xc26/models/Qwen2.5-0.5B"

    plot_lock = threading.Lock()

    def refresh_curves(gpu: str, suffix: str):
        with plot_lock:
            specs = [
                f"{tag}=outputs/grpo_trl_{tag}_log.jsonl"
                for tag in ("A_sft_grpo", "B_base_grpo", "C_sft_nofmt", "D_sft_drgrpo", "E_rft_grpo")
                if Path(f"outputs/grpo_trl_{tag}_log.jsonl").is_file()
            ]
            if specs:
                run_step(
                    f"plot_curves_{suffix}",
                    [PY, "-u", "plot_grpo_curves.py", "--out", "docs/grpo_trl_curves.png", *specs],
                    gpu,
                    a.log_dir,
                    lock,
                    qlog,
                )

    def worker_0():
        try:
            # A 组：人工 SFT 冷启动 + GRPO + 0.1 格式分（与 DPO 同起点主对照）
            train_and_eval_group("A_sft_grpo", sft_human, "grpo", "0.1", gpus[0], a.steps, a.log_dir, lock, qlog)
            run_step(
                "compare_sft_vs_grpoA",
                [PY, "-u", "compare_preds.py", "outputs/sft_peft_merged_0.5b_1319.jsonl", "outputs/grpo_trl_A_sft_grpo_1319.jsonl"],
                gpus[0],
                a.log_dir,
                lock,
                qlog,
            )
            run_step(
                "compare_dpo_vs_grpoA",
                [PY, "-u", "compare_preds.py", "outputs/dpo_trl_merged_0.5b_1319.jsonl", "outputs/grpo_trl_A_sft_grpo_1319.jsonl"],
                gpus[0],
                a.log_dir,
                lock,
                qlog,
            )
            refresh_curves(gpus[0], "after_A")
            # E 组（同卡接力）：拒绝采样 RFT 冷启动 (48.07%) + GRPO
            train_and_eval_group("E_rft_grpo", sft_rft, "grpo", "0.1", gpus[0], a.steps, a.log_dir, lock, qlog)
            run_step(
                "compare_rft_vs_grpoE",
                [PY, "-u", "compare_preds.py", "outputs/sft_peft_distill_merged_0.5b_1319.jsonl", "outputs/grpo_trl_E_rft_grpo_1319.jsonl"],
                gpus[0],
                a.log_dir,
                lock,
                qlog,
            )
            refresh_curves(gpus[0], "after_E")
        except Exception as exc:
            errors.append(f"worker_0: {exc}")

    def worker_1():
        try:
            # B 组：0.5B Base 直接 GRPO（无冷启动对照）
            train_and_eval_group("B_base_grpo", base_05b, "grpo", "0.1", gpus[1], a.steps, a.log_dir, lock, qlog)
            run_step(
                "compare_base_vs_grpoB",
                [PY, "-u", "compare_preds.py", "outputs/base_a1201_1319.jsonl", "outputs/grpo_trl_B_base_grpo_1319.jsonl"],
                gpus[1],
                a.log_dir,
                lock,
                qlog,
            )
            refresh_curves(gpus[1], "after_B")
        except Exception as exc:
            errors.append(f"worker_1: {exc}")

    def worker_2():
        try:
            # C 组：SFT 冷启动 + 只给对错分（0 格式分对照）
            train_and_eval_group("C_sft_nofmt", sft_human, "grpo", "0.0", gpus[2], a.steps, a.log_dir, lock, qlog)
            run_step(
                "compare_sft_vs_nofmtC",
                [PY, "-u", "compare_preds.py", "outputs/sft_peft_merged_0.5b_1319.jsonl", "outputs/grpo_trl_C_sft_nofmt_1319.jsonl"],
                gpus[2],
                a.log_dir,
                lock,
                qlog,
            )
            refresh_curves(gpus[2], "after_C")
        except Exception as exc:
            errors.append(f"worker_2: {exc}")

    def worker_3():
        try:
            # D 组：SFT 冷启动 + Dr. GRPO（不除组标准差、按固定长度 512 归一化）
            train_and_eval_group("D_sft_drgrpo", sft_human, "dr_grpo", "0.1", gpus[3], a.steps, a.log_dir, lock, qlog)
            run_step(
                "compare_sft_vs_drgrpoD",
                [PY, "-u", "compare_preds.py", "outputs/sft_peft_merged_0.5b_1319.jsonl", "outputs/grpo_trl_D_sft_drgrpo_1319.jsonl"],
                gpus[3],
                a.log_dir,
                lock,
                qlog,
            )
            refresh_curves(gpus[3], "after_D")
        except Exception as exc:
            errors.append(f"worker_3: {exc}")

    with qlog.open("a", encoding="utf-8") as qf:
        qf.write(f"START {now_str()} GPUS={gpus} STEPS={a.steps}\n")

    threads = [
        threading.Thread(target=fn, name=f"w{idx}")
        for idx, fn in enumerate((worker_0, worker_1, worker_2, worker_3))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if errors:
        with qlog.open("a", encoding="utf-8") as qf:
            qf.write(f"FAILED {now_str()} errors={errors}\n")
        sys.exit(1)

    # 统一绘制训练曲线图
    specs = [
        f"{tag}=outputs/grpo_trl_{tag}_log.jsonl"
        for tag in ("A_sft_grpo", "B_base_grpo", "C_sft_nofmt", "D_sft_drgrpo", "E_rft_grpo")
        if Path(f"outputs/grpo_trl_{tag}_log.jsonl").is_file()
    ]
    run_step(
        "plot_curves",
        [PY, "-u", "plot_grpo_curves.py", "--out", "docs/grpo_trl_curves.png", *specs],
        gpus[0],
        a.log_dir,
        lock,
        qlog,
    )

    with qlog.open("a", encoding="utf-8") as qf:
        qf.write(f"ALL_DONE {now_str()}\n")
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
