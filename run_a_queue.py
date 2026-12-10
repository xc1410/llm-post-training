"""工作日卡 01 的 A4 顺序队列。失败时退出，复跑时核对已完成步骤。"""
import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from gsm8k_utils import extract_answer, gold_answer, is_correct, load_rows


CHECKPOINTS = Path("/data2/xc26/checkpoints")
BASE05 = "/data/xc26/models/Qwen2.5-0.5B"
BASE15 = "/data2/xc26/models/Qwen2.5-1.5B"
TRAIN = "data/gsm8k_train.jsonl"
KEPT = "data/distill_kept.jsonl"
MATCHED = "data/distill_human_matched_peft.jsonl"
PAIRS = "data/dpo_pairs.jsonl"
BASE_PREDS = "outputs/base_a1201_1319.jsonl"


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def check_model(path):
    folder = Path(path)
    assert (folder / "config.json").is_file() and (folder / "tokenizer_config.json").is_file()
    assert any(folder.glob("*.safetensors")), folder
    for index in folder.glob("*.safetensors.index.json"):
        assert all((folder / shard).is_file() for shard in json.loads(index.read_text())["weight_map"].values())


def check_predictions(path, count=1319):
    rows = load_rows(path)
    test = load_rows("data/gsm8k_test.jsonl")[:count]
    assert len(rows) == len(test) == count
    for r, source in zip(rows, test, strict=True):
        assert r["question"] == source["question"] and r["gold"] == gold_answer(source["answer"])
        assert r["pred"] == extract_answer(r["response"]) and r["correct"] is is_correct(r["pred"], r["gold"])
        assert isinstance(r["length"], int) and 0 <= r["length"] <= 512
    return sum(r["correct"] for r in rows)


def check_filtered(teacher=KEPT, human=MATCHED):
    rows, aligned = load_rows(teacher), load_rows(human)
    train = load_rows(TRAIN)
    test = {r["question"].strip() for r in load_rows("data/gsm8k_test.jsonl")}
    assert len(rows) == len(aligned) > 0
    for record, ref in zip(rows, aligned, strict=True):
        assert ref == train[record["train_index"]]
        assert record["question"] == ref["question"] and ref["question"].strip() not in test
        assert record["length"] < 512 and is_correct(extract_answer(record["response"]), gold_answer(ref["answer"]))


def check_pairs(file, minimum):
    rows = load_rows(file)
    assert len(rows) >= minimum
    answers = {r["question"]: gold_answer(r["answer"]) for r in load_rows(TRAIN)[:2000]}
    for row in rows:
        gold = answers[row["question"]]
        assert is_correct(extract_answer(row["chosen"]), gold) and not is_correct(extract_answer(row["rejected"]), gold)


def verify_smoke(directory):
    for step in ("sft", "bf16", "pairs", "dpo", "four_shot"):
        assert (directory / f"smoke_{step}.ok").is_file(), step
    for name in ("sft_peft_20", "sft_peft_15b_20", "dpo_trl_40"):
        check_model(CHECKPOINTS / "smoke_a1210" / name)
    for name in ("sft_peft_20", "sft_peft_15b_20", "dpo_trl_20", "four_shot_20"):
        check_predictions(directory / (name + ".jsonl"), 20)
    check_filtered(directory / "teacher20.jsonl", directory / "human20.jsonl")
    check_pairs(directory / "dpo_pairs_peft_smoke.jsonl", 40)
    print("小样本通过：合并权重、四份逐题评测、教师与人工配对、真实偏好对", flush=True)


class Queue:
    def __init__(self, directory):
        self.directory = directory

    def run(self, name, args, check, artifacts=()):
        command = [sys.executable, "-u", *map(str, args)]
        mark = self.directory / (name + ".ok")
        logfile = self.directory / (name + ".log")
        signature = shlex.join(command)
        if mark.exists():
            assert mark.read_text().strip() == signature, name
            check()
            print(stamp(), "已复核，跳过", name, flush=True)
            return
        if any(Path(f).exists() for f in artifacts):
            raise FileExistsError(f"{name} 有正式产物但缺少该步成功记录，请核对")
        print(stamp(), "开始", name, signature, flush=True)
        with logfile.open("a", buffering=1) as log:
            print(stamp(), "CUDA_VISIBLE_DEVICES=" + os.environ["CUDA_VISIBLE_DEVICES"], signature, file=log)
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            check()
            print(stamp(), "检查通过", name, file=log)
        mark.write_text(signature + "\n")
        print(stamp(), "完成", name, flush=True)

    def evaluate(self, tag, model, dtype):
        output = Path("outputs") / f"{tag}_1319.jsonl"
        partial = Path(str(output) + ".partial")
        def publish():
            if not output.exists():
                check_predictions(partial)
                partial.rename(output)
            check_predictions(output)
        self.run("eval_" + tag, ["02_eval_gsm8k.py", model, partial, "1319", "--dtype", dtype,
                                  "--batch-size", "32"], publish, [output])
        return output

    def sft(self, tag, base, data, dtype):
        model = CHECKPOINTS / tag
        self.run("train_" + tag, ["sft_peft.py", base, data, model, "--dtype", dtype,
                                  "--micro-batch", "1" if dtype == "bf16" else "2"],
                 lambda: check_model(model), [model])
        return self.evaluate(tag, model, dtype)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs", type=Path, default=Path("logs/a_20261210_1757/formal"))
    p.add_argument("--smoke", type=Path, default=Path("logs/a_20261210_1757"))
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    verify_smoke(a.smoke)
    if a.verify_only:
        return
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert gpu in {str(n) for n in range(1, 8)}, gpu
    a.logs.mkdir(parents=True, exist_ok=True)
    with (a.logs / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = Queue(a.logs)
        sft = "sft_peft_merged_0.5b"
        sft_preds = queue.sft(sft, BASE05, TRAIN, "fp32")
        queue.sft("sft_peft_merged_1.5b", BASE15, TRAIN, "bf16")
        queue.run("filter_distill", ["filter_distill.py", "--kept", KEPT, "--matched", MATCHED],
                  check_filtered, [KEPT, MATCHED])
        rs_preds = queue.sft("sft_peft_distill_merged_0.5b", BASE05, KEPT, "fp32")
        queue.sft("sft_peft_matched_merged_0.5b", BASE05, MATCHED, "fp32")
        queue.run("make_pairs", ["04_make_pairs.py", CHECKPOINTS/sft, PAIRS, "--journal", a.logs/"pair_batches",
                                 "--n", "1000", "--expand-to", "2000", "--minimum", "300"],
                  lambda: check_pairs(PAIRS, 300), [PAIRS])
        dpo = CHECKPOINTS / "dpo_trl_merged_0.5b"
        queue.run("train_dpo_trl", ["dpo_trl.py", CHECKPOINTS/sft, PAIRS, dpo, "--work", a.logs/"trainer_dpo"],
                  lambda: check_model(dpo), [dpo])
        dpo_preds = queue.evaluate(dpo.name, dpo, "fp32")
        queue.run("format_stats", ["format_stats.py", BASE_PREDS, sft_preds, rs_preds, dpo_preds],
                  lambda: check_predictions(BASE_PREDS))
        queue.run("compare_sft_dpo", ["compare_preds.py", sft_preds, dpo_preds], lambda: check_predictions(dpo_preds))

        # 核心队列已结束，复用刚释放的这张卡。若已有计算进程，暂缓可选实验。
        processes = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid",
                                             "--format=csv,noheader,nounits"], text=True).strip()
        if processes:
            print(stamp(), "核心完成。可选实验等空卡。", processes, flush=True)
            return
        four = Path("outputs/base_four_shot_1319.jsonl")
        queue.run("four_shot", ["eval_four_shot.py", BASE05, four], lambda: check_predictions(four), [four])
        queue.sft("sft_peft_distill_merged_1.5b", BASE15, KEPT, "bf16")
        print(stamp(), "A4 全部完成", flush=True)


if __name__ == "__main__":
    main()
