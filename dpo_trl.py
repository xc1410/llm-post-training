"""按 D20 超参数用 TRL 对合并的 SFT 模型做一轮 DPO。"""
import argparse
import math
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from gsm8k_utils import build_example, load_rows
from sft_peft import save_merged


class GSM8KTrainer(DPOTrainer):
    """沿用项目的回答边界和单个 im_end，其他步骤交给 TRL。"""

    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        def encode(row):
            result = {}
            for key in ("chosen", "rejected"):
                ids, labels = build_example(processing_class, row["question"], row[key])
                start = labels.index(next(t for t in labels if t != -100))
                prompt = ids[:start]
                assert not result or result["prompt_ids"] == prompt
                result["prompt_ids"] = prompt
                result[key + "_ids"] = ids[start:]
                assert result[key + "_ids"][-1] == processing_class.convert_tokens_to_ids("<|im_end|>")
            return result
        return dataset.map(encode, remove_columns=dataset.column_names)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("pairs")
    p.add_argument("output", type=Path)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    assert torch.cuda.device_count() == 1
    rows = load_rows(a.pairs)[:a.limit]
    assert rows and all(r["chosen"] != r["rejected"] for r in rows)
    torch.manual_seed(1337)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(a.model)
    config = DPOConfig(output_dir=str(a.work), per_device_train_batch_size=1,
                       gradient_accumulation_steps=4, num_train_epochs=1, learning_rate=5e-5,
                       beta=0.1, loss_type=["sigmoid"], max_length=None, weight_decay=0.01,
                       optim="adamw_torch", lr_scheduler_type="constant", max_grad_norm=0.0,
                       bf16=False, fp16=False, tf32=False, gradient_checkpointing=False,
                       precompute_ref_log_probs=True, precompute_ref_batch_size=1,
                       logging_first_step=True, logging_steps=1, save_strategy="no",
                       disable_tqdm=True, report_to="none", seed=1337)
    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
                      target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    start = time.perf_counter()
    trainer = GSM8KTrainer(model=model, ref_model=None, args=config, peft_config=lora,
                           train_dataset=Dataset.from_list(rows), processing_class=tok)
    # TRL 预计算参考 logprob 时禁用新适配器。第一步更新前应为 ln(2)。
    first = trainer.data_collator([trainer.train_dataset[0]])
    first = {k: v.to(trainer.accelerator.device) for k, v in first.items()}
    with torch.no_grad():
        loss = trainer.compute_loss(trainer.model, first).item()
    assert abs(loss - math.log(2)) < 1e-4, loss
    print(f"initial_loss={loss:.8f} pairs={len(rows)} dtype=fp32 batch_pairs=4", flush=True)
    trainer.train()
    assert trainer.state.global_step == math.ceil(len(rows) / 4), trainer.state.global_step
    assert all(math.isfinite(float(r["loss"])) for r in trainer.state.log_history if "loss" in r)
    save_merged(trainer.accelerator.unwrap_model(trainer.model).eval(), tok, a.output)
    print(f"saved={a.output} steps={trainer.state.global_step} dtype=fp32 peak_GB={torch.cuda.max_memory_allocated()/1e9:.3f} seconds={time.perf_counter()-start:.2f}", flush=True)


if __name__ == "__main__":
    main()
