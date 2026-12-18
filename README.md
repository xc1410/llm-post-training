# llm-post-training

项目一：围绕 Qwen2.5-0.5B / 1.5B / 7B 在 GSM8K（1,319 道测试题）上把大模型后训练链路完整走通，量化每一步的效果。

主线：零样本评测与防泄漏自检 → 7B 教师蒸馏与拒绝采样（RFT）→ SFT 冷启动（手写 label mask 与 LoRA 层，并与 HF / PEFT 逐项对账）→ 自采样偏好数据构造与 DPO 对齐 → 格式有效率与逐题归因。

---

## 一、全链路对照表（GSM8K test 1,319 题，贪心解码，左填充）

| 模型与训练阶段 | 精度 | 测试集准确率 | 格式有效率（含 `\boxed{}` 且未截断） | 平均回答长度（token） | 写满 512 token（题） | 训练峰值显存 / 训练耗时 |
|---|---|---|---|---|---|---|
| `Qwen2.5-0.5B`（Base 零样本） | fp32 | **32.83%** (`433/1319`) | **35.56%** (`469/1319`) | 326.12 | 417 | — |
| `Qwen2.5-0.5B` + PEFT SFT（全量 7,473 人工解答） | fp32 | **34.50%** (`455/1319`) | **91.13%** (`1202/1319`) | 143.56 | 117 | `5.758 GB` / `340.84s` |
| `Qwen2.5-0.5B` + PEFT SFT（同题 6,932 人工解答公平对照） | fp32 | **34.65%** (`457/1319`) | — | 167.27 | 202 | `5.755 GB` / `328.82s` |
| `Qwen2.5-0.5B` + PEFT SFT（**6,932 拒绝采样蒸馏数据**） | fp32 | **48.07%** (`634/1319`) | **87.57%** (`1155/1319`) | 326.01 | 155 | `7.448 GB` / `540.21s` |
| `Qwen2.5-0.5B` + 人工 SFT + TRL DPO（535 对，`β=0.1`） | fp32 | **37.30%** (`492/1319`) | **95.83%** (`1264/1319`) | 121.08 | 55 | `5.947 GB` / `91.57s` |
| `Qwen2.5-0.5B-Instruct`（官方后训练参照，官方报 49.6%） | fp32 | **49.13%** (`648/1319`) | — | 310.67 | 66 | — |
| `Qwen2.5-1.5B`（Base 零样本） | fp32 | **8.72%** (`115/1319`) | — | 474.43 | 1,165 | — |
| `Qwen2.5-1.5B` + PEFT SFT（全量 7,473 人工解答） | bf16 | **51.55%** (`680/1319`) | — | 440.31 | 1,061 | `5.195 GB` / `765.11s` |
| `Qwen2.5-1.5B` + PEFT SFT（**6,932 拒绝采样蒸馏数据**） | bf16 | **74.45%** (`982/1319`) | — | 326.18 | 159 | `6.066 GB` / `743.42s` |
| `Qwen2.5-1.5B-Instruct`（官方后训练参照，官方报 73.2%） | fp32 | **72.56%** (`957/1319`) | — | 308.79 | 51 | — |
| `Qwen2.5-7B`（Base 零样本） | bf16 | **87.34%** (`1152/1319`) | — | 257.36 | 14 | — |
| `Qwen2.5-7B-Instruct`（教师模型参照，官方报 91.6%） | bf16 | **90.30%** (`1191/1319`) | — | 311.27 | 47 | — |

### 关键实验结论

1. **拒绝采样蒸馏数据大幅优于原始人工解答**：`Qwen2.5-7B-Instruct` 对训练集 `7,473` 题贪心生成解答，按最终答案等于标准答案且未截断过滤，保留 `6,932` 条（`92.76%`，断言与测试集零重叠）。在完全相同的 `6,932` 道题和相同训练步数（`867` 步）下，`0.5B` 准确率从人工解答的 `34.65%` 跃升至 **`48.07%`（+13.42 个百分点）**，逼近官方 `0.5B-Instruct`（`49.13%`）；在 `1.5B` 上更是达到 **`74.45%`**，反超官方 `1.5B-Instruct` 自测值（`72.56%`）。
2. **自采样 DPO 稳定提点并显著收敛输出格式**：以 `sft_peft_merged_0.5b` 对前 `1,000` 道训练题各采样 4 次（`temperature=0.8`），构造 `535` 对同源正负偏好对；1 轮 DPO（`β=0.1`）将准确率从 `34.50%` 提升至 **`37.30%`（+2.80 个百分点）**，逐题对比显示共同答对 `397` 题、DPO 新改对 `95` 题、改错 `58` 题（净增 `37` 题），同时将格式有效率从 `91.13%` 推高至 **`95.83%`**（写满 512 token 截断题数从 Base 的 `417` 题、SFT 的 `117` 题进一步降至 `55` 题）。

### 复现命令与日志溯源

```bash
# 1. 零样本基线评测（0.5B / 1.5B / 7B）
CUDA_VISIBLE_DEVICES=5 python -u 02_eval_gsm8k.py /data/xc26/models/Qwen2.5-0.5B-Instruct outputs/instruct_a1201_1319.jsonl 1319 --dtype fp32 --batch-size 64
CUDA_VISIBLE_DEVICES=6 python -u 02_eval_gsm8k.py /data/xc26/models/Qwen2.5-0.5B outputs/base_a1201_1319.jsonl 1319 --dtype fp32 --batch-size 64
# 1.5B / 7B 零样本与教师生成日志：logs/a6_20261202_141544/{15b_base,15b_ins,7b_base,7b_ins,distill}.log

# 2. 拒绝采样过滤、PEFT SFT（人工 / 同题人工 / 蒸馏）、偏好采样、TRL DPO、格式有效率与逐题对比顺序队列
CUDA_VISIBLE_DEVICES=1 python -u run_a_queue.py
# 队列总控与分步日志：logs/a_20261210_1757/formal/queue.log 及同目录 *.log / *.ok
```

---

## 二、手写核心机制与库对账

### 1. 一条真实的 SFT 训练样本与 `build_example`（`gsm8k_utils.py`、`check_sft_data.py`）

下面是 `data/gsm8k_train.jsonl` 第 1 题经 0.5B Base 分词器解码得到的完整样本（下标从 0 起）：

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?
Please reason step by step, and put your final answer within \boxed{}.<|im_end|>
<|im_start|>assistant
Natalia sold 48/2 = 24 clips in May.
Natalia sold 48+24 = 72 clips altogether in April and May.
The final answer is \boxed{72}.<|im_end|>
```

| token 位置 | 内容 | 训练标签 |
|---|---|---|
| 0–72 | 系统消息、用户题目与要求、助手开头及其换行 | 73 个 `-100`，供模型阅读，计算 loss 时忽略这些标签 |
| 73–120 | 助手解答，从 Natalia 的第一个 token 开始 | 48 个真实 token 编号，参与 loss |
| 121 | 助手结束标记 `<\|im_end\|>` | 编号 `151645`，参与 loss |

用 `python check_sft_data.py` 核对前两条样本合批（长度 `122` 与 `114`，右侧补位 `151643`、`attention_mask=0`、`labels=-100`）：手写错一位交叉熵为 `1.1764649153`，Hugging Face 模型自带 loss 为 `1.1764647961`，绝对差约 `1.19 × 10⁻⁷`。

### 2. 手写 `LoRALinear` 与 PEFT 对账（`lora.py`、`check_lora.py`、`check_lora_vs_peft.py`）

- 在 24 层 `q_proj`（`896 → 896`）与 `v_proj`（`896 → 128`，GQA 2 个 KV 头）挂载 `r=8, alpha=16` 的低秩旁路，`A` 用 Kaiming 均匀初始化、`B` 全零初始化。
- `python check_lora.py` 验证 6 项性质：单层零初始化输出严格相等、单层可训练参数 `14,336`、整模型可训练参数 `540,672`（占 `0.1093%`）、挂载前后整模型 logits 严格相等、注入非零 `B` 后 `merge_lora` 合并前后 logits 一致、合并后总参数量复原为 `494,032,768`。
- `python check_lora_vs_peft.py`：手写 LoRA 与 PEFT `LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])` 可训练参数量一致（均为 `540,672`），拷贝相同非零 `A, B` 权重后整模型前向 logits 最大绝对差为 `0.0`（日志 `logs/a1218_check_lora_vs_peft.log`）。

### 3. `01_hello_qwen.py`：看清基座模型细节

- **分词与模板**：BPE 词表，数字按单字符切分（`48` → `4`、`8`）；`apply_chat_template(..., add_generation_prompt=True)` 在末尾补 `<|im_start|>assistant\n`，结束符 `<|im_end|>` 编号为 `151645`。
- **架构差异**：总参数 `494,032,768`（`embed_tokens` 与无偏置 `lm_head` 共享权重）；相比手写 nanoGPT，采用 RoPE、RMSNorm、GQA（14 个 Q 头共享 2 组 K/V）与 SwiGLU MLP。
- **手写贪心解码**：官方 `generation_config` 默认开启采样（`temperature=0.7, top_k=20, top_p=0.8`）；评测显式固定 `do_sample=False, repetition_penalty=1.0`，手写贪心循环与 `model.generate` 生成的 32 个 token 编号逐位一致。

---

## 三、环境

- 硬件与软件：RTX 3090（24 GB）；Python `3.10.22`，`torch 2.14.1+cu130`，`transformers 5.20.2`，`peft 0.21.3`，`trl 1.14.2`
- 模型权重、`data/`、`outputs/`、`logs/` 与合并后 checkpoint 均存于仓库外（`/data2/xc26/`），不入 Git 仓库。
