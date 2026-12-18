# `grpo_trl.py` 与四组对比队列说明（供懂线第 8–10 步对照阅读）

## 1. TRL 1.14.2 `GRPOTrainer` 与手写 `06_grpo.py` 的三点逐项对照

| 维度 | 手写底稿 `06_grpo.py` | 本脚本 `grpo_trl.py`（`trl 1.14.2`） |
|---|---|---|
| 一批采样更新几次 | `μ = 1`（采 32 条更新 1 次，`ratio ≡ 1`，clip 不触发） | `num_iterations=1`（同样每批只更新 1 次，日志记录 `clip_ratio/region_mean` 核验为 `0.0`） |
| 组内优势是否除标准差 | GRPO 除以无偏标准差（`+1e-4`），Dr. GRPO 不除 | `loss_type="grpo"` 配 `scale_rewards="group"`；`loss_type="dr_grpo"` 配 `scale_rewards="none"` |
| token 级 loss 如何归一化 | GRPO 先在每条回答自己的有效 token 上取平均再对样本平均；Dr. GRPO 统一除以 `max_len=512` | `trl 1.14.2` 的 `loss_type="grpo"` 与 `"dr_grpo"` 完全对应这两种序列长度归一化方式；KL 同样采用非负的 `k3` 估计器（`β=0.04`），且通过禁用 PEFT LoRA 适配器在同一底座上算参考模型 `logprob`，省去双份基座显存且保证第 0 步 `kl = 0.0` |

## 2. 奖励函数防刷分验证（`check_reward_cases`）
- 复用评测脚本同一套 `extract_answer` 与 `is_correct`；
- 在开训前强制执行 6 类边界断言（含双 `\boxed{}`、千分位与货币符号、512 截断、同一 `\boxed{72}` 重复十遍仍封顶 `1.1` 分，防止连写答案刷分）。

## 3. 五组实验回答的面试问题
- **A 组（`A_sft_grpo`）**：与 DPO 完全相同的人工 SFT 起点（`34.50%`），直接对比离线偏好对齐（DPO `37.30%`）与在线结果奖励（GRPO）。
- **B 组（`B_base_grpo`）**：从 `0.5B Base`（`32.83%`）不经冷启动直接做 GRPO，量化冷启动对奖励稀疏度与格式有效率的影响。
- **C 组（`C_sft_nofmt`）**：去掉 `0.1` 格式奖励，只给 `0/1` 对错分，检验格式奖励对截断率和回答长度的作用。
- **D 组（`D_sft_drgrpo`）**：对比标准 GRPO 与 Dr. GRPO 的长度偏置（观察错误回答是否被拉长）。
- **E 组（`E_rft_grpo`）**：从拒绝采样蒸馏 SFT 起点（`48.07%`）继续做 GRPO，验证「RFT 冷启动 + GRPO」组合能否突破 `0.5B-Instruct` 官方后训练基线（`49.13%`）。
