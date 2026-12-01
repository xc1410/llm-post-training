# llm-post-training

项目一：在 Qwen2.5-0.5B 上把后训练整条链路自己走一遍，用 GSM8K（小学数学应用题）量化每一步的效果。

计划：Base → SFT（手写 LoRA）→ DPO（自己造偏好数据、手写 loss）→ GRPO（手写优势和 loss，加一项改进对照）。评测脚本自己写。

## 对照表（GSM8K test 1319 题，贪心解码）

| 模型 | 精度 | 准确率 | 平均回答长度（token） | 写满 512 token（题） | 耗时（秒） | 说明 |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B（Base） | fp32 | 433/1319（32.83%） | 326.116 | 417 | 414.69 | 起点 |
| + SFT（LoRA） | | 待测 | | | | |
| + DPO | | 待测 | | | | |
| + GRPO | | 待测 | | | | |
| Qwen2.5-0.5B-Instruct | fp32 | 648/1319（49.13%） | 310.666 | 66 | 410.41 | 官方后训练版，作参照 |

两次均为左填充、每批 64 题、贪心生成，上限 512 个新 token。耗时从首批生成前计到末批评分后，模型加载单独完成。

复现命令（服务器仓库根目录）

```bash
CUDA_VISIBLE_DEVICES=5 python -u 02_eval_gsm8k.py /data/xc26/models/Qwen2.5-0.5B-Instruct outputs/instruct_a1201_1319.jsonl 1319 --dtype fp32 --batch-size 64
CUDA_VISIBLE_DEVICES=6 python -u 02_eval_gsm8k.py /data/xc26/models/Qwen2.5-0.5B outputs/base_a1201_1319.jsonl 1319 --dtype fp32 --batch-size 64
```

运行日志为 `logs/instruct_a1201_1319.log` 和 `logs/base_a1201_1319.log`。逐题输出见命令中的 JSONL 路径。

## 一条真实的 SFT 训练样本

下面是 `data/gsm8k_train.jsonl` 第 1 题经 0.5B Base 分词器解码得到的完整样本。下标从 0 起。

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

首个回答目标在位置 73，由位置 72 的 logits 预测。前两条样本合批时，长度分别为 122 和 114；第二条右侧补 8 位，补位的 `input_ids` 为 151643、`attention_mask` 为 0、`labels` 为 -100。

用 `python check_sft_data.py` 核对该批次，两条样本各有 49 个有效目标。错开一位的交叉熵为 1.1764649153，模型自带 loss 为 1.1764647961，绝对差约 1.19 × 10⁻⁷。

## 环境

- 1 × RTX 3090；Python 3.10.22，torch 2.14.1+cu130，transformers 5.20.2
- 权重从 ModelScope 下载（`Qwen/Qwen2.5-0.5B`、`Qwen/Qwen2.5-0.5B-Instruct`），放在仓库外，不进 git

## 文件

### `01_hello_qwen.py`：看清一个真正的大模型

- **分词**：词表 151665 个 token（BPE）。数字一位一个 token（`48` → `4`、`8`），生僻词拆成几块（`Natalia` → `N`、`atal`、`ia`）。
- **对话模板**：`apply_chat_template` 用 `<|im_start|>角色` … `<|im_end|>` 包住每段话，`add_generation_prompt=True` 在末尾补上 `<|im_start|>assistant`。一条 system 加一条 user 拼完是 25 个 token；结束符 `<|im_end|>` 的编号是 151645。
- **模型**：参数量 494,032,768（embedding 和 lm_head 共用一张表）。和自己写的 nanoGPT 比，换了四样：RoPE 代替位置表，RMSNorm 代替 LayerNorm，GQA（14 个 Q 头共用 2 组 K/V），SwiGLU 的 MLP。
- **生成**：官方 `generation_config` 默认抽样（temperature 0.7、top_k 20、top_p 0.8、repetition_penalty 1.1）。评测要可复现，改成贪心（`do_sample=False`、`repetition_penalty=1.0`）。问"1+1等于几？"，回答 `1+1等于2。`（7 个新 token）。
- **手写贪心循环**：每轮把整段喂进去，取最后一个位置的 argmax 接到后面，写出 `<|im_end|>` 就停。和 `generate` 生成的 32 个编号逐个相同。
- **故意改错**：循环只转 3 轮，形状 (1, 28) 对 (1, 32)，assert 挂；参数量写成 494032769，挂在第 26 行，打印出实际值 494032768。