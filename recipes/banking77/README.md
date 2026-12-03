# Banking77

网银客服意图识别：一条用户消息，从 77 个意图里选一个。两份配方使用相同数据划分和评测口径，对照答案 token 与 scalar-list。答案 token 的 max_length 为 1,024，scalar-list 为 768；因此它们不是仅改读出的严格消融。

| 项目 | 内容 |
|---|---|
| 注册名 | `banking77` |
| 上游 | [`PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77) @ `18469841` |
| 许可证 | CC-BY-4.0；条款：需署名；用它训练的产物：按上游许可证 |
| 判断类型 | 选择 choice |
| 当前划分 | `rev-18469841-calib-v2`。train 8,988，calib 471，dev 537，test 3,080。calib 和 dev 从上游 train 按哈希划出，test 使用上游测试集。 |

## 配方

| 配方 | 读出 | 微调 | 有效批量 | 轮数 | 学习率（LoRA / 头） |
|---|---|---|---|---|---|
| [`qwen3-0.6b-base_answer-token.yaml`](qwen3-0.6b-base_answer-token.yaml) | ① 答案 token | LoRA r=16 | 16 | 2 | 2e-4 / 1e-3 |
| [`qwen3-0.6b-base_candidate-scalar.yaml`](qwen3-0.6b-base_candidate-scalar.yaml) | ③ 逐候选标量头（list 布局） | LoRA r=16 | 16 | 2 | 2e-4 / 1e-3 |

## 运行

```bash
metiscraft data prepare banking77
metiscraft train recipes/banking77/qwen3-0.6b-base_answer-token.yaml
metiscraft train recipes/banking77/qwen3-0.6b-base_candidate-scalar.yaml
```

## 验收结果

下列两次 Qwen 运行均使用历史版本 `rev-18469841`。该版本有 473 条校准消息，其中两条也出现在测试集。新版数据准备会在拟合温度前排除这两条，并在 `manifests/dedup_report.json` 中记录 ID。新旧版 train、dev、test 文件的 SHA-256 逐一相同。

### ① 答案 token：`qwen3-0.6b-base_answer-token.yaml`

运行 `20261105-074726-8a84f136`；提交 `85fd8ac`（工作区有未跟踪文件，已跟踪的代码与提交一致）；数据 `rev-18469841`；1× RTX 3090；1,124 步，训练 59 分钟；温度：choice 1.17。

**test**，选择 choice（n=3,080）

| 方法 | 准确率 | macro-F1 | NLL | Brier | ECE |
|---|---|---|---|---|---|
| 模型 | 0.928 | 0.928 | 0.307 | 0.114 | 0.024 |
| 模型 + 温度 | 0.928 | 0.928 | 0.298 | 0.113 | 0.009 |
| 先验 | 0.013 | 0.000 | 4.384 | 0.988 | 0.006 |

**dev**，选择 choice（n=537）

| 方法 | 准确率 | macro-F1 | NLL | Brier | ECE |
|---|---|---|---|---|---|
| 模型 | 0.896 | 0.879 | 0.453 | 0.163 | 0.044 |
| 模型 + 温度 | 0.896 | 0.879 | 0.427 | 0.160 | 0.033 |
| 先验 | 0.019 | 0.000 | 4.303 | 0.986 | 0.001 |

### ③ 逐候选标量头：`qwen3-0.6b-base_candidate-scalar.yaml`

运行 `20261105-043310-e809a40e`；提交 `42b013c`；数据 `rev-18469841`；1× RTX 3090；1,124 步，训练 38 分钟；温度：choice 1.33。

**test**，选择 choice（n=3,080）

| 方法 | 准确率 | macro-F1 | NLL | Brier | ECE |
|---|---|---|---|---|---|
| 模型 | 0.927 | 0.927 | 0.302 | 0.115 | 0.025 |
| 模型 + 温度 | 0.927 | 0.927 | 0.280 | 0.114 | 0.011 |
| 先验 | 0.013 | 0.000 | 4.384 | 0.988 | 0.006 |

**dev**，选择 choice（n=537）

| 方法 | 准确率 | macro-F1 | NLL | Brier | ECE |
|---|---|---|---|---|---|
| 模型 | 0.899 | 0.892 | 0.391 | 0.155 | 0.047 |
| 模型 + 温度 | 0.899 | 0.892 | 0.354 | 0.151 | 0.034 |
| 先验 | 0.019 | 0.000 | 4.303 | 0.986 | 0.001 |

ECE 用 15 个等宽分箱：choice 和 score 取 top-1 概率，noul 和 multi_label 的每个候选取正类概率。“模型 + 温度”只用 calib 划分拟合温度；“先验”按训练集的类别频率给概率，是不看输入的基线。

## 参照

下面的数字来自公开报告，评测子集和协议与这里不同，只用来定位量级。

- jebadiah 4B-v2：300 题子集准确率 0.700，ECE 0.103（见[支持矩阵](../../docs/support-matrix.md)）。
