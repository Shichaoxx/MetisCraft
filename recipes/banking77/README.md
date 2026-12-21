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

## 0.2.0 批量推理

2026-12-19，使用上述两份配方，在单张 RTX 3090 上分别训练 1,124 步，按 `rev-18469841-calib-v2` 的 471 条校准记录拟合温度。运行环境为 PyTorch 2.8.0+cu128、Transformers 5.24.1 和 PEFT 0.22.0。

| 读出 | 测试准确率 | 吞吐（条/秒） | 推理峰值显存（MiB） | 冷加载中位数（秒） |
| --- | ---: | ---: | ---: | ---: |
| 答案 token | 92.50% | 36.42 → 48.66 | 1,878 → 1,319 | 18.50 → 23.25 |
| 候选标量（列表） | 93.18% | 42.61 → 57.11 | 1,777 → 1,297 | 17.99 → 18.35 |

箭头从基线 [`3858671`](https://github.com/Shichaoxx/MetisCraft/commit/3858671ca2253bd7866d405c7b3425690c66ce5d) 指向 0.2.0 候选代码。每条路径复用相同的权重和校准文件。[对照脚本](../../scripts/benchmark_inference.py)在 3,080 条测试记录上交替测量两版各五轮，每批 8 条，预热 64 条。计时从读取输入到写完 JSONL，冷加载单列。逐题决策和原始分数完全相同。两条路径的中位吞吐倍率取几何平均为 **1.34 倍**，低于脚本设定的 1.50 倍目标。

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

## 开源判别式分类器对照

本实验问的是：给定一条消息，始终在相同的 77 个意图中选一项，读取候选说明的 Qwen 配方比固定标签分类器多分对多少？三个对照只接收消息文本。词级 TF-IDF 提取单词和相邻词对，随后逻辑回归学习 77 类的权重。冻结 BERT 取最后一层有效 token 的平均表示，交给逻辑回归。全参数 BERT 则同时训练编码器和分类头，固定训练 5 轮，取最后一轮。实现基于 [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) 和 [Hugging Face BERT](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594)。

**测试集，共 3,080 条。** 斜杠两侧依次为温度校准前、后的数值。三个对照均使用种子 42 和独立的 471 条校准消息，开发集和测试集只用于评测。

| 方法 | 答对 | 准确率 | macro-F1 | NLL 前／后 | ECE 前／后 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + 逻辑回归 | 2,732 | 88.70% | 0.8876 | 0.7534 / 0.4236 | 0.2676 / 0.0193 |
| 冻结 BERT + 逻辑回归 | 2,706 | 87.86% | 0.8784 | 0.4433 / 0.4471 | 0.0149 / 0.0181 |
| 全参数微调 BERT | 2,835 | 92.05% | 0.9204 | 0.4243 / 0.3315 | 0.1201 / 0.0150 |

在同一测试集上，历史 Qwen 答案 token 和 scalar-list 分别答对 2,857 和 2,856 条，比全参数 BERT 多 22 和 21 条。历史归档提供汇总指标，缺少逐题预测，因此单个种子的这个差距还需要配对验证。三个新对照保留了逐题输出：微调 BERT 与词袋分类器分别独自答对 194 和 91 条。比如 `banking77:test:2` 说订的卡还没到，词袋分类器判成了“收款人未收到转账”，微调 BERT 选对了“卡未送达”。两者都只会输出训练时确定的 77 个意图。验证运行时新增候选或修改候选说明，需要另外设计题目。

温度校准在词袋和全参数 BERT 上降低了测试 NLL，在冻结 BERT 上却略有上升。报告同时保留校准前后的指标。用 SciPy 和 scikit-learn 独立复算词袋分类器的开发和测试结果，3,617 条预测一致，accuracy、macro-F1、NLL、Brier 和 15 箱 ECE 的最大绝对误差小于 `1.2e-16`。[本次实测数据与文件摘要](baseline_results.json) · [历史 Qwen 指标](../../docs/reports/20261105-v0.1/src/data/acceptance.json)

### 复跑对照

在本仓库根目录、已安装 PyTorch 的环境执行。BERT 可用 `--device cpu` 运行。每份输出包含有序标签、各划分的哈希、拟合温度和开发集及测试集的逐题判断。[评测入口](run_baselines.py) · [特征与线性分类器](baseline_models.py) · [BERT 微调](finetune_bert.py)

```bash
python -m pip install -e . 'scikit-learn>=1.4'
metiscraft data prepare banking77 --data-root ./data
hf download google-bert/bert-base-uncased \
  config.json tokenizer.json tokenizer_config.json vocab.txt model.safetensors \
  --revision 86b5e0934494bd15c9632b12f734a8a67f723594 --local-dir ./data/bert-base-uncased
python recipes/banking77/run_baselines.py --method tfidf --data-root ./data \
  --output ./runs/banking77/tfidf.json
for method in bert bert-finetune; do
  python recipes/banking77/run_baselines.py --method "$method" --device cuda \
    --model-path ./data/bert-base-uncased --data-root ./data --output "./runs/banking77/$method.json"
done
```

## 参照

下面的数字来自公开报告，评测子集和协议与这里不同，只用来定位量级。

- jebadiah 4B-v2：300 题子集准确率 0.700，ECE 0.103（见[支持矩阵](../../docs/support-matrix.md)）。
