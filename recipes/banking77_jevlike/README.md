# 同一条消息，改变候选选项

用 MetisCraft 复现三种 JevLike 读出。每种读出在同一批消息上比较原题与五种变体，检查模型能否继续选对，以及正确答案换编号时是否会跟着改选。

## 读出与训练

| 复现 | MetisCraft 配方 | 选择分数 |
|---|---|---|
| Tev1 | [答案 token](tev1.yaml) | 用对话模板载入 JSON。训练预测答案字母和 EOS，推理读取候选字母的 logits。 |
| JevForge | [独立候选标量头](jevforge.yaml) | 每个候选单独成行，从行末标记取隐藏状态，经共享的 1024 → 1024 → 1 MLP 打分。损失为交叉熵加 0.5 倍 Brier 项。 |
| Kev | [指针头](kev.yaml) | 每题一条因果序列。题末决策位置作为查询，各选项结束标记作为键，投影到 256 维后做缩放点积。使用候选交叉熵。 |

三份配方用同一固定版 Qwen3-0.6B-Base、LoRA r=16、随机种子 42、有效批量 16 和两轮训练。读出、提示格式和相应训练目标取自各项目，基座和训练数据统一为本实验的配置。Kev 使用单题的普通因果注意力。标量 pairs 为每个选项执行独立的前向行。原项目的多题打包和共享缓存属于各自的运行时。[Tev1 请求格式](https://github.com/togethercomputer/tev1/blob/1dde7782382c9f49d627153759b8d1deab426ce0/examples/decide.py) · [JevForge 源码](https://github.com/zwliJay/jev-forge/tree/039badbafc242b4f8105a59e27f789320efe6e9c/jevforge) · [Kev 源码](https://github.com/jaredpalmer/kev/blob/37cb2f6155afec1054de2cc78dfd7c7dd24a956d/kev/model.py)

## 成对测试

从 Banking77 中选择银行卡、取现和转账／充值三组共 24 个意图。本实验用 1,152 条训练消息、165 条独立校准消息和 204 条开发消息，测试使用 959 条去重消息。选项编号随机抽取，语义来自说明。原始说明用于训练，改写版只用于测试。金标沿用 Banking77 意图，并按当前候选说明映射到编号。[人工编写的候选说明](intents.yaml) · [Banking77 数据源与署名](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6)

| 版本 | 操作 | 正确编号 |
|---|---|---|
| 原题 | 给正确项、两个同组干扰项和一个跨组干扰项 | 原编号 |
| 重排 | 循环移动四个选项 | 原编号 |
| 换干扰项 | 原位置上的三个干扰项各换成新的选项 | 原编号 |
| 扩充 | 在原四项后追加两个同组干扰项 | 原编号 |
| 改写 | 替换四条说明的措辞 | 原编号 |
| 说明互换 | 在原编号和顺序上交换正确项与一个干扰项的说明 | 随正确说明移动 |

每个版本有 959 道题，共 5,754 道。汇总记录每个版本的正确数、原题和某个变体都答对的数量，以及一条消息的六个版本都答对的数量。原题与各变体均复用同一条消息、问题指令和数据分组。

## 实测结果

每格为答对的消息数，分母是 959。前三行在 MetisCraft 中重训。后两行用作者的 PyTorch 路径运行发布权重，训练背景各异。[逐版本指标、配对计数和文件摘要](results.json)

| 模型 | 原题 | 重排 | 换干扰项 | 扩充 | 改写 | 说明互换 | 六版全对 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tev1 · MetisCraft | 922 | 916 | 923 | 890 | 833 | 917 | 787 |
| JevForge · MetisCraft | 926 | 925 | 920 | 903 | 785 | 926 | 752 |
| Kev · MetisCraft | 915 | 909 | 909 | 875 | 810 | 918 | 752 |
| JevForge-0.8B · 发布版 | 807 | 806 | 813 | 755 | 627 | 804 | 524 |
| Kev-0.6B · 发布版 | 890 | 899 | 896 | 848 | 779 | 898 | 714 |

- **改写说明的影响最大。** 五路相对原题下降 9.3 至 18.8 个百分点。以 `banking77:test:2840` 为例，消息请求激活银行卡。原题五路都选 `route_09`，互换说明后都转选正确的 `route_11`。把激活说明改成“让新收到的实体卡可以消费”后，五路都选了“卡片遗失”。
- **总正确数会掩盖单题退步。** Tev1 换掉三个干扰项后从 922 到 923 条，其中 20 条从对变错，21 条从错变对。说明互换时，三种 MetisCraft 复现对原题答对的消息分别有 912/922、925/926、903/915 条继续选对。
- **JevForge 的独立打分有可查的数值表现。** 重排后，对齐编号的原始 logits 全部一致。唯一一次答案变化来自最高分并列，当前选了排在前面的项。增加选项时，719 个原题与变体共用一个推理批次，共同选项的 logits 全部一致。跨批次最大差为 0.594，将该样例的两个变体放进同一批次复测，差值归零。[配对统计与复测记录](results.json)

三个复现各运行一个种子，使用相同的 24 个意图和划分。结果衡量这批文本选择题的候选变化。两个发布版权重各自训练，公开资料尚不足以确认它们是否见过这些消息。表现最弱的改写场景适合作为后续训练的独立验收项。重排结果也给出了检查最高分并列和批次变化的具体样例。[JevForge-0.8B 固定发布权重](https://huggingface.co/AndeyTait/JevForge-0.8B/tree/5ca7c0861a0d9b72629a7bc40130a8f154c4840f) · [Kev-0.6B 固定发布权重](https://huggingface.co/jaredpalmer/kev-0.6b/tree/dece6dba8d43f0f7ded45e9f5b9df12474d90843)

## 复跑

使用本仓库源码，按训练手册把 `Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd` 准备并密封在 `models/qwen/qwen3-0.6b-base-da87bfb6`。固定版 `model.safetensors` 的 SHA-256 是 `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba`。[本地权重准备](../../docs/zh/training.md#准备本地预训练基座) · [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)

```bash
export METISCRAFT_DATA_ROOT="$PWD/data"
export METISCRAFT_MODELS_ROOT="$PWD/models"
export METISCRAFT_RUNS_ROOT="$PWD/runs"
metiscraft data prepare banking77
python -m recipes.banking77_jevlike.prepare --data-root "$METISCRAFT_DATA_ROOT"
for method in tev1 jevforge kev; do
  metiscraft train "recipes/banking77_jevlike/$method.yaml"
done
```

用三个训练命令输出的运行目录分别设置 `TEV1_RUN`、`JEVFORGE_RUN` 和 `KEV_RUN`。汇总脚本核对样本 ID、候选顺序和金标，然后按同一条消息配对。[数据脚本](prepare.py) · [汇总脚本](compare.py)

```bash
python -m recipes.banking77_jevlike.compare --data-root "$METISCRAFT_DATA_ROOT" \
  --run "tev1=$TEV1_RUN" --run "jevforge=$JEVFORGE_RUN" --run "kev=$KEV_RUN" \
  --output "$METISCRAFT_RUNS_ROOT/paired-choice.json"
```

发布权重复跑用 `python -m recipes.banking77_jevlike.run_released`。传入 `--method`、`--data-root`、对应版本的 `--checkpoint` 和 `--source-dir`，以及新的 `--output-dir`。Kev 额外使用 `--base-path` 指向同一份本地 Qwen 基座。脚本核验固定源码和权重摘要，调用原作者的 PyTorch 评分路径，并核对前四组共 24 道题的提示 token。把生成的预测文件用 `--predictions NAME=PATH` 并入汇总。[发布权重评测入口](run_released.py)
