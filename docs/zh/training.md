# 训练、校准与评测

一份配方选择数据版本、本地基座、读出、微调方式、损失和评测划分。`metiscraft train`
依次完成这些步骤，并记录配置和产物。建议从导出的[快速上手](quickstart.md)配方开始，
再适配真实任务。

## 准备本地预训练基座

训练要求本地目录包含权重、配置、分词器、`SOURCE.json` 和 `SHA256SUMS`；仅提供 Hub
模型 ID 不够。先选用与当前 Transformers 版本兼容的模型，固定其仓库完整提交号，再下载
到新的模型目录。

下面的示例需要替换成你选择的仓库和提交号。它会下载权重，不属于离线快速上手流程。

```python
import json
import re
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from metiscraft.data.store import write_sha256sums
from metiscraft.modeling.identity import capture_identity

repo = "REPLACE_WITH_MODEL_REPOSITORY"
revision = "REPLACE_WITH_FULL_40_CHARACTER_COMMIT"
if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
    raise ValueError("Set revision to the model repository's full commit hash")

destination = Path("models") / "my-base" / revision
if destination.exists():
    raise FileExistsError(f"Use a new model version directory: {destination}")
snapshot_download(repo_id=repo, revision=revision, local_dir=str(destination))
download_metadata = destination / ".cache" / "huggingface"
if download_metadata.is_dir():
    shutil.rmtree(download_metadata)
(destination / "SOURCE.json").write_text(
    json.dumps({"channel": "huggingface", "repo": repo, "revision": revision}, indent=2)
    + "\n",
    encoding="utf-8",
)
write_sha256sums(destination)
print(capture_identity(destination)["sha256"])
```

示例只在封存前清理新建目标目录内部的 Hugging Face 下载元数据。这一步仅用于本次新
下载的目录。已封存的模型版本不要再次下载或删除内部文件，需要变化时准备新版本。

本地生成的哈希用于发现后续变化，不能独立证明下载的内容就是可信的上游发行物。
上游提供校验和或证明时应额外核对。保留真实来源和许可证信息，完成全部准备后再封存
模型目录。

加载器核验实际权重、分词器和配置字节是否与清单一致，也会拒绝清单漏列的模型文件和
符号链接。新产物绑定这份内容身份：修改基座后重新生成 `SHA256SUMS`，仍不能匹配原产物。
字节完全相同的文件可以迁移目录，用 `--base-path` 或 `Predictor.load(..., base_path=...)`
选择新位置，详见[基座目录迁移](serving.md#迁移基座目录)。

## 配置配方

使用[数据指南](data.md)中的数据集时，可按下例调整导出配方；将提交号占位符替换为前面
固定的同一提交号：

```yaml
task: support
data:
  dataset: support
  version: labeled-v1
model:
  base: my-base/REPLACE_WITH_FULL_40_CHARACTER_COMMIT
  dtype: fp32
  max_length: 512
  finetune:
    kind: lora
    r: 8
    alpha: 16
readout:
  kind: candidate_scalar
train:
  epochs: 1
  batch_size: 4
  lr: 0.00005
  bf16: false
calibrate:
  method: temperature
  split: calib
eval:
  splits: [dev, test]
paths:
  data_root: data
  models_root: models
  runs_root: runs
```

这些设置用于演示接口，不是调优后的配方。从快速上手改为完整训练时，要去掉原来的
`train.max_steps: 2`。根据基座和硬件选择显存、精度与训练参数。相对路径从当前工作目录解析。

| 读出 | 适用判断 | 机制 |
|---|---|---|
| `answer_token` | `noul`、`choice`、`score` | 读取答案位置上选项码的 logits |
| `candidate_scalar` | 四种全部 | 用学习到的头为候选表示打分 |
| `pointer` | 文本 `choice` | 对决策位置和候选结束位置的投影做点积 |

`chat_json` 提示和全词表 `completion` 损失要求使用 `answer_token`。学习率调度支持
linear 与 cosine。`model.max_length` 限制完整模型输入；completion 训练为追加的答案码
预留 1 个 token，EOS 用作目标。普通提示截短材料以适配预算。`chat_json`、`jevforge` 和 `kev` 拒绝超长输入。JevForge 和 Kev 两种格式用于成对选择实验。[配方参考](../cookbook/recipe-reference.md) · [成对选择实验](../../recipes/banking77_jevlike/README.md)

```bash
metiscraft config show recipe.yaml
metiscraft train recipe.yaml
```

命令支持点号覆盖，例如 `metiscraft train recipe.yaml train.lr=1e-4`。模型只拟合 `train`，
温度只拟合 `calib`，评测使用 `dev`、`test` 或 `eval_only`。校准不能保证分布变化后的
概率仍然可靠。

## 训练前检查 { #preflight }

MetisCraft 0.2.0 新增 `config check`。在 CPU 教程中执行完 `prepare.py` 和 `data import` 后运行以下命令。第二条用与 `config show` 相同的点号语法临时覆盖微批量，原始配方保持不变。

```bash
metiscraft config check recipe.yaml
metiscraft config check recipe.yaml train.batch_size=2
```

程序核对本地数据集校验和、划分用途和输入重叠，检查基座内容身份，确认已配置运行根目录。成功时标准输出为 JSON，含 `dataset`、`base_sha256` 与 `runs_root`。解析后的配置摘要写入标准错误。此命令会读取封存文件计算哈希，无需下载或加载模型。输出目录的写权限、可用空间和显存仍需另外核实。正式版 0.1.0 可分别使用 `config show` 和 `data verify` 检查配置与数据文件。

## 选择微调方式与并行度 { #finetuning }

| `model.finetune.kind` | 更新哪些参数 | 适合做什么 |
|---|---|---|
| `lora` | 适配器与可训练读出头 | 用较少可训练参数适配基座，保留原始基座以便加载 |
| `full` | 整个参与计算的基座与读出头 | 在内存允许时与 LoRA 做对照，需要另存完整模型 |
| `frozen` | 仅训练新增的标量头或指针头 | 检查固定表示能否分开目标类别。答案 token 没有新增头，冻结后无可训练参数 |

0.2.0 为文本选择题新增两种组合。JevForge 使用 `candidate_scalar`、`layout: pairs` 和 `prompt.style: jevforge`。Kev 使用 `pointer`、`layout: list` 和 `prompt.style: kev`，并要求分词器能把五个标记各编码为不同的单 token。[对照版本](compatibility.md#source-features) · [查看三份可运行配置](../../recipes/banking77_jevlike/README.md)

单机分布式训练可按下例启动两个进程。先确认两份模型的设备、内存与共享输出位置。每个进程各处理一个微批，主进程负责写入产物、校准和评测报告。

```bash
torchrun --standalone --nproc-per-node 2 -m metiscraft train recipe.yaml
```

完整更新的目标题数为 `batch_size × grad_accum × 进程数`。例如每进程 4 题、累积 2 次、两个进程，每次完整更新使用 16 题。尾批按实际题数归一化。比较不同并行设置时还要记录采样器填充。[分布式生命周期](compatibility.md)

## 阅读评测结果 { #evaluation }

先比较开发集的模型和训练先验，再检查温度拟合对 NLL、Brier、ECE 及任务指标的影响。冻结方案后才评测独立测试集。使用 CPU 教程已生成的 `RUN` 路径和数据目录，下面的命令只评测已有产物。

```bash
METISCRAFT_DATA_ROOT="$PWD/data" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 \
  metiscraft eval "$RUN/artifact" quickstart --version synthetic-v1 --split dev
```

查看每类指标的分母。缺少可确认的硬标签时，准确率或 F1 可能是 `null`，此时检查硬标签覆盖率和软目标指标。[校准反例与诊断](../cookbook/best-practices.md)

在 v0.2.0 源码目录中，可以对比两个运行的同一划分。工具先核对数据清单、题目顺序、候选和监督标签，再按题型、校准方式和分母分别列出指标。差值为候选减基线。未定义的指标保留原因。

```bash
python scripts/compare_runs.py "$BASELINE_RUN" "$CANDIDATE_RUN" --split dev
```

## 查看运行记录

| 输出 | 记录内容 |
|---|---|
| `config.yaml`、`config.sha256` | 解析后的配方与配置身份 |
| `git.json`、可选 `git.diff`、`env.json` | 源码提交或安装包版本、改动与环境 |
| `data.json`、`model.json` | 数据版本、清单与基座内容身份 |
| `train_log.jsonl` | 训练步数和损失 |
| `artifact/` | 适配器或模型、读出、元数据、校验和与许可证说明 |
| `calibration/` | 绑定到该产物的温度参数 |
| `eval/`、`report.md` | 逐题预测、汇总指标与可读报告 |

训练结果可通过 [Predictor 或 HTTP 服务](serving.md)重新加载。

[English](../en/training.md)

轮数按微批预算计算，小数轮向上取整；尾部梯度累积使用实际剩余微批，不从下一轮补齐。`max_steps` 覆盖轮数并按优化器更新次数计数。产物记录微批与样本呈现次数，包括分布式采样的填充。输入配方与解析后的配置分别保存；`recipe_sha256` 保留输入身份含义。
