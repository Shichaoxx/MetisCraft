# MetisCraft 开发手册

同一条客服消息可以产生两道题。分给哪个队列用 `choice`，是否紧急用 `noul`。MetisCraft 用一份 YAML 配方把这两类判断的训练、校准和评测连起来，产物既能处理 JSONL，也能接收 HTTP 请求。[查看完整请求与实测响应](../cookbook/decision.md)

<nav class="manual-start" aria-label="按手头材料选择入口">
  <a href="../cookbook/first-model.md"><small>第一次使用</small>在 CPU 上跑通流程</a>
  <a href="../cookbook/own-task.md"><small>已有标注数据</small>训练自己的模型</a>
  <a href="../serving.md"><small>已有运行目录</small>加载产物并预测</a>
</nav>

## 用手头的文件选命令 { #commands }

下面的命令适用于 **MetisCraft 0.2.0**。先在 CPU 教程目录准备输入。如果已有运行目录，把 `RUN` 设为它的路径。切换操作只会更新命令，页面不会执行程序。

<div data-commands hidden></div>

| 现有文件 | 要查什么 | 结果 |
| --- | --- | --- |
| `recipe.yaml` | `config check` 检查配方、数据和本地基座 | 数据版本、基座哈希和输出根目录 |
| `artifact/` 和 `records.jsonl` | [按批量预测](../serving.md#streaming)，可调 `--batch-size` | 顺序与输入一致的 `predictions.jsonl` |
| `artifact/` 和已导入的数据集 | [评测并导出](../serving.md#report)，指定 `--output-dir dev-eval` | 汇总指标与逐题预测，可直接交给 `report` |
| `eval/dev.predictions.jsonl` | [按类别查错](../serving.md#report)，无需加载权重 | `per_class` 和 `confusions`，含样本数和误判方向 |

编辑器需要配方字段提示时，执行 `metiscraft config schema > recipe.schema.json`，把生成的 JSON Schema 关联到配方 YAML。跨字段约束和本地文件仍由 `config check` 验证。

## 安装与首次运行

按[安装说明](../installation.md)选择环境。运行 `metiscraft --version` 核对安装包。使用源码时还要记录 `git rev-parse HEAD`，因为不同提交可能显示相同的包版本。

- **0.1.0 和 0.2.0** 均支持答案 token、标量头的列表与独立候选布局。[CPU 教程](../cookbook/first-model.md)用随机微型基座完成两步训练，验证从导入数据到服务调用的流程。
- **正式版 0.2.0** 新增 JevForge 提示与 Kev 指针头。[成对实验](../../../recipes/banking77_jevlike/README.md)依赖配套源码和本地数据准备脚本。复跑时采用同一提交的代码和配方。

## 数据、训练与校准

![一份配方：从封存输入到哈希绑定产物与受控服务](../../visuals/figures/atlas-system-lifecycle.zh.svg)

0.1.0 流程图 · [浅色 SVG](../../visuals/figures/atlas-system-lifecycle.zh.svg) · [深色 SVG](../../visuals/figures/atlas-system-lifecycle.zh.dark.svg)

| 步骤 | 操作 | 检查点 |
|---|---|---|
| 01　定义任务 | 在 [Record](../data.md) 中写明问题、候选和监督 | 同一条消息的两道题共用分组，保留各自的 `id` 和 `task_id` |
| 02　准备数据 | 内置数据集用 `data prepare`，本地清单用 `data import` | 执行 `data verify`，用 `data show` 抽查标签与划分 |
| 03　配置模型 | [准备基座与配方](../training.md)，用 `config show` 检查解析结果 | 核查模型路径、读出、长度上限和微调方式 |
| 04　训练与校准 | `train` 在 `train` 划分拟合模型，用 `calib` 拟合温度 | 保留运行目录中的配置、数据版本及基座身份 |
| 05　评测 | 用开发集选方案，冻结后再查看独立测试集 | 对照 `report.md` 中的模型、温度校准和先验结果，回查逐题输出 |

在 CPU 教程导出的工作区内，完成数据导入后可以先检查配置和样本。下面的命令不会启动训练。

```bash
metiscraft config show recipe.yaml
metiscraft data show quickstart --version synthetic-v1 --split train -n 2 --data-root ./data
```

`config show` 解析配方、覆盖项和路径。在 0.2.0 中，可用 [`metiscraft config check recipe.yaml`](../training.md#preflight) 进一步核查本地数据与基座。可用显存需单独确认。正式训练前检查教程遗留的 `train.max_steps`，它会覆盖轮数设置。[选择训练方式](../training.md#finetuning) · [配方字段参考](../../cookbook/recipe-reference.md)

## 预测与服务

先找到包含 `artifact/` 的运行目录。校准文件放在相邻的 `calibration/` 中，加载器会校验它与产物的绑定关系。[模型结构与训练产物](model-and-artifacts.md)

- **批量文件**　`metiscraft predict` 按输入顺序输出 JSONL。Record 支持全部四种判断，包括多标签。
- **Python**　用 `Predictor.load` 加载一次，随后调用 `predict_records`。查看每条输出的原始分数、概率、决策和校准回退信息。
- **HTTP**　安装 `serve` 依赖组后用 `metiscraft serve` 启动服务。`/v1/systemone` 支持 `noul`、`choice` 和 `score`。多任务模型需要将问题名映射到训练时的任务 ID。

[预测命令与任务映射](../serving.md) · [字段语义和 Python 示例](../interfaces.md#predict-example) · [原理与张量](../tensor-analysis/index.md)

## 常见问题 { #troubleshooting }

| 现象 | 建议处理 |
|---|---|
| 配方拒绝 `pointer` 或 `jevforge` | 对照[版本差异](../compatibility.md#source-features)，核查正在使用的包和配方是否来自同一提交 |
| 导入提示已有版本或跨划分重叠 | 比对清单、输入哈希与分组，修正划分后用新版本导入，保留历史数据 |
| 输入超长或显存不足 | 先核查候选是否放得下，再减小微批量。独立候选布局按每题的候选数展开序列 |
| 基座迁移后无法加载 | 用 `--base-path` 指向内容完全相同的封存目录，核对权重、分词器与来源文件 |
| Python 和 HTTP 的等级分不同 | Record 取概率最大的等级下标，HTTP 取从零开始的等级下标期望。先对齐任务、候选顺序和概率 |

## 技术参考

[接口与产物约定](../interfaces.md) · [运行环境与兼容范围](../compatibility.md) · [能力边界](../limitations.md) · [版本变更](../../../CHANGELOG_zh.md)
