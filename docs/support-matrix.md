# 生态与支持矩阵

[逐项目模型架构图谱](zh/tensor-analysis/architectures.md)：按固定版本核对 token 组织、主干配置、读出矩阵与证据范围。

固定版本材料主要核对于 2026-11-03 至 05，JevAny 与框架定位补充核对于 2026-11-07。2026-11-29 新增了三种读出的成对实验，并单独记录了第三方发布权重的运行。[成对实验](../recipes/banking77_jevlike/README.md)

统一决策工具包已经存在，包括 JevAny 和 ms-swift 的决策能力。MetisCraft 定位是连接自有数据、训练、校准、评测与服务的 JevLike 工具包；价值通过可核查配方与实际使用路径体现，不宣称首个或唯一。

## 已运行配方架构

架构由**基座、读出和训练目标**共同确定。下表链接已经保存训练与评测记录的配方：Tev1 对照第三方公开结果，其余为数据集任务验证，不表示复现了同名第三方模型。

| 配方与记录 | 基座与微调 | 读出／训练目标 | 证据定位 |
|---|---|---|---|
| [Tev1 4B](reproductions/tev1.md) | Qwen3.5-4B `851bf6e8`；LoRA r=8 | 答案 token；全词表 `completion`，字母 + EOS | 主集与迁移集均达到预定准确率标准；历史托管训练未恢复。 |
| [Tev1 2B 对照](../recipes/tev1/README.md) | Qwen3.5-2B `15852e8c`；LoRA r=8 | 答案 token；同上 | 仅主集达到原定标准，不能替代 4B 结果。 |
| [Banking77](../recipes/banking77/README.md) | Qwen3-0.6B-Base；LoRA r=16 | 答案 token／scalar-list；分类 CE | 两种读出有记录；长度上限不同，不是只改读出的严格消融。 |
| [Banking77 开源对照](../recipes/banking77/README.md) | 词级 TF-IDF、冻结 BERT、全参数微调 BERT | 逻辑回归或 BERT 分类头 | 2026-11-29 在相同训练和测试消息上运行。校准集排除了两条与测试集重复的消息。 |
| [客服分流](../recipes/banking77_support/README.md) | Qwen3-0.6B-Base；LoRA r=16 | scalar-list；choice CE + noul BCE | Banking77 衍生教学任务，保留真实请求与响应。 |
| [BoolQ](../recipes/boolq/README.md) | Qwen3-0.6B-Base；LoRA r=16 | 答案 token；yes/no logit 差值上的 BCE | 是非判断任务验证。 |
| [SST-5](../recipes/sst5/README.md) | Qwen3-0.6B-Base；LoRA r=16 | 答案 token；等级代码分类 CE | 五级 `score` 任务验证。 |
| [GoEmotions](../recipes/go_emotions/README.md) | Qwen3-0.6B-Base；LoRA r=16 | scalar-list；逐标签 sigmoid、加权 BCE | 已记录训练早于先验修正；修正后仅有离线诊断，尚无重新训练结果。 |
| [CLINC150](../recipes/clinc150/README.md) | Qwen3-0.6B-Base；LoRA r=16 | scalar-list；151 候选分类 CE | 包含范围外 null 选项的意图任务验证。 |

上述 0.6B 配方均使用[固定的 Qwen3-0.6B-Base 配置](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/config.json)：28 层因果主干、隐藏宽度 1,024。配方指定 `all-linear` LoRA，r=16、alpha=32、dropout=0.05；scalar-list 另用共享 MLP `1024 → 256 → 1` 对候选末位表示打分。候选位于同一因果序列，不能视为独立 pairs。机制见[答案 token](zh/tensor-analysis/answer-token.md)与[标量头](zh/tensor-analysis/scalar-heads.md)；Tev1 的 32 层混合主干和张量链见[复现页架构说明](reproductions/tev1.md)。

## 第三方项目与固定版本对照

<span id="projects"></span>

2026-12-12 复查了上游公开说明，表中的架构仍按所列固定版本记录。可以通过 [SystemOne 索引](zh/jevlike/index.md#community)按读出和实验证据筛选。

- [Tev1](https://github.com/togethercomputer/tev1) 给出基于原词表头的训练示例，历史作业设置仍有缺口。[JevForge](https://github.com/zwliJay/jev-forge) 介绍了共享前缀的候选分叉，[Kev](https://github.com/jaredpalmer/kev) 说明了指针头与分题执行。这些运行时细节会影响成本，比较速度前要核对具体实现。
- [JevAny](https://github.com/SimpleJev/JevAny) 另列免训练的 choice-token 方案，可作为两种原生读出之外的对照。[Clef 模型卡](https://huggingface.co/Cloudflare/clef) 说明了联合处理多个问题的结构。这里均未运行上游基准。
- [jebadiah 上游说明](https://github.com/getainode/jebadiah) 现已列出数据构建步骤和哈希清单，[v2 合成数据集](https://huggingface.co/datasets/frontier-infra/jebadiah-synth-v2) 可查看预览。复现时先核查实际训练所用混合比例和每个数据池的哈希，再对齐测试 ID、模板和答案码。这里只确认页面可用。

下表记录外部项目的固定版本来源及本包适配状态。除明确列出的 Tev1 准确率复现外，机制核对不代表已经训练、导入或复现了这些检查点。

| 项目 | 机制与许可依据 | MetisCraft 状态 |
|---|---|---|
| [Tev1][gh-tev1] / [4B weights][hf-tev1] | Qwen3.5-4B + 原 LM head，LoRA SFT；代码 MIT，权重卡未声明许可 | [架构与复现](reproductions/tev1.md)：4B 预定准确率达标；同题逐题核对完成，历史托管训练未恢复 |
| [jebadiah][gh-jebadiah] / [4b-v2][hf-jebadiah] | 答案 token；代码／权重 Apache-2.0 | 同类读出可重训，未复现。已找到合成数据页，未核对训练池哈希 |
| [Hmm][gh-hmm] / [weights][hf-hmm] | 答案 token；代码 MIT，权重 Apache-2.0 | 未复现；仓库不含合成数据与逐题结果 |
| [JevForge][gh-jevforge] / [weights][hf-jevforge] | 独立候选标量头，代码有 MIT 声明，权重 Apache-2.0 | MetisCraft 的 JevForge 格式与标量 pairs 配方已用于文本选择题，并跑了发布的 0.8B 权重。 |
| [Kev][gh-kev] / [weights][hf-kev] | pointer，代码与权重 Apache-2.0 | MetisCraft 实现单题指针读出。成对评测也运行了作者发布的 Kev-0.6B。 |
| [Clef][hf-clef] | 联合 schema；权重 Apache-2.0 | 机制对照；未实现，训练数据／历史配置未核实 |
| [d3][hf-d3] / [d3-ultra][hf-d3ultra] | 固定槽位，Apache-2.0，含非因果注意力要求 | 架构来源对照 |
| [mammoth-1][hf-mammoth] | readout.json 声明 slot_lm、256 槽；MIT | 固定源码核对 slot_lm 与块内双向 full-attention；实际训练历史、6.21M 数据、72×GB300 为作者报告，未复现 |
| [ms-swift][gh-msswift] | 决策训练／推理／温度校准；Apache-2.0 | 已有框架能力；MetisCraft 未接入其头格式或后端 |
| [Unsloth][gh-unsloth] | 决策模型接口；仓库 Apache-2.0，所核 decision.py 为 AGPL-3.0-only | 只作来源对照，未运行或复制决策实现 |
| [tasksource-jev][ds-tasksource] | 数据；逐行 license_use，754 源中 440 标记可商用 | 注册名 tasksource_jev；训练筛选 license_use=commercial，不把数据集整体视为统一授权 |
| [Open-Jev][ds-openjev] | 数据；CC0-1.0 仅覆盖作者生成内容 | 注册名 open_jev；移除 metadata_json 防泄漏，上游引入题面须单独核许可 |
| [typed-decisions][ds-typed] | 基准；Apache-2.0，教师采样均值标签 | 注册名 typed_decisions，仅评测；教师未公开，不能把软标签当作无噪声真值 |
| [JevAny][gh-jevany] | 独立工具包，direct-token／pointer；代码 Apache-2.0 | 已核 README、pyproject、train.py；有数据／训练／评测／服务入口，未运行其配方或适配检查点 |

## 实现与复现的含义

当前源码支持答案 token、scalar-list、scalar-pairs 和文本选择题的单题指针读出。Predictor 加载 MetisCraft 产物。成对评测通过作者的加载器运行发布权重。[七类读出对照](zh/tensor-analysis/readout-comparison.md) · [成对评测](../recipes/banking77_jevlike/README.md)

“可训练同类模型”表示读出和题型能表达该任务，不表示恢复相同模型。原版规模、数据、答案空间、提示与优化协议不同，数字不能直接横比。

已完成的 [Tev1 4B 复现](reproductions/tev1.md)为主集 873/1,000（87.3%，原版 88.0%）、政策迁移 298/300（99.33%，原版 100%）；一致率 94.6%／99.33%。数据 21 个哈希与逐题输入一致。单种子、公开开发题、历史超参缺失和 NLL 恶化限制均保留。

## 证据等级与限制

- `source-verified`：核查固定版本源码、配置或元数据；`doc-verified`：核查模型卡／README／官方文档；`author-reported`：作者或榜单自报；`unverified`：未核查。核查机制不等于复跑其准确率。
- jebadiah 的 300 题报告包括 BoolQ 0.847、MNLI 0.880（299 题）、Banking77 0.700／ECE 0.103。Hmm 自报 typed-decisions 0.709，基座 0.596。这些不同子集数字不是 MetisCraft 实验。
- 未披露训练数据或实际超参会限制独立复现，但不能推广为整个生态不可追溯；单机资源不足也不等于项目不可追溯。
- 权重卡未声明许可不表示自由可用。混合数据按行核查条款；禁止以 Jev／TypeSafe 输出作训练标签的条款须遵守。研究快照不提供统一商业授权。
- typed-decisions 的教师未公开、来源尚有不确定性，因此本包按评测用途处理。教师软概率不是独立的硬标签。

## 框架与标准提案

[ms-swift 官方 Decision 文档](https://swift.readthedocs.io/en/latest/BestPractices/Decision.html)是其功能来源；适配状态与外部能力分别列出。2026-11-07 的核查中，[TRL #8040](https://github.com/huggingface/trl/pull/8040)、[Transformers #50054](https://github.com/huggingface/transformers/pull/50054)与 [#50203](https://github.com/huggingface/transformers/pull/50203)尚未合并；该日期的提案状态不等同于已发布 API，也不推断之后状态。

字段和概率语义见[接口与产物](zh/interfaces.md)，配方操作见 [Cookbook](zh/cookbook/index.md)。

[gh-tev1]: https://github.com/togethercomputer/tev1/tree/1dde7782382c9f49d627153759b8d1deab426ce0
[hf-tev1]: https://huggingface.co/togethercomputer/Tev1-4B-experimental/tree/0b7becf017daa0e5eb222f8ce7483c8c8259c52f
[gh-jebadiah]: https://github.com/getainode/jebadiah/tree/a7e8108fbedaa08faa016bf4aeaa7c281b068639
[hf-jebadiah]: https://huggingface.co/frontier-infra/jebadiah-4b-v2/tree/872ae9509607761d4484ab49270311d9308bba18
[gh-hmm]: https://github.com/n4ze3m/hmm/tree/78d8d4a62a41857ce67d903aadf504580feea832
[hf-hmm]: https://huggingface.co/n4ze3m/Qwen3.5-4B-Hmm/tree/adcef8b4701704a37c33053a8a262a7bd076a511
[gh-jevforge]: https://github.com/zwliJay/jev-forge/tree/039badbafc242b4f8105a59e27f789320efe6e9c
[hf-jevforge]: https://huggingface.co/AndeyTait/JevForge-0.8B/tree/5ca7c0861a0d9b72629a7bc40130a8f154c4840f
[gh-kev]: https://github.com/jaredpalmer/kev/tree/2074cc44256200bb37540103fa4572901faa10f3
[hf-kev]: https://huggingface.co/jaredpalmer/kev-4b/tree/6cfce5c2fa4b4bd64026336ab649c5ca78857d52
[hf-clef]: https://huggingface.co/Cloudflare/clef/tree/cfddda043dd190ef3b01cff449d5ee8cff1e8ec6
[hf-d3]: https://huggingface.co/vllm-sr/d3/tree/62f07e54c6c3a5ff5f695107377edc43e1a86ea8
[hf-d3ultra]: https://huggingface.co/vllm-sr/d3-ultra/tree/ccdcfa611649a59e095e0b5e1732a15cedafadd6
[hf-mammoth]: https://huggingface.co/baselabs/mammoth-1/tree/61cec44c281c693992e3d6ebeb44dd3402dfa186
[gh-msswift]: https://github.com/modelscope/ms-swift/tree/df0bc0fba64dcacd2e9250df4e924ed9e32e290f
[gh-unsloth]: https://github.com/unslothai/unsloth/tree/8d2d7b644a54372576a8e7a022854dca4b8d8c95
[ds-tasksource]: https://huggingface.co/datasets/tasksource/tasksource-jev-typed-decisions/tree/8df2e5c9a33f19a2c2b8febf291c3acb0a91a8a8
[ds-openjev]: https://huggingface.co/datasets/ZefanCai/Open-Jev/tree/c67699e13d0ae25e35b77165a4b6b079bedc8aba
[ds-typed]: https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/c9e8c4167bf9b47edfcba3b9580e69bddd8d9e5a
[gh-jevany]: https://github.com/SimpleJev/JevAny/tree/7832fd7ba3b0ba4205bf9f6d3457a7256e11e24e
