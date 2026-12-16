# SystemOne 决策模型 { #jevlike-决策模型研究 }

> My card was stolen this morning and there are two payments on it that I did not make.

客服系统要先决定**交给谁、要不要加急**，才轮到起草回复。对这条演示消息，[客服模型的实际响应](../cookbook/decision.md)从六个队列中选了 `security`，另一个问题给出约 0.99993 的紧急概率。这是一次预测。衡量分流是否可靠，需要看整批留出消息。

[四种读出实验](#readout-lab) · [开源实现索引](#community) · [五分钟张量导览](../tensor-analysis/walkthrough.md)

## 任务与答案空间

[System One 公开接口](https://docs.typesafe.ai/api/system-one)允许对同一份材料提出多个具名问题。这里用 **JevLike** 指在给定答案空间内做判断的模型。下面的计算过程来自可查的开源实现，私有服务的内部结构仍未知。

| 要做的决定 | 怎样提问 | 应该怎么评测 |
| --- | --- | --- |
| 意图识别与客服路由 | `choice` 从队列中选一个，可加范围外选项 | 队列准确率、范围外召回率 |
| Agent 工具选择 | `choice` 在可用工具和转人工之间选一个 | 更换说明、重排候选后能否继续选对 |
| 请求加急 | `noul` 如果等到明天，会有损失吗？ | 在给定误报预算下看召回率 |
| 严重程度 | `score` 从低到高分为五级 | 等级误差、跨级误判数 |
| 多主题标注 | `multi_label` 哪些标签同时适用？ | 逐类精确率、召回率与宏平均 F1 |

**先试最简单的办法。** 有明确逾期规则就直接查日期。标签固定、样本充分时，先测 [TF-IDF 和 BERT](../../../recipes/banking77/README.md)。候选或说明会因请求变化时，再评估能读候选文本的模型。撰写解释需要生成模型。缺少判断依据时，应提供“信息不足”或人工复核路径。模型给工具打分后，应用仍须独立检查权限和参数。

把消息放进 `state`，将每道题拆成带稳定 ID 的 Record，再把候选编码成 token。主干生成隐藏向量，**读出**决定从哪些位置取分。单选在同一题的有效候选上归一化，多标签逐项计算概率。MetisCraft 的 Python 与 JSONL 支持表中四种判断，HTTP 支持 `choice`、`noul` 和 `score`。[请求与答案空间](../tensor-analysis/introduction.md) · [接口字段](../interfaces.md)

## 同一道题，四种读出 { #readout-lab }

**安全队列的分数没变，为什么概率会下降？** 先把六个队列简化为安全和支付，再勾选「加入卡务」。下面用 2、1、0.5 作为三个队列的特征值，方便手算。上面的模型实测结果不参与计算。

<div class="so-baseline" role="group" aria-label="独立候选，温度为 1 时的单选概率">
  <div class="so-legend"><span>安全</span><span>支付</span><span>卡务</span></div>
  <div class="so-strip"><b>两项</b><span style="width:73.1%">73.1%</span><span style="width:26.9%">26.9%</span></div>
  <div class="so-strip"><b>三项</b><span style="width:62.9%">62.9%</span><span style="width:23.1%">23.1%</span><span style="width:14%">14.0%</span></div>
  <p>独立候选 · 温度 1　安全始终得 2 分，概率却下降了约 10 个百分点。</p>
</div>

<div class="systemone-lab" lang="zh" hidden>
  <fieldset class="so-modes">
    <legend>从哪里取分？</legend>
    <label><input type="radio" name="so-mode" value="token"><span>答案 token</span></label>
    <label><input type="radio" name="so-mode" value="list"><span>列表标量</span></label>
    <label><input type="radio" name="so-mode" value="pairs" checked><span>独立候选</span></label>
    <label><input type="radio" name="so-mode" value="pointer"><span>指针</span></label>
  </fieldset>
  <div class="so-options">
    <label><input type="checkbox" id="so-swap">对调前两项</label>
    <label><input type="checkbox" id="so-add">加入卡务</label>
    <label for="so-temperature">温度 <output for="so-temperature"></output></label>
    <input type="range" id="so-temperature" min="0.5" max="2" step="0.25" value="1" aria-label="温度">
  </div>
  <div class="so-compute">
    <div>
      <p class="so-heading">打分时能读到哪些候选？</p>
      <div class="so-matrix" role="table" aria-label="候选可见性，1 表示可见，0 表示不可见"></div>
      <p class="so-key">行是打分对象，列是候选位置。1 表示可见。</p>
    </div>
    <div>
      <p class="so-heading" data-so-step></p>
      <p data-so-explain></p>
      <code data-so-shape></code>
      <code data-so-calc></code>
    </div>
  </div>
  <div class="so-result" aria-live="polite" aria-atomic="true">
    <div class="so-row"><span>候选</span><span>特征 x</span><span>分数 z</span><span>单选概率</span></div>
    <div data-so-rows></div>
    <div class="so-normalize">
      <p>先把各项分数换成权重 w = exp((z − max z) / 温度)，再用安全的权重除以权重总和。</p>
      <code data-so-probability></code>
    </div>
  </div>
  <p class="so-next"><a data-so-recipes href="../cookbook/index.md#recipes">查看匹配的配方 →</a>　<a href="../metiscraft/index.md#commands">检查本地配方</a></p>
</div>

独立候选、温度为 1 时，安全始终得 2 分。加入卡务后，分母从 1.368 增至 1.591，安全的概率从 **73.1% 降到 62.9%**。切换到列表标量，再对调前两项。支付排在安全前面时，安全也能读到支付，分数变成了 2.25。单独调节温度，看看哪一列会变。

<details class="so-formulas" markdown="1" open>
<summary>手算四条路径</summary>

实验中的 `T`、`D` 和 `V` 分别表示序列长度、隐藏宽度和词表大小。\(x_i\) 是候选特征，\(S=\sum_i x_i\)，\(i\) 从 1 开始。为便于手算，我们给每种读出指定了简化的数值规则。真实模型通过训练学习参数。

| 读出 | 实际取分位置 | 教学分数 |
| --- | --- | --- |
| 答案 token | 整题末位投影到词表，取允许的答案码 | 第一项 \(x_1+S/4\)，其余 \(x_i\) |
| 列表标量 | 同一因果序列的各候选末位，共享打分头 | \(x_i+\sum_{j<i} x_j/4\) |
| 独立候选 | 每个问题与候选独立成行，按所属问题还原 | \(x_i\) |
| 指针 | 题末查询向量与各候选键做缩放点积 | 一维查询 \(S/2\)，键 \(x_i\)，得分 \(Sx_i/2\) |

单选使用 \(p_i=\exp(z_i/\tau)/\sum_j\exp(z_j/\tau)\)。独立候选示例中，加入卡务后，安全的概率为 \(e^2/(e^2+e^1+e^{0.5})\)。增大正温度 \(\tau\) 会让同一组分数的概率更均匀，并保留分数排序。

</details>

[符号和维度](../tensor-analysis/notation.md) · [可运行的概率计算](candidate-scores.md) · [核对真实编码路径](../tensor-analysis/walkthrough.md)

## 方法与开源实现

<span id="community"></span>

选择一种机制，沿着链接检查输入序列、权重形状和一次前向计算。**重训**表示用 MetisCraft 训练同类结构。**原版实测**表示在独立的评测中调用上游发布权重。核查源码或文档只能说明机制。

<div class="so-index" lang="zh">
  <div class="so-filter" hidden>
    <label for="so-filter">查看</label>
    <select id="so-filter">
      <option value="all">全部项目</option>
      <option value="token">答案 token</option>
      <option value="scalar">标量打分</option>
      <option value="pointer">指针读出</option>
      <option value="structured">固定槽位与联合结构</option>
      <option value="encoder">编码器与重排</option>
      <option value="tools">框架与数据</option>
      <option value="trained">有 MetisCraft 训练记录</option>
      <option value="released">原版实测</option>
    </select>
    <output for="so-filter"></output>
  </div>
  <ul>
    <li data-match="token trained"><a href="tev1.md">Tev1-4B</a><span>词表字母与 EOS 训练目标</span><small>准确率复现</small></li>
    <li data-match="scalar trained"><a href="../tensor-analysis/scalar-heads.md">MetisCraft</a><span>同一序列上逐段读取候选</span><small>客服任务训练</small></li>
    <li data-match="scalar trained released"><a href="jevforge.md">JevForge</a><span>独立候选与共享标量头</span><small>重训 · 原版实测</small></li>
    <li data-match="pointer trained released"><a href="kev.md">Kev</a><span>题末查询与候选末位的点积</span><small>重训 · 原版实测</small></li>
    <li data-match="token pointer tools"><a href="../tensor-analysis/architectures-structured.md">JevAny</a><span>指针和直接 token 两条路径</span><small>机制核查</small></li>
    <li data-match="token"><a href="../tensor-analysis/architectures-token.md#jebadiah">jebadiah</a><span>先选词表权重行，再做投影</span><small>机制核查</small></li>
    <li data-match="token"><a href="../tensor-analysis/architectures-token.md#hmm">Hmm</a><span>训练时取字母列，服务另有实现</span><small>机制核查</small></li>
    <li data-match="structured"><a href="../tensor-analysis/architectures-token.md#d3">d3</a><span>固定槽位矩阵与双向注意力</span><small>机制核查</small></li>
    <li data-match="structured"><a href="../tensor-analysis/architectures-token.md#d3-ultra">d3-ultra</a><span>前缀状态复用与问题分叉</span><small>机制核查</small></li>
    <li data-match="structured"><a href="../tensor-analysis/architectures-token.md#mammoth-1">mammoth-1</a><span>从词表头取槽位分数</span><small>机制核查</small></li>
    <li data-match="structured"><a href="../tensor-analysis/architectures-structured.md">Clef</a><span>字段交互与联合打分</span><small>机制核查</small></li>
    <li data-match="encoder"><a href="../tensor-analysis/architectures-encoders.md#gliclass">GLiClass</a><span>文本与标签双向编码</span><small>机制核查</small></li>
    <li data-match="encoder"><a href="../tensor-analysis/architectures-encoders.md#gliner2">GLiNER2</a><span>共享分类头读取标签状态</span><small>机制核查</small></li>
    <li data-match="encoder"><a href="../tensor-analysis/architectures-encoders.md#open-jev">Open-Jev 学生</a><span>句向量与固定类别</span><small>机制核查</small></li>
    <li data-match="encoder"><a href="../tensor-analysis/architectures-encoders.md#setfit">SetFit</a><span>两阶段分类</span><small>机制核查</small></li>
    <li data-match="encoder"><a href="../tensor-analysis/architectures-encoders.md">Qwen3 Reranker</a><span>逐对比较 yes 和 no</span><small>机制核查</small></li>
    <li data-match="tools"><a href="../../support-matrix.md#projects">ms-swift · Unsloth</a><span>决策模型训练与服务接口</span><small>框架</small></li>
    <li data-match="tools"><a href="../../support-matrix.md#projects">tasksource-jev · Open-Jev</a><span>训练数据与来源条款</span><small>数据</small></li>
    <li data-match="tools"><a href="../../support-matrix.md#projects">typed-decisions</a><span>带教师软标签的独立评测</span><small>仅评测</small></li>
  </ul>
</div>

[模型架构图谱](../tensor-analysis/architectures.md) · [固定版本、许可与适配范围](../../support-matrix.md)

## 机制比较与复现证据

**只改一项，哪些分数会动？** 把第二个选项中的 `green` 换为 `red`，对比[三条读出路径的存档分数](../tensor-analysis/readout-comparison.md#candidate-edit)。再看 [959 条 Banking77 消息的六种变体](../../../recipes/banking77_jevlike/README.md)，把重排、换干扰项和改写说明的影响分开。原版权重实验用的是 JevForge-0.8B 和 Kev-0.6B，Kev-4B 专章讲的是架构。

**准确率相近时还要查什么？** [Tev1 4B 复现](../../reproductions/tev1.md)在主集答对 873/1,000 题，上游为 880/1,000。两者有 54 题选择不同。单个种子在公开开发题上的结果无法预测新任务表现。即使准确率不变，校准也可能使迁移集的负对数似然上升。

想用自己的数据验证？先[准备一份带标签的任务](../cookbook/own-task.md)，在独立校准集上拟合温度，最后对照留出集上的任务指标和概率误差。[最佳实践](../../cookbook/best-practices.md) · [训练与校准](../training.md)
