# Cookbook

查看一条客服消息的模型输出，在 CPU 上运行自己的训练，或检查已发表的复现实验。运行训练教程前，请按[安装说明](../installation.md)准备环境。

## 实践教程 { #选一条起步路线 }

<div class="start-grid cookbook-paths" markdown="1">

<div markdown="1">

### 客服分流示例 { #01--认识一次判断 }

从一条客服消息到两个业务判断，查看完整请求、真实响应与评测依据。

[看真实案例](decision.md) →

</div>
<div markdown="1">

### CPU 训练 { #02--跑通第一个模型 }

无需 GPU 或下载权重。从随机小模型开始，走完训练、校准、评测和 HTTP 调用。

[开始 CPU 教程](first-model.md) →

</div>
<div markdown="1">

### 自定义任务 { #03--接入自己的任务 }

替换标注数据与真实基座，用同一份配方产出可加载、可评测的模型。

[接入业务数据](own-task.md) →

</div>
</div>

## 实验配方与结果 { #从一道题到一个应用 }

按问题选择配方。打开实验名查看数据来源、训练命令、结果与限制，或下载对应的 YAML。8 组实验共 12 份训练配方，示范和对照运行使用不同的训练条件。

[只看候选变化实验](?evidence=paired#recipes) · [逐类查看误判](../serving.md#report) · [比较四种读出](../jevlike/index.md#readout-lab)

<div id="recipes" data-recipe-index="">
<form hidden="hidden" aria-label="筛选训练配方">
  <label>判断类型<select name="task">
    <option value="">全部</option>
    <option value="choice">选择</option>
    <option value="noul">是非</option>
    <option value="score">等级</option>
    <option value="multi_label">多标签</option>
  </select></label>
  <label>读出方式<select name="readout">
    <option value="">全部</option>
    <option value="answer_token">答案 token</option>
    <option value="list">标量 · list</option>
    <option value="pairs">标量 · pairs</option>
    <option value="pointer">指针</option>
  </select></label>
  <label>实验证据<select name="evidence">
    <option value="">全部</option>
    <option value="task">任务验证</option>
    <option value="paired">成对重训</option>
    <option value="reproduction">准确率复现</option>
    <option value="control">规模对照</option>
    <option value="historical">历史记录</option>
  </select></label>
  <button type="reset">重置</button>
  <output aria-live="polite" data-empty="没有匹配的配方。可放宽条件或重置筛选。" data-count="显示 {n} / 12 份配方"></output>
</form>
<ul role="list">
  <li data-recipe="banking77_support" data-task="choice noul" data-readout="list" data-evidence="task">
    <div><a href="../../../recipes/banking77_support/README.md">客服分流</a><small>同一消息的队列与紧急程度</small></div>
    <div>标量 · list<small>选择 / 是非</small></div>
    <span>任务验证</span>
    <a href="../../../recipes/banking77_support/qwen3-0.6b-base_candidate-scalar.yaml" download="banking77_support_qwen3-0.6b-base_candidate-scalar.yaml" aria-label="下载 客服分流 标量 · list 配方 YAML">YAML ↓</a>
  </li>
  <li data-recipe="banking77" data-task="choice" data-readout="answer_token" data-evidence="task">
    <div><a href="../../../recipes/banking77/README.md">Banking77</a><small>77 个固定意图</small></div>
    <div>答案 token<small>选择</small></div>
    <span>任务验证</span>
    <a href="../../../recipes/banking77/qwen3-0.6b-base_answer-token.yaml" download="banking77_qwen3-0.6b-base_answer-token.yaml" aria-label="下载 Banking77 答案 token 配方 YAML">YAML ↓</a>
  </li>
  <li data-recipe="banking77" data-task="choice" data-readout="list" data-evidence="task">
    <div><a href="../../../recipes/banking77/README.md">Banking77</a><small>77 个固定意图</small></div>
    <div>标量 · list<small>选择</small></div>
    <span>任务验证</span>
    <a href="../../../recipes/banking77/qwen3-0.6b-base_candidate-scalar.yaml" download="banking77_qwen3-0.6b-base_candidate-scalar.yaml" aria-label="下载 Banking77 标量 · list 配方 YAML">YAML ↓</a>
  </li>
  <li data-recipe="clinc150" data-task="choice" data-readout="list" data-evidence="task">
    <div><a href="../../../recipes/clinc150/README.md">CLINC150</a><small>150 个意图和范围外选项</small></div>
    <div>标量 · list<small>选择</small></div>
    <span>任务验证</span>
    <a href="../../../recipes/clinc150/qwen3-0.6b-base_candidate-scalar.yaml" download="clinc150_qwen3-0.6b-base_candidate-scalar.yaml" aria-label="下载 CLINC150 标量 · list 配方 YAML">YAML ↓</a>
  </li>
  <li data-recipe="boolq" data-task="noul" data-readout="answer_token" data-evidence="task">
    <div><a href="../../../recipes/boolq/README.md">BoolQ</a><small>基于短文判断是非</small></div>
    <div>答案 token<small>是非</small></div>
    <span>任务验证</span>
    <a href="../../../recipes/boolq/qwen3-0.6b-base_answer-token.yaml" download="boolq_qwen3-0.6b-base_answer-token.yaml" aria-label="下载 BoolQ 答案 token 配方 YAML">YAML ↓</a>
  </li>
  <li data-recipe="sst5" data-task="score" data-readout="answer_token" data-evidence="task">
    <div><a href="../../../recipes/sst5/README.md">SST-5</a><small>五级情感判断</small></div>
    <div>答案 token<small>等级</small></div>
    <span>任务验证</span>
    <a href="../../../recipes/sst5/qwen3-0.6b-base_answer-token.yaml" download="sst5_qwen3-0.6b-base_answer-token.yaml" aria-label="下载 SST-5 答案 token 配方 YAML">YAML ↓</a>
  </li>
  <li data-recipe="go_emotions" data-task="multi_label" data-readout="list" data-evidence="historical">
    <div><a href="../../../recipes/go_emotions/README.md">GoEmotions</a><small>正例加权修复后待重跑</small></div>
    <div>标量 · list<small>多标签</small></div>
    <span>历史记录</span>
    <a href="../../../recipes/go_emotions/qwen3-0.6b-base_candidate-scalar.yaml" download="go_emotions_qwen3-0.6b-base_candidate-scalar.yaml" aria-label="下载 GoEmotions 标量 · list 配方 YAML">YAML ↓</a>
  </li>
  <li data-recipe="tev1" data-task="choice score" data-readout="answer_token" data-evidence="reproduction">
    <div><a href="../../../recipes/tev1/README.md">Tev1 · 4B</a><small>主集与迁移集准确率均达标</small></div>
    <div>答案 token<small>选择 / 等级</small></div>
    <span>准确率复现</span>
    <a href="../../../recipes/tev1/qwen3.5-4b_chat-completion.yaml" download="tev1_qwen3.5-4b_chat-completion.yaml" aria-label="下载 Tev1 · 4B 答案 token 配方 YAML">YAML ↓</a>
  </li>
  <li data-recipe="tev1" data-task="choice score" data-readout="answer_token" data-evidence="control">
    <div><a href="../../../recipes/tev1/README.md">Tev1 · 2B</a><small>仅主集准确率达标</small></div>
    <div>答案 token<small>选择 / 等级</small></div>
    <span>规模对照</span>
    <a href="../../../recipes/tev1/qwen3.5-2b_chat-completion.yaml" download="tev1_qwen3.5-2b_chat-completion.yaml" aria-label="下载 Tev1 · 2B 答案 token 配方 YAML">YAML ↓</a>
  </li>
  <li data-recipe="banking77_jevlike" data-task="choice" data-readout="answer_token" data-evidence="paired">
    <div><a href="../../../recipes/banking77_jevlike/README.md">Tev1 · 0.6B</a><small>候选变化 · 对话模板</small></div>
    <div>答案 token<small>选择</small></div>
    <span>成对重训</span>
    <a href="../../../recipes/banking77_jevlike/tev1.yaml" download="banking77_jevlike_tev1.yaml" aria-label="下载 Tev1 · 0.6B 答案 token 配方 YAML">YAML ↓</a>
  </li>
  <li data-recipe="banking77_jevlike" data-task="choice" data-readout="pairs" data-evidence="paired">
    <div><a href="../../../recipes/banking77_jevlike/README.md">JevForge · 0.6B</a><small>候选变化 · 独立打分</small></div>
    <div>标量 · pairs<small>选择</small></div>
    <span>成对重训</span>
    <a href="../../../recipes/banking77_jevlike/jevforge.yaml" download="banking77_jevlike_jevforge.yaml" aria-label="下载 JevForge · 0.6B 标量 · pairs 配方 YAML">YAML ↓</a>
  </li>
  <li data-recipe="banking77_jevlike" data-task="choice" data-readout="pointer" data-evidence="paired">
    <div><a href="../../../recipes/banking77_jevlike/README.md">Kev · 0.6B</a><small>候选变化 · 读取选项末位</small></div>
    <div>指针<small>选择</small></div>
    <span>成对重训</span>
    <a href="../../../recipes/banking77_jevlike/kev.yaml" download="banking77_jevlike_kev.yaml" aria-label="下载 Kev · 0.6B 指针 配方 YAML">YAML ↓</a>
  </li>
</ul>
</div>

配方使用本地封存的[预训练基座](../training.md)。主线的 Banking77 配方使用去重后的校准集，成对重训另需[配套源码](../compatibility.md#source-features)。正式版 0.1.0 可从上方 CPU 教程起步。

## 三个值得复查的结果 { #comparisons }

**同一批消息，换一种读出会怎样？** [Banking77](../../../recipes/banking77/README.md) 的 3,080 条测试消息上，答案 token 和列表标量头分别达到 92.8% 和 92.7% 准确率。两份历史配方的输入长度上限不同。比较 TF-IDF、冻结 BERT 和全参 BERT 时还要留意校准集去重前后的差别。

**只改选项描述，答案会变吗？** [成对实验](../../../recipes/banking77_jevlike/README.md)让每条消息经历原题和五种变体。959 条消息中，MetisCraft 重训的 JevForge 从原题答对 926 条降至改写后答对 785 条。三种重训使用相同基座，作者发布的两份权重另作推理对照。

**准确率接近，哪些题还会选错？** [Tev1 4B 复现](../../reproductions/tev1.md)在主集答对 873/1,000，原版答对 880/1,000。两者在 54 题上选择不同。复现记录还列出了迁移集、单种子与训练历史缺失的限制。

[读出与校准最佳实践](../../cookbook/best-practices.md) · [建模原则](../../cookbook/principles.md) · [五分钟张量导览](../tensor-analysis/walkthrough.md)

<div class="cookbook-guide" data-metis-theme="light" data-metis-light-src="../../visuals/figures/metis-guide-chibi.webp" data-metis-light-full-src="../../visuals/figures/metis-guide-chibi.png" data-metis-dark-src="../../visuals/figures/metis-guide-night.webp" data-metis-dark-full-src="../../visuals/figures/metis-guide-night.png" data-metis-light-alt="小墨戴花羽贝雷帽，低头读星图书" data-metis-dark-alt="小墨穿星月礼装，从星图书上抬头仰望" markdown="1">

<figure class="cookbook-avatar"><a data-metis-full href="../../visuals/figures/metis-guide-chibi.png" target="_blank" rel="noopener" aria-label="在新标签页查看小墨插图"><img data-metis-portrait loading="lazy" decoding="async" src="../../visuals/figures/metis-guide-chibi.webp" alt="小墨戴花羽贝雷帽，低头读星图书" width="160" height="160"></a></figure>

<div class="cookbook-guide-copy" markdown="1">

## 小墨便签 · 实验记录 { #metis--阅读向导 }

训练结束后，打开运行目录里的 `report.md`。同一目录下的 `eval/metrics.json` 保存可供程序读取的指标。

</div>
</div>

## 手册与参考 { #需要时查阅 }

- [安装](../installation.md)与[支持范围](../limitations.md)。
- [运行环境、接口与产物兼容范围](../compatibility.md)。
- [Record JSONL 与数据清单](../data.md)。
- [基座准备与配方设置](../training.md)。
- [预测、HTTP 与任务映射](../serving.md)。
- [配方字段参考](../../cookbook/recipe-reference.md)与[原理与张量解析](../tensor-analysis/index.md)。

[English](../../en/cookbook/index.md)
