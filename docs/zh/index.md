---
hide:
  - toc
---

<div class="home-hero" markdown="1">
<div class="home-intro" id="jevlike-模型工具包" markdown="1">

<p class="home-eyebrow">决策模型研究与工具包</p>

# *Metis*

一张被盗的银行卡，两笔陌生扣款。模型读完这条消息，要从六个客服队列中选出一个，还要判断是否加急。

[读懂这次判断 →](cookbook/decision.md)　[安装 MetisCraft](installation.md)

</div>
<div class="home-specimen" markdown="1">

## 客服分流 · 实测响应

<blockquote lang="en">My card was stolen this morning and there are two payments on it that I did not make.</blockquote>
<p class="specimen-gloss">今天早上我的卡被偷了，账单上有两笔钱不是我花的。</p>

<svg class="choice-readout" viewBox="0 0 335 156" role="img" aria-label="模型从六个客服队列中选出了安全团队 security。"><use href="../visuals/figures/choice-readout.svg#readout"></use></svg>

<dl class="specimen-decisions">
  <dt>交给谁处理？</dt><dd>安全团队</dd>
  <dt>是否紧急？</dt><dd>模型判为紧急</dd>
</dl>

<div class="specimen-caption" markdown="1">

演示消息，模型实测。[查看请求与响应](cookbook/decision.md)

</div>

<details class="specimen-probabilities"><summary>查看模型给出的概率</summary>
<dl><dt>queue.confidence</dt><dd>0.9999995054983101</dd><dt>urgent.noul</dt><dd>0.9999314182034214</dd></dl>
</details>

</div>
</div>

<nav class="home-actions" aria-label="主要栏目">
  <a href="jevlike/index.md"><strong lang="en">SystemOne</strong><span>模型研究</span><small>比较四种读出，手算一次选择</small></a>
  <a href="metiscraft/index.md"><strong lang="en">MetisCraft</strong><span>开发手册</span><small>检查配方、批量预测与分析误判</small></a>
  <a href="cookbook/index.md"><strong lang="en">Cookbook</strong><span>实验与复现</span><small>试跑 CPU 教程，查找 12 份配方</small></a>
</nav>

## SystemOne 的判断过程 { #理解计算机制 }

客服模型怎样从六个队列中选出一个？[任务与答案空间](tensor-analysis/introduction.md)给出训练样本与实测响应。[候选打分与概率](jevlike/candidate-scores.md)用两道小题解释单选和多标签的差别。[模型架构图谱](tensor-analysis/architectures.md)按实现对照取分位置与计算过程。

[动手切换四种读出](jevlike/index.md#readout-lab)　[查找开源实现](jevlike/index.md#community)

## MetisCraft 支持的任务 { #判断有类型过程有依据 }

Python 和批量预测支持是非、选择、等级和多标签判断。HTTP `/v1/systemone` 支持前三种。

[配方与真实结果](limitations.md) · [数据格式](data.md) · [训练与校准](training.md) · [预测与服务](serving.md)

在已安装 CPU 版 PyTorch 的独立环境中，导出可离线运行的教程。

```bash
python -m pip install 'metiscraft[serve]==0.2.0'
metiscraft init my-first-judge
```

[继续运行 CPU 教程](cookbook/first-model.md) · [版本功能对照](metiscraft/index.md) · [按文件选择命令](metiscraft/index.md#commands)

![一份配方：从封存输入到哈希绑定产物与受控服务](../visuals/figures/atlas-system-lifecycle.zh.svg)

0.1.0 流程图 · [浅色 SVG](../visuals/figures/atlas-system-lifecycle.zh.svg) · [深色 SVG](../visuals/figures/atlas-system-lifecycle.zh.dark.svg) · 更多非张量图谱：[客服分流案例与基线审计](cookbook/decision.md) · [Tev1-4B 复现实证审计](../reproductions/tev1.md#结果与原版对照)

## Cookbook 教程 { #从这里开始 }

<div class="home-paths" markdown="1">

- [认识一次判断](cookbook/decision.md) · 读懂六个客服队列的预测概率和独立的紧急程度判断。
- [跑通第一个模型](cookbook/first-model.md) · 在 CPU 上完成示例，无需下载权重。
- [接入自己的任务](cookbook/own-task.md) · 替换数据和基座模型，沿用同一条训练与部署路径。

</div>

## 改写选项，模型还认得吗？ { #paired }

固定 959 条消息，只改变候选项。改写后，Tev1 答对的题数从 922 降到 833。切换条件，比较三种读出。

<div class="home-study" data-paired-results hidden></div>

同一 Qwen3-0.6B-Base，各重训一次。提示和训练目标也有差异。[逐题对照与限制](../../recipes/banking77_jevlike/README.md) [查看三份重训配方 →](cookbook/index.md?evidence=paired#recipes)

## Tev1 4B 复现结果

[同做 1,000 道题，答对的题数只差 7 道，为什么有 54 道题选了不同答案？](jevlike/tev1.md#相差七道正确题哪些选择变了)

<div class="home-results" markdown="1">
<div markdown="1">

### 主决策集

**87.3%**

1,000 题中答对 873 题 · 原版 Tev1 **88.0%**

</div>
<div markdown="1">

### 政策迁移

**99.33%**

300 题中答对 298 题 · 原版 Tev1 **100%**

</div>
</div>

两项预先设定的准确率指标均达标。复现实验采用单个随机种子，在同一批公开开发题上评测。我们未取得原始训练记录，校准可能使负对数似然变差。

[复现记录与限制](../reproductions/tev1.md) · [训练配方](../../recipes/tev1/README.md)
