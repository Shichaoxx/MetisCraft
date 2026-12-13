# 安装

本页安装的是 **0.1.0 正式版**。如需验证 0.2.0rc1 的指针读出与配方预检查，请在对应源码目录使用下方开发安装命令，记录提交号。

MetisCraft 要求 Python **3.10 或更高版本**。建议从 Python 3.11 的独立虚拟环境开始。
下列命令使用 POSIX shell。快速上手只需要 CPU 版 PyTorch；真实模型训练需要与所选模型
匹配的 PyTorch 构建和硬件。

## 从 PyPI 安装

在新的虚拟环境中安装固定版本和 HTTP 快速上手所需的依赖。

```bash
python -m pip install 'metiscraft[serve]==0.1.0'
```

## 从正式版 wheel 安装

`0.1.0` 已在 [GitHub 发布](https://github.com/Shichaoxx/MetisCraft/releases/tag/v0.1.0)，发行包通过 GitHub 附件提供。

[下载 wheel](https://github.com/Shichaoxx/MetisCraft/releases/download/v0.1.0/metiscraft-0.1.0-py3-none-any.whl) · [下载源码发行包](https://github.com/Shichaoxx/MetisCraft/releases/download/v0.1.0/metiscraft-0.1.0.tar.gz) · [SHA256SUMS](https://github.com/Shichaoxx/MetisCraft/releases/download/v0.1.0/SHA256SUMS)

在独立 Python 环境中安装适用的 PyTorch，然后在下载目录运行以下命令。`serve` 扩展提供 HTTP 服务依赖。

```bash
sha256sum -c SHA256SUMS --ignore-missing
python -m pip install './metiscraft-0.1.0-py3-none-any.whl[serve]'
metiscraft --version
```

<details markdown="1">
<summary>小墨便签 · 检查当前安装版本</summary>

<aside class="metis-reading-note" data-metis-theme="light" data-metis-light-src="../visuals/figures/metis-guide-chibi.webp" data-metis-light-full-src="../visuals/figures/metis-guide-chibi.png" data-metis-dark-src="../visuals/figures/metis-guide-night.webp" data-metis-dark-full-src="../visuals/figures/metis-guide-night.png" data-metis-light-alt="小墨戴花羽贝雷帽，低头读星图书" data-metis-dark-alt="小墨穿星月礼装，从星图书上抬头仰望" aria-label="小墨阅读提示" markdown="1">

<figure class="metis-reading-avatar"><a data-metis-full href="../visuals/figures/metis-guide-chibi.png" target="_blank" rel="noopener" aria-label="在新标签页查看小墨插图"><img data-metis-portrait loading="lazy" decoding="async" src="../visuals/figures/metis-guide-chibi.webp" alt="小墨戴花羽贝雷帽，低头读星图书" width="120" height="120"></a></figure>

<div class="metis-reading-copy"><p>在刚才安装软件的终端运行 <code>metiscraft --version</code>。按本页命令安装时，预期输出是 <code>metiscraft 0.1.0</code>。如果版本不同，运行 <code>python -m pip show metiscraft</code>，核对 <code>Version</code> 和 <code>Location</code> 是否对应当前虚拟环境。</p></div>
</aside>

</details>

## 从源码安装

从固定的 `v0.1.0` 标签获取与本次发行对应的源码。

```bash
git clone --branch v0.1.0 --depth 1 https://github.com/Shichaoxx/MetisCraft.git
cd MetisCraft
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install '.[serve]'
metiscraft --version
```

如果需要特定的 CPU 或 CUDA 版本，先在这个环境中安装对应的 PyTorch，再安装
MetisCraft。工具包使用当前环境里的 PyTorch。

本版本已验证的 Python 支持范围为 3.10 和 3.11。安装元数据中的最低版本要求不代表
已验证更高版本 Python 或全部依赖组合。已验证环境、接口边界与产物加载策略见
[兼容范围与支持约定](compatibility.md)。

## 可选依赖

| 依赖组 | 用途 |
|---|---|
| `serve` | HTTP 服务所需的 FastAPI 和 Uvicorn |
| `reproduce` | 外部数据构建脚本所需的 `datasets` 和 Jinja2，包括 Tev1 |
| `dev` | 测试、代码检查与开发验证 |

在仓库中开发时使用：

```bash
python -m pip install -e '.[dev,serve,reproduce]'
```

安装包本身不会下载模型权重或数据集。[快速上手](quickstart.md)会在安装后自行生成小规模
本地输入。

[English](../en/installation.md)
