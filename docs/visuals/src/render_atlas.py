"""渲染 MetisCraft 非张量系统与实证图谱（中/英 × 浅/深，共 12 张矢量 SVG）。
Render MetisCraft non-tensor system & evidence atlas plates (zh/en × light/dark = 12 SVGs).

用法 / Usage:
    python docs/visuals/src/render_atlas.py [--preview-dir /tmp/previews]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from atlas_engine import AtlasCanvas

OUT_DIR = Path(__file__).resolve().parents[1] / "figures"


# =============================================================================
# 图 1：MetisCraft 系统架构、完整性链与受控服务路由
# Plate 1: MetisCraft System Architecture, Integrity Chain & Guarded Serving
# =============================================================================
def draw_system_lifecycle(lang: str, theme: str) -> AtlasCanvas:
    zh = lang == "zh"
    c = AtlasCanvas(14.0, 7.75, theme=theme)
    M = 0.34

    # 1. 报头 / Masthead
    y = c.masthead(
        M,
        14.0 - M,
        0.22,
        "METISCRAFT · 系统架构与治理图谱"
        if zh
        else "METISCRAFT · SYSTEM ARCHITECTURE & GOVERNANCE",
        "一份配方：从封存输入到哈希绑定产物与受控服务"
        if zh
        else "One Recipe: Sealed Inputs, Hash-Bound Artifacts & Guarded Serving",
        "把数据划分、本地基座校验、校准哈希绑定与多任务路由统一在同一条可审计工程主干"
        if zh
        else "Unifying split isolation, pinned local bases, hash-bound calibration, "
        "and fail-closed task routing",
        right_tag="v0.1.0 · 可审计工程视图" if zh else "v0.1.0 · System View",
        right_sub="浅色 / 深色双主题矢量图" if zh else "Light / Dark vector plate",
        accent="OCHRE",
    )

    # 2. 3 秒宏观导览带 / 3-second macro ribbon
    steps = (
        [
            ("01", "封存输入", "Record 划分 + 本地基座 SHA256", "COBALT"),
            ("02", "单配方运行", "train / calib / eval 严格隔离", "OCHRE"),
            ("03", "不可变产物", "权重 + 清单 + 校准哈希绑定", "PLUM"),
            ("04", "统一服务路由", "Python · Batch · 显式 HTTP 映射", "SAGE"),
        ]
        if zh
        else [
            ("01", "Sealed Inputs", "Record splits + pinned SHA-256", "COBALT"),
            ("02", "Recipe Run", "Strict train / calib / eval roles", "OCHRE"),
            ("03", "Sealed Artifact", "Weights + manifest + hash bind", "PLUM"),
            ("04", "Unified Serving", "Python · Batch · explicit HTTP", "SAGE"),
        ]
    )
    y = c.macro_ribbon(
        M,
        14.0 - M,
        y + 0.12,
        "宏观全局" if zh else "AT A GLANCE",
        "4 步工程主干" if zh else "4-stage lifecycle",
        steps,
        accent="OCHRE",
        left_w=1.22,
    )

    # 3. 三列正交系统泳道 / Three-column orthogonal system swimlanes
    zy, zh_h = y + 0.16, 4.44
    c1_x0, c1_x1 = M, 3.96
    c2_x0, c2_x1 = 4.46, 8.60
    c3_x0, c3_x1 = 9.10, 14.0 - M

    # ---- Column 1: Sealed Inputs ----
    c.zone_header(
        c1_x0,
        c1_x1,
        zy,
        "01 封存输入" if zh else "01 INPUTS",
        "划分与本地基座契约" if zh else "Splits & local base",
        accent="COBALT",
        fill_h=zh_h,
    )
    bx1, bw1 = c1_x0 + 0.14, (c1_x1 - c1_x0) - 0.28
    b_data = c.card(
        bx1,
        zy + 0.54,
        bw1,
        1.08,
        "Record JSONL 数据划分" if zh else "Record JSONL Splits",
        (
            "train：仅拟合模型与读出参数",
            "calib：仅拟合校准温度参数",
            "dev / test / eval_only：独立评测",
        )
        if zh
        else (
            "train: fits model & readout only",
            "calib: fits temperature only",
            "dev / test / eval_only: eval only",
        ),
        accent="COBALT",
        name="inp-data",
    )
    b_base = c.card(
        bx1,
        zy + 1.80,
        bw1,
        1.14,
        "本地固定基座目录" if zh else "Pinned Local Base",
        (
            "models/<base>/<40-hex commit>",
            "必备 SOURCE.json + SHA256SUMS",
            "拒绝裸 Hub ID、漏列文件与软链",
        )
        if zh
        else (
            "models/<base>/<40-hex commit>",
            "Needs SOURCE.json + SHA256SUMS",
            "Rejects raw Hub ID & symlinks",
        ),
        accent="COBALT",
        name="inp-base",
    )
    b_recipe = c.card(
        bx1,
        zy + 3.12,
        bw1,
        1.14,
        "单一配方 recipe.yaml" if zh else "Single recipe.yaml",
        (
            "指定基座、微调 (LoRA/全量) 与损失",
            "读出二选一：answer_token | scalar",
            "CLI 支持点号覆盖 (train.lr=...)",
        )
        if zh
        else (
            "Sets base, LoRA/full, and loss",
            "Readout: answer_token | scalar",
            "Supports CLI dotted overrides",
        ),
        accent="OCHRE",
        style="core",
        name="inp-recipe",
    )

    # ---- Column 2: Run Directory & Integrity Chain ----
    c.zone_header(
        c2_x0,
        c2_x1,
        zy,
        "02 运行目录" if zh else "02 RUN ARTIFACTS",
        "不可变产物与校验链" if zh else "Immutable run & hash chain",
        accent="OCHRE",
        fill_h=zh_h,
    )
    bx2, bw2 = c2_x0 + 0.14, (c2_x1 - c2_x0) - 0.28
    b_man = c.card(
        bx2,
        zy + 0.54,
        bw2,
        1.08,
        "可复现溯源清单 runs/<task>/<id>/" if zh else "Provenance Manifest runs/<task>/<id>/",
        (
            "config.yaml · config.sha256 · recipe_sha256",
            "git.json · env.json · data.json · model.json",
            "train_log.jsonl（微批与样本呈现计数）",
        )
        if zh
        else (
            "config.yaml · config.sha256 · recipe_sha256",
            "git.json · env.json · data.json · model.json",
            "train_log.jsonl (steps & sample counts)",
        ),
        accent="COBALT",
        name="run-manifest",
    )
    b_art = c.card(
        bx2,
        zy + 1.78,
        bw2,
        1.14,
        "封存产物 artifact/" if zh else "Sealed artifact/",
        (
            "权重/adapter · 读出头 · NOTICE · task_ids",
            "绑定基座内容 SHA-256（篡改即拒载）",
            "历史 v1 缺身份产物默认拒绝加载",
        )
        if zh
        else (
            "weights/adapter · readout · NOTICE · task_ids",
            "Binds base content SHA-256 (tamper-evident)",
            "Legacy v1 without ID refused by default",
        ),
        accent="OCHRE",
        style="core",
        name="run-artifact",
    )
    sub_w = (bw2 - 0.14) / 2
    b_eval = c.card(
        bx2,
        zy + 3.28,
        sub_w,
        0.98,
        "eval/ + report.md",
        (
            "原始 / 校准 / 先验三方对照",
            "eval/metrics.json 可机读",
        )
        if zh
        else (
            "Raw vs calibrated vs prior",
            "Machine-readable metrics",
        ),
        accent="SAGE",
        lsize=6.95,
        name="run-eval",
    )
    b_cal = c.card(
        bx2 + sub_w + 0.14,
        zy + 3.28,
        sub_w,
        0.98,
        "校准 calibration/" if zh else "calibration/",
        (
            "仅由 calib 划分拟合温度",
            "SHA-256 不匹配 → 拒载",
        )
        if zh
        else (
            "Fitted on calib split only",
            "SHA-256 mismatch → reject",
        ),
        accent="PLUM",
        style="tint",
        lsize=6.95,
        name="run-calib",
    )

    # 内部垂直连接：artifact -> eval & artifact -> calibration (哈希绑定)
    ex_mid = (b_eval[0] + b_eval[2]) / 2
    cx_mid = (b_cal[0] + b_cal[2]) / 2
    c.arrow(
        ex_mid,
        b_art[3] + 0.03,
        ex_mid,
        b_eval[1] - 0.03,
        color="SAGE",
        lw=1.05,
        dot=True,
        src="run-artifact",
        dst="run-eval",
    )
    c.arrow(
        cx_mid,
        b_art[3] + 0.03,
        cx_mid,
        b_cal[1] - 0.03,
        color="PLUM",
        lw=1.15,
        dot=True,
        src="run-artifact",
        dst="run-calib",
    )
    c.text(
        ex_mid,
        (b_art[3] + b_eval[1]) / 2,
        "留出评测" if zh else "held-out eval",
        size=6.95,
        color="SAGE",
        bold=True,
        halo="PLATE",
        group="lbl-eval",
        name="lbl-eval",
    )
    c.text(
        cx_mid,
        (b_art[3] + b_cal[1]) / 2,
        "父产物哈希绑定" if zh else "parent SHA-256 bind",
        size=6.95,
        color="PLUM",
        bold=True,
        halo="PLATE",
        group="lbl-bind",
        name="lbl-bind",
    )

    # ---- Column 3: Predictor & Guardrails ----
    c.zone_header(
        c3_x0,
        c3_x1,
        zy,
        "03 加载与服务" if zh else "03 PREDICTOR & SERVING",
        "统一 Predictor.load 与路由护栏" if zh else "Unified loader & routing guards",
        accent="SAGE",
        fill_h=zh_h,
    )
    bx3, bw3 = c3_x0 + 0.14, (c3_x1 - c3_x0) - 0.28
    b_rec = c.card(
        bx3,
        zy + 0.54,
        bw3,
        0.96,
        "Python / 批量 Record JSONL 入口" if zh else "Python & Batch Record JSONL API",
        (
            "支持全部 4 种类型：noul · choice · score · multi_label",
            "Record 自带 task_id；返回决策、概率与基座校验状态",
        )
        if zh
        else (
            "All 4 types: noul · choice · score · multi_label",
            "Carries task_id; returns decision, probs & base status",
        ),
        accent="SAGE",
        name="srv-record",
    )
    b_http = c.card(
        bx3,
        zy + 1.75,
        bw3,
        1.20,
        "HTTP POST /v1/systemone · GET /health",
        (
            "支持 3 种：noul · choice · score（multi_label 走 Record）",
            "单任务自动路由；多任务缺 --task-map 直接报错不猜测",
            "目录迁移可用 --base-path，仍强制校验基座 SHA-256",
        )
        if zh
        else (
            "3 types: noul · choice · score (multi_label → Record)",
            "Multi-task without --task-map fails closed (no guess)",
            "--base-path relocation still verifies content SHA-256",
        ),
        accent="OCHRE",
        style="core",
        name="srv-http",
    )
    b_tmp = c.card(
        bx3,
        zy + 3.12,
        bw3,
        1.14,
        "温度三级回退链（metiscraft.serve.predictor INFO 日志）"
        if zh
        else "3-Tier Temperature Fallback (INFO Audit Log)",
        (
            "① 优先匹配 <task_id>|<kind> 专属温度",
            "② 回退 *|<kind>（记录 task_temperature_unavailable）",
            "③ 回退 T = 1.0（记录 kind_temperature_unavailable）",
        )
        if zh
        else (
            "1. Match exact <task_id>|<kind> temperature",
            "2. Fallback *|<kind> (task_temperature_unavailable)",
            "3. Fallback T = 1.0 (kind_temperature_unavailable)",
        ),
        accent="PLUM",
        style="tint",
        name="srv-temp",
    )

    # ---- 列间正交路由（零穿框、零交叉） / Clean orthogonal inter-column routing ----
    # Col 1 -> Col 2
    c.arrow(
        b_data[2] + 0.03,
        (b_data[1] + b_data[3]) / 2,
        b_man[0] - 0.03,
        (b_man[1] + b_man[3]) / 2,
        color="COBALT",
        lw=1.1,
        dot=True,
        src="inp-data",
        dst="run-manifest",
    )
    c.merge_bus(
        [
            (b_base[2] + 0.03, (b_base[1] + b_base[3]) / 2, "inp-base"),
            (b_recipe[2] + 0.03, (b_recipe[1] + b_recipe[3]) / 2, "inp-recipe"),
        ],
        x_bus=4.20,
        x_dst=b_art[0] - 0.03,
        y_dst=(b_art[1] + b_art[3]) / 2,
        color="OCHRE",
        lw=1.15,
        dst="run-artifact",
    )
    # Col 2 -> Col 3
    c.fork_bus(
        b_art[2] + 0.03,
        (b_art[1] + b_art[3]) / 2,
        x_bus=8.85,
        targets=[
            (b_rec[0] - 0.03, (b_rec[1] + b_rec[3]) / 2, "srv-record"),
            (b_http[0] - 0.03, (b_http[1] + b_http[3]) / 2, "srv-http"),
        ],
        color="OCHRE",
        lw=1.15,
        src="run-artifact",
    )
    c.arrow(
        b_cal[2] + 0.03,
        (b_cal[1] + b_cal[3]) / 2,
        b_tmp[0] - 0.03,
        (b_cal[1] + b_cal[3]) / 2,
        color="PLUM",
        lw=1.15,
        dot=True,
        src="run-calib",
        dst="srv-temp",
    )

    # 4. 底部工程边界栏 / Bottom engineering ledger
    c.ledger(
        M,
        zy + zh_h + 0.16,
        14.0 - 2 * M,
        [
            (
                "源码边界" if zh else "Source Map",
                [
                    "Record (src/metiscraft/data/contract.py) · Recipe (config.py) · "
                    "run_recipe (pipeline.py) · Predictor.load (serve/predictor.py)"
                ],
            ),
            (
                "当前边界" if zh else "v0.1.0 Scope",
                [
                    "Transformers + Predictor 本地推理；"
                    "暂不含 vLLM / SGLang 导出、断点续训、身份认证或生产运维设施。"
                    if zh
                    else "Local Transformers + Predictor serving; excludes vLLM / SGLang export, "
                    "resume-from-checkpoint, auth, or production ops."
                ],
            ),
        ],
        "MetisCraft v0.1.0 · System & Artifact Lifecycle"
        if not zh
        else "MetisCraft v0.1.0 · 系统架构与产物治理图谱",
        accent="OCHRE",
        rail=0.98,
    )
    return c


# =============================================================================
# 图 2：客服分流真实案例走查与 3,080 条留出集核验
# Plate 2: Support Routing Worked Decision & Held-Out Baseline Audit
# =============================================================================
def draw_support_decision(lang: str, theme: str) -> AtlasCanvas:
    zh = lang == "zh"
    c = AtlasCanvas(14.0, 7.75, theme=theme)
    M = 0.34

    # 1. 报头 / Masthead
    y = c.masthead(
        M,
        14.0 - M,
        0.22,
        "COOKBOOK · 真实案例走查与留出集核验"
        if zh
        else "COOKBOOK · WORKED DECISION & HELD-OUT AUDIT",
        "一条客服消息如何穿过双任务打分、温度校准与基线审计"
        if zh
        else "From One Support Message to Dual Typed Decisions & Baseline Audit",
        "演示消息为人工构造；右侧概率、温度与 3,080 条测试指标"
        "均来自实测产物 20261105-101057-30757bf7"
        if zh
        else "Demo text written for illustration; probabilities, temperatures & "
        "3,080 test metrics recorded from run 20261105-101057-30757bf7",
        right_tag="n = 3,080 留出测试" if zh else "n = 3,080 held-out",
        right_sub="Qwen3-0.6B-Base · LoRA r=16",
        accent="OCHRE",
    )

    # 2. 宏观导览带 / Macro ribbon
    steps = (
        [
            ("01", "演示请求输入", "199 输入 token · 0 生成", "COBALT"),
            ("02", "双具名题打分", "queue (6选1) + urgent (是非)", "OCHRE"),
            ("03", "独立温度校准", "calib 拟合 T=1.50 / 1.55", "PLUM"),
            ("04", "留出基线核验", "对比先验基线与置信边界", "SAGE"),
        ]
        if zh
        else [
            ("01", "Demo Request", "199 in · 0 output tokens", "COBALT"),
            ("02", "Dual Scoring", "queue (6-way) + urgent (yes/no)", "OCHRE"),
            ("03", "Split Calibration", "calib fit T=1.50 / T=1.55", "PLUM"),
            ("04", "Baseline Audit", "Check prior & reliability limits", "SAGE"),
        ]
    )
    y = c.macro_ribbon(
        M,
        14.0 - M,
        y + 0.12,
        "读图主线" if zh else "WALKTHROUGH",
        "单条解剖 → 整体核验" if zh else "1 case → 3,080 test",
        steps,
        accent="OCHRE",
        left_w=1.34,
    )

    # 3. 左右双分区 / Two balanced zones (Left: Worked Case, Right: Held-out Evidence)
    zy, zh_h = y + 0.16, 4.44
    lx0, lx1 = M, 8.38
    rx0, rx1 = 8.60, 14.0 - M

    # ---- Left Zone A: Single-Message Recorded Response ----
    c.zone_header(
        lx0,
        lx1,
        zy,
        "A 单条实测响应" if zh else "A RECORDED RESPONSE",
        "同一条消息同时驱动两个独立具名判断"
        if zh
        else "One input message drives two named typed questions",
        accent="OCHRE",
        fill_h=zh_h,
    )

    # Left Input Card (custom structured card)
    ix, iy, iw, ih = lx0 + 0.16, zy + 0.54, 2.74, 2.98
    c.rect(
        ix, iy, iw, ih, fc="CARD", ec="RULE", lw=0.9, r=0.04, group="case-in", name="case-in", z=2
    )
    c.rect(
        ix + 0.015,
        iy + 0.04,
        0.052,
        ih - 0.08,
        fc="COBALT",
        ec="none",
        lw=0,
        r=0.015,
        z=3,
        register=False,
    )
    c.text(
        ix + 0.15,
        iy + 0.22,
        "POST /v1/systemone",
        size=8.0,
        color="COBALT",
        bold=True,
        ha="left",
        register=False,
    )
    c.pill(
        ix + 0.15,
        iy + 0.40,
        iw - 0.30,
        0.26,
        "构造演示消息 · 非线上日志" if zh else "Constructed demo · not live log",
        color="COBALT",
        group="in-badge",
        size=7.0,
        register=False,
    )
    quote_lines = [
        '"My card was stolen this',
        "morning and there are two",
        "payments on it that I did",
        'not make."',
    ]
    for k, ql in enumerate(quote_lines):
        c.text(
            ix + 0.16,
            iy + 0.88 + k * 0.21,
            ql,
            size=7.5,
            color="INK",
            bold=(k == 0),
            ha="left",
            register=False,
        )
    if zh:
        c.text(
            ix + 0.16,
            iy + 1.76,
            "译：今早银行卡被盗，多了两笔陌生扣款。",
            size=7.0,
            color="MUTED",
            ha="left",
            register=False,
        )
    else:
        c.text(
            ix + 0.16,
            iy + 1.76,
            "state field (verbatim English prompt)",
            size=7.0,
            color="MUTED",
            ha="left",
            register=False,
        )
    c.hrule(ix + 0.15, ix + iw - 0.15, iy + 1.98, color="RULE", lw=0.75, z=3)
    meta_lines = (
        [
            "输入 / 输出：199 in · 0 out tokens",
            "模型：metiscraft/banking77_support",
            "标签映射：77 个原始意图 → 2 业务题",
            "响应由模型分数直接构建，无文本生成",
        ]
        if zh
        else [
            "Usage: 199 input · 0 output tokens",
            "Model: metiscraft/banking77_support",
            "Labels: 77 intents → 2 business tasks",
            "Structured JSON built from scores",
        ]
    )
    for k, ml in enumerate(meta_lines):
        c.text(
            ix + 0.16,
            iy + 2.18 + k * 0.20,
            ml,
            size=7.0,
            color="GRAPHITE",
            ha="left",
            register=False,
        )

    # Bottom-left badge card (4-type summary note)
    c.card(
        ix,
        iy + ih + 0.14,
        iw,
        0.64,
        "关键区别：耦合 vs 独立" if zh else "Key: Coupled vs Independent",
        ("queue 共享 6 项分母；urgent 独立打分",)
        if zh
        else ("queue shares 6-way denom; urgent is solo",),
        accent="PLUM",
        style="tint",
        tsize=7.6,
        lsize=6.95,
        name="case-note",
    )

    # Right side of Zone A: Lane 1 (queue choice) + Lane 2 (urgent noul)
    qx, qw = ix + iw + 0.44, (lx1 - 0.16) - (ix + iw + 0.44)
    qy, qh = zy + 0.54, 2.34
    c.rect(
        qx,
        qy,
        qw,
        qh,
        fc="CARD",
        ec="OCHRE",
        lw=1.25,
        r=0.04,
        group="lane-queue",
        name="lane-queue",
        z=2,
    )
    c.rect(
        qx + 0.015,
        qy + 0.04,
        0.052,
        qh - 0.08,
        fc="OCHRE",
        ec="none",
        lw=0,
        r=0.015,
        z=3,
        register=False,
    )
    c.text(
        qx + 0.16,
        qy + 0.21,
        "queue · choice（6 个客服队列耦合 softmax）"
        if zh
        else "queue · choice (6-queue coupled softmax)",
        size=8.0,
        color="INK",
        bold=True,
        ha="left",
        register=False,
    )
    c.text(
        qx + qw - 0.14,
        qy + 0.21,
        "选中: security" if zh else "choice: security",
        size=7.6,
        color="OCHRE",
        bold=True,
        ha="right",
        register=False,
    )
    queues = [
        ("security", "6 意图" if zh else "6 intents", 1.0, "0.99999951", "OCHRE", True),
        ("payments", "19 意图" if zh else "19 intents", 0.0, "2.86e-7", "MUTED", False),
        ("cards", "22 意图" if zh else "22 intents", 0.0, "2.05e-7", "MUTED", False),
        ("account", "8 意图" if zh else "8 intents", 0.0, "1.84e-9", "MUTED", False),
        ("transfers", "11 意图" if zh else "11 intents", 0.0, "1.37e-9", "MUTED", False),
        ("top_up", "11 意图" if zh else "11 intents", 0.0, "1.11e-9", "MUTED", False),
    ]
    bar_x, bar_w = qx + 1.56, qw - 2.66
    for idx, (qid, qcnt, frac, val, col, hi) in enumerate(queues):
        ry = qy + 0.50 + idx * 0.265
        c.text(
            qx + 0.18,
            ry,
            qid,
            size=7.4,
            color="OCHRE" if hi else "INK",
            bold=hi,
            ha="left",
            mono=True,
            register=False,
        )
        c.text(qx + 1.46, ry, qcnt, size=6.95, color="MUTED", ha="right", register=False)
        if frac > 0:
            c.hbar(bar_x, ry - 0.065, bar_w, 0.13, frac, color=col)
        else:
            # 极小概率（< 1e-6）仅画空白轨道 + 极细左端点，避免夸大比例
            # Avoid visually exaggerating probabilities below 1e-6.
            c.rect(
                bar_x,
                ry - 0.065,
                bar_w,
                0.13,
                fc="TRACK",
                ec="none",
                lw=0,
                r=0.022,
                z=3,
                register=False,
            )
            c.rect(
                bar_x, ry - 0.065, 0.025, 0.13, fc=col, ec="none", lw=0, r=0.01, z=4, register=False
            )
        c.text(
            qx + qw - 0.14,
            ry,
            val,
            size=7.2,
            color="OCHRE" if hi else "GRAPHITE",
            bold=hi,
            ha="right",
            mono=True,
            register=False,
        )
    c.text(
        qx + 0.16,
        qy + qh - 0.16,
        "选项 ID 作为稳定业务键，须与训练标签一致；6 项概率之和为 1。"
        if zh
        else "Option IDs act as stable keys matching training labels; 6 probs sum to 1.",
        size=6.95,
        color="MUTED",
        ha="left",
        register=False,
    )

    # Lane 2: urgent (noul)
    uy, uh = qy + qh + 0.16, 1.26
    c.rect(
        qx,
        uy,
        qw,
        uh,
        fc="CARD",
        ec="RULE",
        lw=0.9,
        r=0.04,
        group="lane-urgent",
        name="lane-urgent",
        z=2,
    )
    c.rect(
        qx + 0.015,
        uy + 0.04,
        0.052,
        uh - 0.08,
        fc="SAGE",
        ec="none",
        lw=0,
        r=0.015,
        z=3,
        register=False,
    )
    c.text(
        qx + 0.16,
        uy + 0.21,
        "urgent · noul（独立是非概率）" if zh else "urgent · noul (independent yes/no)",
        size=8.0,
        color="INK",
        bold=True,
        ha="left",
        register=False,
    )
    c.text(
        qx + qw - 0.14,
        uy + 0.21,
        "模型判为紧急" if zh else "model says yes",
        size=7.5,
        color="SAGE",
        bold=True,
        ha="right",
        register=False,
    )
    c.text(
        qx + 0.16,
        uy + 0.47,
        "问题：若等到明天处理，客户是否可能损失资金或无法使用账户？"
        if zh
        else "Q: Could the customer lose money or account access by tomorrow?",
        size=7.0,
        color="GRAPHITE",
        ha="left",
        register=False,
    )
    c.text(
        qx + 0.18,
        uy + 0.78,
        "P(yes)",
        size=7.4,
        color="SAGE",
        bold=True,
        ha="left",
        mono=True,
        register=False,
    )
    c.text(
        qx + 1.46,
        uy + 0.78,
        "10/77 意图" if zh else "10/77 intents",
        size=6.95,
        color="MUTED",
        ha="right",
        register=False,
    )
    c.hbar(bar_x, uy + 0.715, bar_w, 0.13, 0.9999, color="SAGE")
    c.text(
        qx + qw - 0.14,
        uy + 0.78,
        "0.99993142",
        size=7.2,
        color="SAGE",
        bold=True,
        ha="right",
        mono=True,
        register=False,
    )
    c.text(
        qx + 0.16,
        uy + uh - 0.16,
        "与 queue 的 6 选 1 分母解耦，单独输出回答「是」的概率。"
        if zh
        else "Decoupled from the 6-queue softmax; reports independent P(yes).",
        size=6.95,
        color="MUTED",
        ha="left",
        register=False,
    )

    # Fork bus from case-in -> lane-queue & lane-urgent
    c.fork_bus(
        ix + iw + 0.03,
        iy + 1.48,
        x_bus=ix + iw + 0.22,
        targets=[
            (qx - 0.03, qy + qh / 2, "lane-queue"),
            (qx - 0.03, uy + uh / 2, "lane-urgent"),
        ],
        color="OCHRE",
        lw=1.2,
        src="case-in",
    )

    # ---- Right Zone B: Held-Out Evaluation vs Prior Baseline ----
    c.zone_header(
        rx0,
        rx1,
        zy,
        "B 留出集核验" if zh else "B HELD-OUT AUDIT",
        "3,080 条测试消息 · 先验对照与校准" if zh else "3,080 test msgs · prior & calibration",
        accent="SAGE",
        fill_h=zh_h,
    )
    ex, ew = rx0 + 0.15, (rx1 - rx0) - 0.30

    # Card B1: Accuracy vs Prior bars
    b1y, b1h = zy + 0.54, 1.66
    c.rect(
        ex, b1y, ew, b1h, fc="CARD", ec="RULE", lw=0.9, r=0.04, group="ev-acc", name="ev-acc", z=2
    )
    c.rect(
        ex + 0.015,
        b1y + 0.04,
        0.052,
        b1h - 0.08,
        fc="SAGE",
        ec="none",
        lw=0,
        r=0.015,
        z=3,
        register=False,
    )
    c.text(
        ex + 0.15,
        b1y + 0.21,
        "模型准确率 vs 不看消息的先验基线（test, n=3,080）"
        if zh
        else "Model Accuracy vs Label-Prior Baseline (test, n=3,080)",
        size=7.8,
        color="INK",
        bold=True,
        ha="left",
        register=False,
    )
    acc_rows = [
        ("queue 模型" if zh else "queue model", 0.978, "97.8% · F1 0.975", "SAGE", True),
        ("queue 先验" if zh else "queue prior", 0.247, "24.7% (+73.1 pp)", "MUTED", False),
        ("urgent 模型" if zh else "urgent model", 0.986, "98.6% · AUC .995", "COBALT", True),
        ("urgent 先验" if zh else "urgent prior", 0.870, "87.0% (+11.6 pp)", "MUTED", False),
    ]
    ab_x, ab_w = ex + 1.12, ew - 2.48
    for idx, (lbl, frac, val, col, hi) in enumerate(acc_rows):
        ry = b1y + 0.50 + idx * 0.28
        c.text(
            ex + 0.16,
            ry,
            lbl,
            size=7.2,
            color="INK" if hi else "MUTED",
            bold=hi,
            ha="left",
            register=False,
        )
        c.hbar(ab_x, ry - 0.065, ab_w, 0.13, frac, color=col)
        c.text(
            ex + ew - 0.14,
            ry,
            val,
            size=7.1,
            color=col if hi else "MUTED",
            bold=hi,
            ha="right",
            register=False,
        )

    # Card B2: Calibration NLL & ECE drop
    b2y, b2h = b1y + b1h + 0.14, 1.06
    c.card(
        ex,
        b2y,
        ew,
        b2h,
        "温度校准前 → 后（calib 拟合，test 实测）"
        if zh
        else "Before → After Temperature (fit calib, eval test)",
        (
            "queue (T=1.50)：NLL 0.102 → 0.087  ·  ECE 0.010 → 0.006",
            "urgent (T=1.55)：NLL 0.065 → 0.049  ·  ECE 0.012 → 0.008",
            "正温度不改变 argmax 预测，仅改善概率校准误差",
        )
        if zh
        else (
            "queue (T=1.50): NLL 0.102 → 0.087 · ECE 0.010 → 0.006",
            "urgent (T=1.55): NLL 0.065 → 0.049 · ECE 0.012 → 0.008",
            "Positive T preserves argmax while lowering NLL & ECE",
        ),
        accent="PLUM",
        style="tint",
        tsize=7.7,
        lsize=7.0,
        name="ev-cal",
    )

    # Card B3: Epistemic Boundary Caution
    b3y, b3h = b2y + b2h + 0.14, 0.90
    c.card(
        ex,
        b3y,
        ew,
        b3h,
        "边界提示：单条 0.9999 ≠ 系统可靠" if zh else "Boundary: 0.9999 on 1 Item ≠ Reliability",
        (
            "urgent 先验已达 87.0%，不能脱离基线单独解读准确率",
            "公开数据衍生实验不代表生产效果，升级规则须在业务集评测",
        )
        if zh
        else (
            "87.0% urgency prior shows why accuracy needs baseline context",
            "Public-data scenario ≠ production; evaluate escalation rules",
        ),
        accent="CRIMSON",
        style="tint",
        tsize=7.7,
        lsize=7.0,
        name="ev-warn",
    )

    # 4. 底部溯源栏 / Bottom provenance ledger
    c.ledger(
        M,
        zy + zh_h + 0.16,
        14.0 - 2 * M,
        [
            (
                "实测溯源" if zh else "Provenance",
                [
                    "run 20261105-101057-30757bf7 · commit 85fd8ac · PolyAI/banking77@18469841 · "
                    "1×RTX 3090 · 2,242 steps (43 min)"
                ],
            ),
            (
                "接口对照" if zh else "API Scope",
                [
                    "Python / Record 支持 noul · choice · score · multi_label；"
                    "HTTP /v1/systemone 支持前三种，完整请求见 examples/support-request.json。"
                    if zh
                    else "Python / Record supports noul, choice, score, multi_label; HTTP "
                    "/v1/systemone supports the first three (see examples/support-request.json)."
                ],
            ),
        ],
        "MetisCraft Cookbook · 客服分流实测与留出集证据图"
        if zh
        else "MetisCraft Cookbook · Recorded Support Routing Evidence",
        accent="OCHRE",
        rail=0.98,
    )
    return c


# =============================================================================
# 图 3：Tev1-4B 复现全景审计（8 源数据、1,000 题逐题拆解、协议差异与校准反例）
# Plate 3: Tev1-4B Reproduction Audit (8 Sources, 1,000-Item Disagreement, Caveats)
# =============================================================================
def draw_tev1_evidence(lang: str, theme: str) -> AtlasCanvas:
    zh = lang == "zh"
    c = AtlasCanvas(14.0, 7.85, theme=theme)
    M = 0.34

    # 1. 报头 / Masthead
    y = c.masthead(
        M,
        14.0 - M,
        0.22,
        "REPRODUCTION AUDIT · TEV1-4B 实证全景" if zh else "REPRODUCTION AUDIT · TEV1-4B EVIDENCE",
        "Tev1-4B 复现审计：8 源数据校验、54 题分歧拆解与校准反例"
        if zh
        else "Tev1-4B Reproduction Audit: 8-Source Data, 54 Disagreements & Caveats",
        "两项预注册准确率标准均达标；同时保留推理协议差异、单种子限制与政策迁移集 NLL 恶化反例"
        if zh
        else "Both predeclared accuracy criteria passed; protocol differences, "
        "single-seed limits & transfer NLL jump retained",
        right_tag="87.3% / 99.33% 达标" if zh else "87.3% / 99.33% PASS",
        right_sub="run 20261106-183017-f4cb8155",
        accent="COBALT",
    )

    # 2. 宏观导览带 / Macro ribbon
    steps = (
        [
            ("01", "数据哈希对齐", "8 源 37,840 条 · 21/21 哈希", "COBALT"),
            ("02", "预注册门槛通过", "主集 −0.70 pp · 迁移 −0.67 pp", "SAGE"),
            ("03", "54 题分歧拆解", "28 仅原版 − 21 仅重训 = −7", "OCHRE"),
            ("04", "保留负结果", "迁移校准 NLL 0.052→0.099", "CRIMSON"),
        ]
        if zh
        else [
            ("01", "Data Parity", "8 sources · 21/21 hashes", "COBALT"),
            ("02", "Predeclared Pass", "Main −0.70 pp · Transfer −0.67", "SAGE"),
            ("03", "54-Item Split", "28 upstream − 21 ours = −7", "OCHRE"),
            ("04", "Honest Caveat", "Transfer NLL 0.052 → 0.099", "CRIMSON"),
        ]
    )
    y = c.macro_ribbon(
        M,
        14.0 - M,
        y + 0.12,
        "复现脉络" if zh else "AUDIT FLOW",
        "数据 → 对照 → 反例" if zh else "Data → Audit → Limits",
        steps,
        accent="COBALT",
        left_w=1.42,
    )

    # 3. 三栏实证画布 / Three balanced empirical columns
    zy, zh_h = y + 0.16, 4.54
    c1_x0, c1_x1 = M, 4.44
    c2_x0, c2_x1 = 4.62, 9.68
    c3_x0, c3_x1 = 9.86, 14.0 - M

    # ---- Col 1: Data Mix & Split Isolation ----
    c.zone_header(
        c1_x0,
        c1_x1,
        zy,
        "01 数据构成" if zh else "01 DATA MIX",
        "37,840 训练条 · 21 哈希全匹配" if zh else "37,840 train · 21/21 hashes",
        accent="COBALT",
        fill_h=zh_h,
    )
    d1x, d1w = c1_x0 + 0.14, (c1_x1 - c1_x0) - 0.28
    d1y, d1h = zy + 0.54, 2.74
    c.rect(
        d1x,
        d1y,
        d1w,
        d1h,
        fc="CARD",
        ec="RULE",
        lw=0.85,
        r=0.04,
        group="data-mix",
        name="data-mix",
        z=2,
    )
    c.rect(
        d1x + 0.015,
        d1y + 0.04,
        0.052,
        d1h - 0.08,
        fc="COBALT",
        ec="none",
        lw=0,
        r=0.015,
        z=3,
        register=False,
    )
    c.text(
        d1x + 0.15,
        d1y + 0.20,
        "8 个训练来源（16.93M token · 最长 1,526）"
        if zh
        else "8 Training Sources (16.93M tok · max 1,526)",
        size=7.6,
        color="INK",
        bold=True,
        ha="left",
        register=False,
    )
    sources = [
        ("合成政策判断" if zh else "Synth policy", 13500, "COBALT"),
        ("优先级路由" if zh else "Priority route", 6000, "COBALT"),
        ("MultiNLI", 5000, "SAGE"),
        ("合成研究分类" if zh else "Synth research", 3840, "COBALT"),
        ("BoolQ", 3000, "SAGE"),
        ("Banking77", 3000, "SAGE"),
        ("SST-5 (score)", 2000, "OCHRE"),
        ("AG News", 1500, "SAGE"),
    ]
    sb_x, sb_w = d1x + 1.24, d1w - 1.94
    for idx, (sname, cnt, col) in enumerate(sources):
        ry = d1y + 0.47 + idx * 0.255
        c.text(d1x + 0.16, ry, sname, size=7.0, color="GRAPHITE", ha="left", register=False)
        c.hbar(sb_x, ry - 0.06, sb_w, 0.12, cnt / 13500.0, color=col)
        c.text(
            d1x + d1w - 0.12,
            ry,
            f"{cnt:,}",
            size=7.0,
            color="INK",
            bold=(idx == 0),
            ha="right",
            mono=True,
            register=False,
        )
    c.text(
        d1x + 0.15,
        d1y + d1h - 0.14,
        "蓝=确定性合成 · 绿=公开 choice · 陶=有序 score"
        if zh
        else "Blue=rule synth · Green=public choice · Clay=score",
        size=6.9,
        color="MUTED",
        ha="left",
        register=False,
    )

    c.card(
        d1x,
        d1y + d1h + 0.14,
        d1w,
        1.00,
        "划分隔离与提示还原（43,708 条）" if zh else "Split Isolation & Prompt Parity (43,708)",
        (
            "train 37,840 | calib 2,448 + dev 2,120 (组哈希)",
            "test 1,000 (主集) | eval_only 300 (政策迁移)",
            "无输入或组重叠；混合训练产物不标可商用",
        )
        if zh
        else (
            "train 37,840 | calib 2,448 + dev 2,120 (group hash)",
            "test 1,000 (main) | eval_only 300 (policy transfer)",
            "Zero overlap; mixture artifact not marked commercial",
        ),
        accent="SAGE",
        tsize=7.6,
        lsize=6.95,
        name="data-splits",
    )

    # ---- Col 2: Accuracy & 1,000-Item Paired Agreement Tree ----
    c.zone_header(
        c2_x0,
        c2_x1,
        zy,
        "02 逐题对照" if zh else "02 PAIRED AUDIT",
        "预注册达标与 54 题分歧拆解" if zh else "Pass gates & 54-item breakdown",
        accent="SAGE",
        fill_h=zh_h,
    )
    m2x, m2w = c2_x0 + 0.14, (c2_x1 - c2_x0) - 0.28

    # Top accuracy comparison card
    a2y, a2h = zy + 0.54, 1.54
    c.rect(
        m2x,
        a2y,
        m2w,
        a2h,
        fc="CARD",
        ec="RULE",
        lw=0.85,
        r=0.04,
        group="tev-acc",
        name="tev-acc",
        z=2,
    )
    c.rect(
        m2x + 0.015,
        a2y + 0.04,
        0.052,
        a2h - 0.08,
        fc="SAGE",
        ec="none",
        lw=0,
        r=0.015,
        z=3,
        register=False,
    )
    c.text(
        m2x + 0.15,
        a2y + 0.20,
        "预注册准确率对照（2026-11-06 锁定：4B 差距在 2 pp 内）"
        if zh
        else "Predeclared Accuracy Check (fixed 2026-11-06: 4B within 2 pp)",
        size=7.6,
        color="INK",
        bold=True,
        ha="left",
        register=False,
    )
    acc_items = [
        ("主集 原版 4B" if zh else "Main Upstream", 0.880, "88.0% (880/1000)", "COBALT", False),
        ("主集 重训 4B" if zh else "Main Metis 4B", 0.873, "87.3% (−0.70 pp ✓)", "SAGE", True),
        ("迁移 原版 4B" if zh else "Trans Upstream", 1.000, "100% (300/300)", "COBALT", False),
        ("迁移 重训 4B" if zh else "Trans Metis 4B", 0.9933, "99.33% (−0.67 pp ✓)", "SAGE", True),
    ]
    tb_x, tb_w = m2x + 1.20, m2w - 2.66
    for idx, (lbl, frac, val, col, hi) in enumerate(acc_items):
        ry = a2y + 0.47 + idx * 0.255
        c.text(
            m2x + 0.16,
            ry,
            lbl,
            size=7.1,
            color="INK" if hi else "GRAPHITE",
            bold=hi,
            ha="left",
            register=False,
        )
        c.hbar(tb_x, ry - 0.058, tb_w, 0.116, frac, color=col)
        c.text(
            m2x + m2w - 0.12,
            ry,
            val,
            size=7.0,
            color=col if hi else "GRAPHITE",
            bold=hi,
            ha="right",
            register=False,
        )

    # Bottom paired agreement orthogonal tree (inside Col 2)
    ty0 = a2y + a2h + 0.14
    root_x, root_w = m2x, 1.32
    b_root = c.card(
        root_x,
        ty0 + 0.36,
        root_w,
        1.14,
        "主集 1,000 题" if zh else "Main 1,000",
        ("ID / 金标 / 选项", "全部逐题核对", "2B: 86.4% / 92%")
        if zh
        else ("ID / gold / order", "100% matched", "2B: 86.4% / 92%"),
        accent="COBALT",
        style="core",
        tsize=7.6,
        lsize=6.9,
        align="center",
        name="ag-root",
    )
    # Small SST-5 non-monotonicity note card below root
    c.card(
        root_x,
        ty0 + 1.62,
        root_w,
        0.58,
        "SST-5 非单调" if zh else "SST-5 Note",
        ("4B 51% < 2B 57%",),
        accent="MUTED",
        tsize=7.1,
        lsize=6.9,
        align="center",
        name="ag-sst5",
    )

    br_x, br_w = root_x + root_w + 0.34, (m2x + m2w) - (root_x + root_w + 0.34)
    # Branch 1: 946 Same Letter
    b_same = c.card(
        br_x,
        ty0,
        br_w,
        0.92,
        "946 题选中同一字母（94.6%）" if zh else "946 Same Letter Selected (94.6%)",
        (
            "852 双方均答对  ·  94 选中同一错项",
            "主集 choice 822/900 (91.3%) vs 原版 92.0%",
        )
        if zh
        else (
            "852 both correct  ·  94 shared wrong letter",
            "Choice 822/900 (91.3%) vs upstream 92.0%",
        ),
        accent="SAGE",
        tsize=7.6,
        lsize=6.95,
        name="ag-same",
    )
    # Branch 2: 54 Different Letters (with 3-segment proportional strip!)
    d_y, d_h = ty0 + 1.04, 1.16
    c.rect(
        br_x,
        d_y,
        br_w,
        d_h,
        fc="CARD",
        ec="OCHRE",
        lw=1.2,
        r=0.04,
        group="ag-diff",
        name="ag-diff",
        z=2,
    )
    c.rect(
        br_x + 0.015,
        d_y + 0.04,
        0.052,
        d_h - 0.08,
        fc="OCHRE",
        ec="none",
        lw=0,
        r=0.015,
        z=3,
        register=False,
    )
    c.text(
        br_x + 0.15,
        d_y + 0.20,
        "54 题选不同字母（5.4%）→ 净差 7 题" if zh else "54 Different Letters (5.4%) → Net −7",
        size=7.6,
        color="INK",
        bold=True,
        ha="left",
        register=False,
    )
    # 3-segment proportional strip: 28 / 21 / 5
    sx, sy, sw, sh = br_x + 0.15, d_y + 0.36, br_w - 0.30, 0.17
    w_up = sw * (28 / 54)
    w_re = sw * (21 / 54)
    w_bo = sw - w_up - w_re
    c.rect(sx, sy, w_up - 0.015, sh, fc="COBALT", ec="none", lw=0, r=0.02, z=4, register=False)
    c.rect(sx + w_up, sy, w_re - 0.015, sh, fc="SAGE", ec="none", lw=0, r=0.02, z=4, register=False)
    c.rect(sx + w_up + w_re, sy, w_bo, sh, fc="MUTED", ec="none", lw=0, r=0.02, z=4, register=False)
    c.text(
        sx + w_up / 2,
        sy + sh / 2,
        "28",
        size=7.0,
        color="BADGE_INK",
        bold=True,
        register=False,
        zorder=11,
    )
    c.text(
        sx + w_up + w_re / 2,
        sy + sh / 2,
        "21",
        size=7.0,
        color="BADGE_INK",
        bold=True,
        register=False,
        zorder=11,
    )
    c.text(
        sx + w_up + w_re + w_bo / 2,
        sy + sh / 2,
        "5",
        size=6.9,
        color="BADGE_INK",
        bold=True,
        register=False,
        zorder=11,
    )
    c.text(
        br_x + 0.15,
        d_y + 0.72,
        "蓝 28 仅原版对 · 绿 21 仅重训对 · 灰 5 均错"
        if zh
        else "Blue 28 upstream · Green 21 Metis · Gray 5 wrong",
        size=6.95,
        color="GRAPHITE",
        ha="left",
        register=False,
    )
    c.text(
        br_x + 0.15,
        d_y + 0.96,
        "28 − 21 = 7（即主集 880 与 873 的净差）"
        if zh
        else "28 − 21 = 7 (exact 880 vs 873 accuracy gap)",
        size=7.2,
        color="OCHRE",
        bold=True,
        ha="left",
        register=False,
    )

    # Fork bus from root -> same & diff
    c.fork_bus(
        b_root[2] + 0.03,
        (b_root[1] + b_root[3]) / 2,
        x_bus=b_root[2] + 0.17,
        targets=[
            (br_x - 0.03, (b_same[1] + b_same[3]) / 2, "ag-same"),
            (br_x - 0.03, d_y + d_h / 2, "ag-diff"),
        ],
        color="OCHRE",
        lw=1.15,
        src="ag-root",
    )

    # ---- Col 3: Protocol Contrast & Calibration Caveat ----
    c.zone_header(
        c3_x0,
        c3_x1,
        zy,
        "03 差异与反例" if zh else "03 CAVEATS",
        "协议边界与校准恶化实测" if zh else "Protocol diff & NLL caveat",
        accent="CRIMSON",
        fill_h=zh_h,
    )
    p3x, p3w = c3_x0 + 0.14, (c3_x1 - c3_x0) - 0.28

    c.card(
        p3x,
        zy + 0.54,
        p3w,
        1.78,
        "已知训练条件与推理协议差异" if zh else "Protocol & Training Differences",
        (
            "基座：Qwen3.5-4B · LoRA r=8 α=16 · 1 epoch",
            "批次：上游 packing vs 本次 bs4×ga9=36",
            "上游推理：T=0 按选项 regex 约束生成",
            "本次推理：候选字母 logit 最大/softmax",
            "历史托管任务 403 不可得 · 仅跑单种子",
            "两套权重不同，不能直接归因给解码方式",
        )
        if zh
        else (
            "Base: Qwen3.5-4B · LoRA r=8 α=16 · 1 ep",
            "Batch: packed vs bs4×ga9=36 (no pack)",
            "Upstream eval: T=0 option-regex gen",
            "MetisCraft: candidate-letter logits",
            "Hosted job 403 unavailable · single seed",
            "Two weight sets; decode effect not isolated",
        ),
        accent="OCHRE",
        tsize=7.6,
        lsize=6.95,
        pitch=0.195,
        name="proto-diff",
    )

    # Calibration Caveat visual bar card
    cy3, ch3 = zy + 2.46, 1.96
    c.rect(
        p3x,
        cy3,
        p3w,
        ch3,
        fc=c.tint("CRIMSON", 10),
        ec=c.border("CRIMSON", 48),
        lw=1.0,
        r=0.04,
        group="cal-caveat",
        name="cal-caveat",
        z=2,
    )
    c.rect(
        p3x + 0.015,
        cy3 + 0.04,
        0.052,
        ch3 - 0.08,
        fc="CRIMSON",
        ec="none",
        lw=0,
        r=0.015,
        z=3,
        register=False,
    )
    c.text(
        p3x + 0.15,
        cy3 + 0.21,
        "校准反例：正温度不改排序但 NLL 恶化" if zh else "Caveat: Calibration Worsens Transfer NLL",
        size=7.6,
        color="CRIMSON",
        bold=True,
        ha="left",
        register=False,
    )
    nll_rows = [
        ("4B 主集 原始" if zh else "4B Main raw", 0.3019, "0.3019", "COBALT"),
        ("4B 主集 校准" if zh else "4B Main cal", 0.3035, "0.3035", "MUTED"),
        ("4B 迁移 原始" if zh else "4B Trans raw", 0.0522, "0.0522", "SAGE"),
        ("4B 迁移 T=.48" if zh else "4B Trans T=.48", 0.0990, "0.0990 (+90%)", "CRIMSON"),
        ("2B 迁移 T=.27" if zh else "2B Trans T=.27", 0.4400, "0.20 → 0.44", "CRIMSON"),
    ]
    nb_x, nb_w = p3x + 1.08, p3w - 2.16
    for idx, (lbl, val_num, val_str, col) in enumerate(nll_rows):
        ry = cy3 + 0.49 + idx * 0.245
        c.text(
            p3x + 0.15,
            ry,
            lbl,
            size=6.95,
            color="INK" if col == "CRIMSON" else "GRAPHITE",
            bold=(col == "CRIMSON"),
            ha="left",
            register=False,
        )
        c.hbar(nb_x, ry - 0.055, nb_w, 0.11, val_num / 0.48, color=col)
        c.text(
            p3x + p3w - 0.12,
            ry,
            val_str,
            size=6.95,
            color=col,
            bold=(col == "CRIMSON"),
            ha="right",
            register=False,
        )
    c.text(
        p3x + 0.15,
        cy3 + ch3 - 0.16,
        "分布迁移下校准可能变差，原因仍待查。"
        if zh
        else "Calibration can degrade under shift; cause TBD.",
        size=7.0,
        color="CRIMSON",
        bold=True,
        ha="left",
        register=False,
    )

    # 4. 底部结论与边界栏 / Bottom evidence ledger
    c.ledger(
        M,
        zy + zh_h + 0.16,
        14.0 - 2 * M,
        [
            (
                "运行身份" if zh else "Run Record",
                [
                    "run 20261106-183017-f4cb8155 · Qwen/Qwen3.5-4B@851bf6e8 · "
                    "togethercomputer/tev1@1dde778 · 1×RTX 3090 · 1,052 steps (6h 17m)"
                ],
            ),
            (
                "结论边界" if zh else "Boundaries",
                [
                    "支持「同批公开开发题达到预定准确率、逐题行为接近」；"
                    "不证明权重等同或未见任务泛化（上游 v2 终测未使用）。"
                    if zh
                    else "Supports predeclared accuracy parity on matched public dev questions; "
                    "does not imply identical weights or unseen generalization (v2 final unused)."
                ],
            ),
        ],
        "MetisCraft Tev1-4B · 复现实证与边界审计图"
        if zh
        else "MetisCraft Tev1-4B · Reproduction Evidence Audit",
        accent="COBALT",
        rail=0.98,
    )
    return c


PLATES = [
    ("atlas-system-lifecycle", draw_system_lifecycle),
    ("atlas-support-decision", draw_support_decision),
    ("atlas-tev1-evidence", draw_tev1_evidence),
]


def main():
    parser = argparse.ArgumentParser(description="Render MetisCraft non-tensor atlas SVGs.")
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional directory to also save PNG previews.",
    )
    args = parser.parse_args()

    for slug, fn in PLATES:
        for lang in ("zh", "en"):
            for theme in ("light", "dark"):
                suffix = ".dark.svg" if theme == "dark" else ".svg"
                svg_path = OUT_DIR / f"{slug}.{lang}{suffix}"
                png_path = (
                    args.preview_dir / f"{slug}.{lang}.{theme}.png"
                    if args.preview_dir is not None
                    else None
                )
                canvas = fn(lang, theme)
                canvas.check_fit(pad=0.02, strict=True)
                canvas.min_font(floor=6.85, strict=True)
                canvas.audit(gap=0.03, strict=True)
                canvas.save_svg(svg_path, preview_png=png_path, dpi=180)
                print(f"OK  {svg_path.relative_to(OUT_DIR.parents[2])}")


if __name__ == "__main__":
    main()
