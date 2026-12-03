"""MetisCraft 轻量级系统与证据图谱绘图引擎（支持浅色/深色双主题与自动排版审计）。
MetisCraft editorial system & evidence atlas engine (light/dark dual-theme + strict layout audit).

设计定位 / Design direction:
- 与 MetisCraft 站点温润宣纸底色（#FAF9F5）和暖炭深色模式（#1A1A18）原生对齐，
  采用矿物蓝、赤陶红、鼠尾草绿、暗绯与梅紫五组语义色板。
- 面向非张量图谱：系统架构泳道、哈希绑定校验链、真实案例走查、定量基线与校准证据图。
- 全部矢量 SVG 将文字转为路径（svg.fonttype="path"），跨平台离线渲染一致且无外部字体请求。
"""

from __future__ import annotations

import math
import os
from itertools import pairwise

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Rectangle,
)
from matplotlib.path import Path

# 自动探测可用的中文字体 / Auto-detect installed CJK font across macOS and Linux
_CJK = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "Arial Unicode MS",
]
_INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
FONTS = [f for f in _CJK if f in _INSTALLED] + ["DejaVu Sans"]

plt.rcParams.update(
    {
        "font.family": FONTS,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "axes.unicode_minus": False,
    }
)

# 站点对齐的双主题色板 / Site-aligned light & dark mineral palettes (matching docs/site.css)
THEMES = {
    "light": {
        "name": "light",
        "PAPER": "#FAF9F5",
        "PLATE": "#F0EEE6",
        "SOFT": "#F5F3EC",
        "CARD": "#FFFFFF",
        "RULE": "#DEDBD2",
        "HAIR": "#EAE7DE",
        "INK": "#141413",
        "GRAPHITE": "#484741",
        "MUTED": "#68665E",
        "COBALT": "#3B5D7B",
        "OCHRE": "#B55233",
        "SAGE": "#4D6339",
        "CRIMSON": "#A63A43",
        "PLUM": "#6B5384",
        "SLATE": "#68665E",
        "BADGE_INK": "#FFFFFF",
        "TRACK": "#E6E3DA",
    },
    "dark": {
        "name": "dark",
        "PAPER": "#1A1A18",
        "PLATE": "#222220",
        "SOFT": "#1F1F1D",
        "CARD": "#282825",
        "RULE": "#43413B",
        "HAIR": "#33322D",
        "INK": "#FAF9F5",
        "GRAPHITE": "#CFCBC0",
        "MUTED": "#A8A59B",
        "COBALT": "#8EB5D6",
        "OCHRE": "#E38E72",
        "SAGE": "#A8C08D",
        "CRIMSON": "#E2878E",
        "PLUM": "#BEA7D8",
        "SLATE": "#A8A59B",
        "BADGE_INK": "#161513",
        "TRACK": "#34332E",
    },
}

SLEEK_ARROW = "-|>,head_length=0.40,head_width=0.19"


def mix(color: str, pct: float, base: str) -> str:
    """按百分比把前景色混入底色。 / Blend pct% foreground color into base color."""
    c, b = color.lstrip("#"), base.lstrip("#")
    rgb = [int(c[i : i + 2], 16) for i in (0, 2, 4)]
    brgb = [int(b[i : i + 2], 16) for i in (0, 2, 4)]
    a = pct / 100.0
    channels = (round(v * a + bv * (1.0 - a)) for v, bv in zip(rgb, brgb, strict=True))
    return "#" + "".join(f"{value:02X}" for value in channels)


class AtlasCanvas:
    """带主题感知、圆角正交路由与严格排版审计的图谱画布。
    Theme-aware editorial diagram canvas with rounded orthogonal routing and layout audit."""

    def __init__(self, W: float, H: float, theme: str = "light", dpi: int = 100):
        self.t = THEMES[theme]
        self.theme = theme
        self.W, self.H, self.dpi = W, H, dpi
        self.bg = self.t["PAPER"]
        self.fig = plt.figure(figsize=(W, H), dpi=dpi, facecolor=self.bg)
        self.ax = self.fig.add_axes([0, 0, 1, 1], facecolor=self.bg)
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.axis("off")
        self.items: list[dict] = []
        self.links: list[tuple] = []
        self.fit: list[tuple] = []
        self._r = None

    # ---- 颜色与坐标工具 / Theme color & coordinate helpers ----
    def c(self, key: str) -> str:
        """按语义名或十六进制返回当前主题颜色。 / Resolve semantic token or raw hex."""
        return self.t[key] if key in self.t else key

    def tint(self, color: str, pct: float = 14, base_key: str = "PAPER") -> str:
        """基于当前主题底色生成低饱和浅底。 / Create theme-adaptive soft tint."""
        # 深色模式下适当提高混色比例以保持清晰层次 / Slightly richer blend in dark mode
        effective = min(pct * 1.25, 42) if self.theme == "dark" else pct
        return mix(self.c(color), effective, self.c(base_key))

    def border(self, color: str, pct: float = 48) -> str:
        """生成柔和语义描边色。 / Soft semantic border color."""
        effective = 58 if self.theme == "dark" else pct
        return mix(self.c(color), effective, self.c("PAPER"))

    def Y(self, y: float) -> float:
        return self.H - y

    def renderer(self):
        if self._r is None:
            self._r = self.fig.canvas.get_renderer()
        return self._r

    def _reg(self, kind, group, name, bbox=None, artist=None):
        self.items.append(dict(kind=kind, group=group, name=name, bbox=bbox, artist=artist))

    def text_bbox(self, t):
        e = t.get_window_extent(self.renderer())
        return (
            e.x0 / self.dpi,
            self.H - e.y1 / self.dpi,
            e.x1 / self.dpi,
            self.H - e.y0 / self.dpi,
        )

    def measure_w(self, s: str, size: float, bold: bool = False) -> float:
        t = self.ax.text(0, 0, s, fontsize=size, weight="bold" if bold else "normal", alpha=0)
        w = t.get_window_extent(self.renderer()).width / self.dpi
        t.remove()
        return w

    # ---- 文本原语 / Text primitives ----
    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 8.4,
        color: str = "INK",
        ha: str = "center",
        va: str = "center",
        bold: bool = False,
        group: str | None = None,
        name: str | None = None,
        zorder: int = 10,
        register: bool = True,
        halo: str | None = None,
        mono: bool = False,
    ):
        kw = dict(
            fontsize=size,
            color=self.c(color),
            ha=ha,
            va=va,
            weight="bold" if bold else "normal",
            zorder=zorder,
        )
        if mono:
            kw["family"] = "monospace"
        if halo is not None:
            kw["bbox"] = dict(
                facecolor=self.c(halo), edgecolor="none", pad=1.2, boxstyle="round,pad=0.14"
            )
        t = self.ax.text(x, self.Y(y), s, **kw)
        if register:
            self._reg("text", group or ("t:" + (name or s)[:32]), name or s[:32], artist=t)
        return t

    # ---- 基础形状 / Basic shapes ----
    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fc: str = "CARD",
        ec: str = "RULE",
        lw: float = 0.85,
        r: float = 0.045,
        ls="-",
        group: str = "box",
        name: str | None = None,
        z: int = 2,
        register: bool = True,
    ):
        fc_val = "none" if fc == "none" else self.c(fc)
        ec_val = "none" if ec == "none" else self.c(ec)
        if r > 0:
            rr = min(r, w / 2.2, h / 2.2)
            p = FancyBboxPatch(
                (x, self.Y(y + h)),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={rr:g}",
                fc=fc_val,
                ec=ec_val,
                lw=lw,
                ls=ls,
                zorder=z,
            )
        else:
            p = Rectangle((x, self.Y(y + h)), w, h, fc=fc_val, ec=ec_val, lw=lw, ls=ls, zorder=z)
        self.ax.add_patch(p)
        if register:
            self._reg("obj", group, name or group, bbox=(x, y, x + w, y + h))
        return (x, y, x + w, y + h)

    def hrule(
        self,
        x0: float,
        x1: float,
        y: float,
        color: str = "RULE",
        lw: float = 0.8,
        ls="-",
        z: int = 1,
    ):
        self.ax.plot(
            [x0, x1],
            [self.Y(y), self.Y(y)],
            color=self.c(color),
            lw=lw,
            ls=ls,
            zorder=z,
            solid_capstyle="butt",
        )

    def vrule(
        self,
        x: float,
        y0: float,
        y1: float,
        color: str = "RULE",
        lw: float = 0.8,
        ls="-",
        z: int = 1,
    ):
        self.ax.plot(
            [x, x],
            [self.Y(y0), self.Y(y1)],
            color=self.c(color),
            lw=lw,
            ls=ls,
            zorder=z,
            solid_capstyle="butt",
        )

    def dot(self, x: float, y: float, color: str = "GRAPHITE", r: float = 0.028, z: int = 6):
        self.ax.add_patch(
            Circle((x, self.Y(y)), radius=r, fc=self.c(color), ec=self.bg, lw=0.55, zorder=z)
        )

    # ---- 圆角正交路由与箭头系统 / Rounded Orthogonal Routing & Connector System ----
    def arrow(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: str = "GRAPHITE",
        lw: float = 1.15,
        ls="-",
        ms: float = 9.0,
        src: str | None = None,
        dst: str | None = None,
        dot: bool = False,
        z: int = 5,
        register: bool = True,
    ):
        col = self.c(color)
        if dot:
            self.dot(x0, y0, color=col, r=0.026, z=z + 1)
        self.ax.add_patch(
            FancyArrowPatch(
                (x0, self.Y(y0)),
                (x1, self.Y(y1)),
                arrowstyle=SLEEK_ARROW,
                mutation_scale=ms,
                color=col,
                lw=lw,
                ls=ls,
                zorder=z,
                shrinkA=0,
                shrinkB=0,
            )
        )
        if register:
            self.links.append((x0, y0, x1, y1, src, dst))

    def ortho_arrow(
        self,
        pts: list[tuple[float, float]],
        color: str = "GRAPHITE",
        lw: float = 1.15,
        ls="-",
        rad: float = 0.08,
        ms: float = 9.0,
        dot: bool = True,
        src: str | None = None,
        dst: str | None = None,
        z: int = 5,
        register: bool = True,
    ):
        """圆角正交折线箭头。 / Smooth rounded-corner orthogonal polyline with crisp arrowhead."""
        if len(pts) == 2:
            return self.arrow(
                pts[0][0],
                pts[0][1],
                pts[1][0],
                pts[1][1],
                color=color,
                lw=lw,
                ls=ls,
                ms=ms,
                src=src,
                dst=dst,
                dot=dot,
                z=z,
                register=register,
            )
        col = self.c(color)
        if dot:
            self.dot(pts[0][0], pts[0][1], color=col, r=0.026, z=z + 1)
        verts, codes = [(pts[0][0], self.Y(pts[0][1]))], [Path.MOVETO]
        for i in range(1, len(pts) - 1):
            p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
            v1x, v1y = p0[0] - p1[0], p0[1] - p1[1]
            v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            rr = min(rad, l1 * 0.45, l2 * 0.45) if (l1 > 1e-6 and l2 > 1e-6) else 0.0
            if rr > 1e-4:
                a = (p1[0] + v1x / l1 * rr, p1[1] + v1y / l1 * rr)
                b = (p1[0] + v2x / l2 * rr, p1[1] + v2y / l2 * rr)
                verts.extend([(a[0], self.Y(a[1])), (p1[0], self.Y(p1[1])), (b[0], self.Y(b[1]))])
                codes.extend([Path.LINETO, Path.CURVE3, Path.CURVE3])
            else:
                verts.append((p1[0], self.Y(p1[1])))
                codes.append(Path.LINETO)
        pen, end = pts[-2], pts[-1]
        dx, dy = end[0] - pen[0], end[1] - pen[1]
        seg_l = math.hypot(dx, dy)
        stub = min(0.075, seg_l * 0.45) if seg_l > 1e-6 else 0.0
        pre_end = (end[0] - dx / seg_l * stub, end[1] - dy / seg_l * stub) if seg_l > 1e-6 else end
        verts.append((pre_end[0], self.Y(pre_end[1])))
        codes.append(Path.LINETO)
        self.ax.add_patch(
            PathPatch(
                Path(verts, codes),
                fc="none",
                ec=col,
                lw=lw,
                ls=ls,
                zorder=z,
                capstyle="round",
                joinstyle="round",
            )
        )
        self.ax.add_patch(
            FancyArrowPatch(
                (pre_end[0], self.Y(pre_end[1])),
                (end[0], self.Y(end[1])),
                arrowstyle=SLEEK_ARROW,
                mutation_scale=ms,
                color=col,
                lw=lw,
                ls="-",
                zorder=z,
                shrinkA=0,
                shrinkB=0,
            )
        )
        if register:
            for a, b in pairwise(pts):
                self.links.append((a[0], a[1], b[0], b[1], src, dst))

    def fork_bus(
        self,
        x_src: float,
        y_src: float,
        x_bus: float,
        targets: list[tuple[float, float, str | None]],
        color: str = "GRAPHITE",
        lw: float = 1.1,
        ls="-",
        rad: float = 0.065,
        src: str | None = None,
        dot: bool = True,
        z: int = 5,
        register: bool = True,
    ):
        """正交一分多总线。 / Rounded orthogonal 1-to-N fan-out bus."""
        col = self.c(color)
        if dot:
            self.dot(x_src, y_src, color=col, r=0.026, z=z + 1)
        for x_dst, y_dst, dst_name in targets:
            if abs(y_dst - y_src) < 0.01:
                self.arrow(
                    x_src,
                    y_src,
                    x_dst,
                    y_dst,
                    color=col,
                    lw=lw,
                    ls=ls,
                    src=src,
                    dst=dst_name,
                    dot=False,
                    z=z,
                    register=register,
                )
            else:
                self.ortho_arrow(
                    [(x_src, y_src), (x_bus, y_src), (x_bus, y_dst), (x_dst, y_dst)],
                    color=col,
                    lw=lw,
                    ls=ls,
                    rad=rad,
                    dot=False,
                    src=src,
                    dst=dst_name,
                    z=z,
                    register=register,
                )

    def merge_bus(
        self,
        sources: list[tuple[float, float, str | None]],
        x_bus: float,
        x_dst: float,
        y_dst: float,
        color: str = "GRAPHITE",
        lw: float = 1.1,
        ls="-",
        rad: float = 0.065,
        dst: str | None = None,
        z: int = 5,
        register: bool = True,
    ):
        """正交多合一汇流总线。 / Rounded orthogonal N-to-1 fan-in merge bus."""
        col = self.c(color)
        for x_src, y_src, src_name in sources:
            self.dot(x_src, y_src, color=col, r=0.024, z=z + 1)
            if abs(y_src - y_dst) < 0.01:
                self.ax.plot(
                    [x_src, x_bus],
                    [self.Y(y_src), self.Y(y_src)],
                    color=col,
                    lw=lw,
                    ls=ls,
                    zorder=z,
                    solid_capstyle="round",
                )
            else:
                v1x, v2y = x_src - x_bus, y_dst - y_src
                rr = min(rad, abs(v1x) * 0.45, abs(v2y) * 0.45)
                a = (x_bus + math.copysign(rr, v1x), y_src)
                b = (x_bus, y_src + math.copysign(rr, v2y))
                verts = [
                    (x_src, self.Y(y_src)),
                    (a[0], self.Y(a[1])),
                    (x_bus, self.Y(y_src)),
                    (b[0], self.Y(b[1])),
                    (x_bus, self.Y(y_dst)),
                ]
                codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO]
                self.ax.add_patch(
                    PathPatch(Path(verts, codes), fc="none", ec=col, lw=lw, ls=ls, zorder=z)
                )
            if register:
                self.links.append((x_src, y_src, x_bus, y_src, src_name, dst))
                self.links.append((x_bus, y_src, x_bus, y_dst, src_name, dst))
        self.arrow(
            x_bus,
            y_dst,
            x_dst,
            y_dst,
            color=col,
            lw=lw,
            ls=ls,
            dot=False,
            src=None,
            dst=dst,
            z=z,
            register=register,
        )

    # ---- 瑞士编辑版式组件 / Swiss Editorial Layout Components ----
    def masthead(
        self,
        x0: float,
        x1: float,
        y: float,
        kicker: str,
        title: str,
        subtitle: str,
        right_tag: str | None = None,
        right_sub: str | None = None,
        accent: str = "OCHRE",
    ) -> float:
        """顶部双线报头。 / Crisp Swiss editorial masthead."""
        self.hrule(x0, x1, y, color="INK", lw=1.55, z=3)
        self.hrule(x0, x0 + 1.60, y, color=accent, lw=2.6, z=4)
        self.text(
            x0,
            y + 0.19,
            kicker,
            size=7.6,
            color=accent,
            bold=True,
            ha="left",
            group="masthead",
            name="kicker",
        )
        self.text(
            x0,
            y + 0.47,
            title,
            size=13.2,
            color="INK",
            bold=True,
            ha="left",
            group="masthead",
            name="title",
        )
        self.text(
            x0,
            y + 0.74,
            subtitle,
            size=8.3,
            color="GRAPHITE",
            ha="left",
            group="masthead",
            name="subtitle",
        )
        if right_tag:
            self.text(
                x1,
                y + 0.34,
                right_tag,
                size=8.6,
                color=accent,
                bold=True,
                ha="right",
                group="masthead",
                name="rtag",
            )
        if right_sub:
            self.text(
                x1,
                y + 0.61,
                right_sub,
                size=7.4,
                color="MUTED",
                ha="right",
                group="masthead",
                name="rsub",
            )
        bot = y + 0.92
        self.hrule(x0, x1, bot, color="RULE", lw=0.85, z=3)
        return bot

    def macro_ribbon(
        self,
        x0: float,
        x1: float,
        y: float,
        label: str,
        sublabel: str,
        steps: list[tuple[str, str, str, str]],
        accent: str = "OCHRE",
        left_w: float = 1.24,
    ) -> float:
        """宏观全景导览带。 / Top 3-second macro orientation ribbon."""
        h = 0.66
        self.rect(
            x0,
            y,
            x1 - x0,
            h,
            fc="SOFT",
            ec="RULE",
            lw=0.75,
            r=0.04,
            group="macro-bg",
            z=0,
            register=False,
        )
        self.rect(
            x0, y + 0.03, 0.055, h - 0.06, fc=accent, ec="none", lw=0, r=0.015, z=1, register=False
        )
        self.text(
            x0 + 0.15, y + 0.23, label, size=7.6, color=accent, bold=True, ha="left", register=False
        )
        self.text(x0 + 0.15, y + 0.45, sublabel, size=7.0, color="MUTED", ha="left", register=False)
        self.vrule(x0 + left_w, y + 0.10, y + h - 0.10, color="RULE", lw=0.75, z=1)

        n = len(steps)
        sx0 = x0 + left_w + 0.15
        avail = (x1 - 0.14) - sx0
        gap = 0.22
        sw = (avail - gap * (n - 1)) / n
        for i, (num, st, ssub, scol) in enumerate(steps):
            cx = sx0 + i * (sw + gap)
            self.rect(
                cx,
                y + 0.08,
                sw,
                h - 0.16,
                fc="CARD",
                ec=self.border(scol, 44),
                lw=0.8,
                r=0.035,
                group=f"mac:{i}",
                name=f"mac:{i}",
                z=2,
            )
            self.rect(
                cx + 0.08,
                y + 0.15,
                0.23,
                0.19,
                fc=scol,
                ec="none",
                lw=0,
                r=0.025,
                z=3,
                register=False,
            )
            self.text(
                cx + 0.195,
                y + 0.245,
                num,
                size=7.0,
                color="BADGE_INK",
                bold=True,
                register=False,
                zorder=11,
            )
            t1 = self.text(
                cx + 0.37,
                y + 0.245,
                st,
                size=7.8,
                color="INK",
                bold=True,
                ha="left",
                group=f"mac:{i}",
                register=False,
                zorder=11,
            )
            t2 = self.text(
                cx + 0.08,
                y + 0.46,
                ssub,
                size=7.0,
                color="GRAPHITE",
                ha="left",
                group=f"mac:{i}",
                register=False,
                zorder=11,
            )
            self.fit.append((f"mac:{i}", (cx, y + 0.08, cx + sw, y + h - 0.08), [t1, t2]))
            if i < n - 1:
                self.arrow(
                    cx + sw + 0.025,
                    y + h / 2,
                    cx + sw + gap - 0.025,
                    y + h / 2,
                    color="MUTED",
                    lw=1.0,
                    ms=7.6,
                    src=f"mac:{i}",
                    dst=f"mac:{i + 1}",
                    z=4,
                )
        return y + h

    def zone_header(
        self,
        x0: float,
        x1: float,
        y: float,
        tag: str,
        subtitle: str | None = None,
        accent: str = "COBALT",
        fill_h: float | None = None,
        bg: str = "PLATE",
    ) -> float:
        """开放式分区顶栏。 / Editorial section header with optional soft tonal backdrop."""
        if fill_h is not None:
            self.rect(
                x0, y, x1 - x0, fill_h, fc=bg, ec="HAIR", lw=0.75, r=0.045, z=0, register=False
            )
        self.hrule(x0, x1, y, color="RULE", lw=0.85, z=1)
        self.hrule(x0, x0 + 1.35, y, color=accent, lw=2.0, z=2)
        tw = self.measure_w(tag, 7.5, bold=True) + 0.22
        self.rect(
            x0 + 0.12, y + 0.10, tw, 0.22, fc=accent, ec="none", lw=0, r=0.03, z=2, register=False
        )
        self.text(
            x0 + 0.12 + tw / 2,
            y + 0.21,
            tag,
            size=7.5,
            color="BADGE_INK",
            bold=True,
            register=False,
            zorder=11,
        )
        if subtitle:
            self.text(
                x0 + 0.12 + tw + 0.12,
                y + 0.21,
                subtitle,
                size=7.9,
                color="GRAPHITE",
                ha="left",
                register=False,
                zorder=11,
            )
        return y + 0.41

    def card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: tuple[str, ...] | list[str] = (),
        accent: str = "COBALT",
        fc: str = "CARD",
        style: str = "normal",
        name: str | None = None,
        tsize: float = 8.1,
        lsize: float = 7.1,
        pitch: float = 0.19,
        align: str = "left",
        register: bool = True,
    ):
        """左色条编辑卡片。 / Crisp editorial card with left mineral rail."""
        name = name or title
        ls = (0, (3.5, 2.5)) if style == "dashed" else "-"
        ec = accent if style == "core" else ("RULE" if style != "tint" else self.border(accent, 45))
        lw = 1.30 if style == "core" else 0.85
        fill = self.tint(accent, 11) if style == "tint" else fc
        self.rect(
            x,
            y,
            w,
            h,
            fc=fill,
            ec=ec,
            lw=lw,
            r=0.04,
            ls=ls,
            group=name,
            name=name,
            z=2,
            register=register,
        )
        if style != "dashed":
            self.rect(
                x + 0.015,
                y + 0.04,
                0.052,
                h - 0.08,
                fc=accent,
                ec="none",
                lw=0,
                r=0.015,
                z=3,
                register=False,
            )
        n = len(lines)
        block = 0.21 + n * pitch if n else 0.18
        y0 = y + (h - block) / 2
        if align == "left":
            tx, ha = x + 0.15, "left"
        else:
            tx, ha = x + 0.04 + (w - 0.04) / 2, "center"
        texts = [
            self.text(
                tx,
                y0 + (0.095 if n else 0.09),
                title,
                size=tsize,
                color="INK",
                bold=True,
                ha=ha,
                group=name,
                register=False,
                zorder=11,
            )
        ]
        for k, ln in enumerate(lines):
            texts.append(
                self.text(
                    tx,
                    y0 + 0.21 + 0.085 + k * pitch,
                    ln,
                    size=lsize,
                    color="GRAPHITE",
                    ha=ha,
                    group=name,
                    register=False,
                    zorder=11,
                )
            )
        self.fit.append((name, (x + 0.04, y, x + w, y + h), texts))
        return (x, y, x + w, y + h)

    def pill(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        color: str = "COBALT",
        solid: bool = False,
        group: str = "pill",
        size: float = 7.2,
        bold: bool = True,
        register: bool = True,
    ):
        fc = color if solid else self.tint(color, 13)
        ec = "none" if solid else self.border(color, 48)
        ink = "BADGE_INK" if solid else "INK"
        self.rect(
            x,
            y,
            w,
            h,
            fc=fc,
            ec=ec,
            lw=0.8,
            r=0.035,
            group=group,
            name=group,
            z=3,
            register=register,
        )
        t = self.text(
            x + w / 2,
            y + h / 2,
            label,
            size=size,
            color=ink,
            bold=bold,
            group=group,
            register=False,
            zorder=11,
        )
        self.fit.append((group, (x, y, x + w, y + h), [t]))
        return (x, y, x + w, y + h)

    def hbar(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        frac: float,
        color: str = "COBALT",
        track: str = "TRACK",
        z: int = 3,
    ):
        """水平比例条。 / Clean horizontal proportion bar on subtle track."""
        self.rect(x, y, w, h, fc=track, ec="none", lw=0, r=0.022, z=z, register=False)
        fw = max(0.03, min(1.0, frac) * w)
        self.rect(x, y, fw, h, fc=color, ec="none", lw=0, r=0.022, z=z + 1, register=False)

    def ledger(
        self,
        x: float,
        y: float,
        w: float,
        rows: list[tuple[str, list[str]]],
        colophon: str,
        accent: str = "OCHRE",
        size: float = 7.6,
        rail: float = 1.02,
        pad: float = 0.10,
        lh: float = 0.19,
        rowgap: float = 0.06,
    ) -> float:
        """底部来源与边界说明栏。 / Bottom provenance and boundary ledger."""
        h = pad * 2 + sum(len(r[1]) * lh for r in rows) + rowgap * (len(rows) - 1)
        self.rect(
            x,
            y,
            w,
            h,
            fc="PLATE",
            ec="RULE",
            lw=0.8,
            r=0.04,
            group="ledger-box",
            name="ledger-box",
            z=0,
        )
        self.rect(
            x, y + 0.03, 0.055, h - 0.06, fc=accent, ec="none", lw=0, r=0.015, z=1, register=False
        )
        self.vrule(
            x + rail + pad + 0.05, y + pad * 0.65, y + h - pad * 0.65, color="RULE", lw=0.8, z=1
        )
        cy = y + pad
        for label, lines in rows:
            self.text(
                x + 0.05 + pad + rail / 2,
                cy + lh * len(lines) / 2,
                label,
                size=size,
                color="INK",
                bold=True,
                group="ledger-text",
                name="rail:" + label,
            )
            for k, ln in enumerate(lines):
                t = self.text(
                    x + 0.05 + rail + pad * 2,
                    cy + lh * (k + 0.5),
                    ln,
                    size=size,
                    color="GRAPHITE",
                    ha="left",
                    group="ledger-text",
                    name=f"row:{label}:{k}",
                )
                self.fit.append((f"ledger:{label}:{k}", (x + rail + pad, y, x + w, y + h), [t]))
            cy += len(lines) * lh + rowgap
        self.text(
            x + w, y + h + 0.18, colophon, size=7.1, color="MUTED", ha="right", name="colophon"
        )
        return h

    # ---- 自动排版审计与导出 / Automated layout audit & export ----
    def _bbox_of(self, it):
        return it["bbox"] if it["bbox"] is not None else self.text_bbox(it["artist"])

    def check_fit(self, pad: float = 0.025, strict: bool = True) -> int:
        self.fig.canvas.draw()
        bad = 0
        for name, bb, texts in self.fit:
            for t in texts:
                tb = self.text_bbox(t)
                if (
                    tb[0] < bb[0] + pad
                    or tb[2] > bb[2] - pad
                    or tb[1] < bb[1] + 0.01
                    or tb[3] > bb[3] - 0.01
                ):
                    print(
                        f"fit: overflow in '{name}': {t.get_text()[:34]!r} "
                        f"(text {tb[0]:.2f}..{tb[2]:.2f} / {tb[1]:.2f}..{tb[3]:.2f}, "
                        f"box {bb[0]:.2f}..{bb[2]:.2f} / {bb[1]:.2f}..{bb[3]:.2f})"
                    )
                    bad += 1
        if bad and strict:
            raise SystemExit(f"check_fit failed with {bad} finding(s)")
        return bad

    def min_font(self, floor: float = 6.9, strict: bool = True):
        small = [
            (t.get_text()[:24], t.get_fontsize())
            for it in self.items
            if it["kind"] == "text" and it["artist"] is not None
            for t in [it["artist"]]
            if t.get_fontsize() < floor
        ]
        if small and strict:
            raise SystemExit(f"min_font failed with {len(small)} finding(s): {small[:5]}")
        return small

    def audit(self, gap: float = 0.035, strict: bool = True):
        self.fig.canvas.draw()
        boxes = [(it["group"], it["name"], it["kind"], self._bbox_of(it)) for it in self.items]
        bad = []
        for i, (gi, ni, _, a) in enumerate(boxes):
            for gj, nj, _, b in boxes[i + 1 :]:
                if (
                    gi == gj
                    or ("ledger" in gi and "ledger" in gj)
                    or (gi == "masthead" and gj == "masthead")
                ):
                    continue
                d = max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])
                if d < gap:
                    bad.append((round(d, 3), ni, nj))
        for x0, y0, x1, y1, src, dst in self.links:
            for g, n, k, bb in boxes:
                if (
                    k == "obj"
                    and g not in (src, dst)
                    and _seg_hits_box(x0, y0, x1, y1, bb, shrink=0.025)
                ):
                    bad.append((-1, "connector", n))
        for _group, n, _kind, bb in boxes:
            if bb[0] < -0.01 or bb[1] < -0.01 or bb[2] > self.W + 0.01 or bb[3] > self.H + 0.01:
                bad.append((-9, "outside canvas", n))
        if bad:
            for d, a, b in sorted(bad, key=lambda t: t[0])[:25]:
                print(f"audit: gap {d:6.3f}  {a}  <->  {b}")
            if strict:
                raise SystemExit(f"audit failed with {len(bad)} finding(s)")
        return bad

    def save_svg(
        self, path: str | os.PathLike, preview_png: str | os.PathLike | None = None, dpi: int = 190
    ):
        """导出矢量 SVG（可选同时输出 PNG 预览供人工核查）。
        Export vector SVG with an optional PNG preview."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.fig.savefig(path, facecolor=self.bg)
        if preview_png is not None:
            os.makedirs(os.path.dirname(preview_png), exist_ok=True)
            self.fig.savefig(preview_png, dpi=dpi, facecolor=self.bg)
        plt.close(self.fig)


def _seg_hits_box(x0: float, y0: float, x1: float, y1: float, bb, shrink: float = 0.0) -> bool:
    bx0, by0, bx1, by1 = bb[0] + shrink, bb[1] + shrink, bb[2] - shrink, bb[3] - shrink
    if bx0 >= bx1 or by0 >= by1:
        return False
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - bx0), (dx, bx1 - x0), (-dy, y0 - by0), (dy, by1 - y0)):
        if p == 0:
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return False
                t0 = max(t0, r)
            else:
                if r < t0:
                    return False
                t1 = min(t1, r)
    return t0 < t1
