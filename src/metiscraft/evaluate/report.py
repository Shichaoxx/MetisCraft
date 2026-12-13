"""Markdown reports. Every number in a report comes from the run directory it lives in."""

from __future__ import annotations

from typing import Any

from metiscraft.evaluate.metrics import ECE_NOTE

COUNTS = ["n", "n_hard", "n_soft", "n_hard_unknown"]
DECISIONS = ["accuracy", "macro_f1", "micro_f1", "exact_match", "auc", "mae_expected"]
METRIC_ORDER = COUNTS + DECISIONS + ["nll", "brier", "brier_soft", "nll_soft", "ece"]


def _fmt(name: str, value: Any) -> str:
    if value is None:
        return "-"
    if name in COUNTS:
        return str(int(value))
    return "-" if isinstance(value, float) and value != value else f"{value:.4f}"


def render_report(header: dict[str, Any], results: dict[str, dict[str, dict[str, Any]]]) -> str:
    lines = [f"# MetisCraft report: {header['task']}", ""]
    settings = ["run", "dataset", "base", "readout", "finetune"]
    evidence = ["recipe_sha256", "resolved_config_sha256", "git", "calibration"]
    for key in settings + evidence:
        if header.get(key) is not None:
            lines.append(f"- {key}: {header[key]}")
    lines += [f"- {ECE_NOTE}", ""]
    for split, methods in results.items():
        lines += [f"## {split}", ""]
        for kind in sorted({k for m in methods.values() for k in m}):
            # 仅在有该题型的方法之间对照。Compare methods covering the same judgment.
            rows = {name: data[kind] for name, data in methods.items() if kind in data}
            cols = [key for key in METRIC_ORDER if any(key in row for row in rows.values())]
            lines += [f"**{kind}**", "", "| method | " + " | ".join(cols) + " |"]
            lines.append("|---|" + "---|" * len(cols))
            notes = []
            for method, row in rows.items():
                cells = " | ".join(_fmt(c, row.get(c)) for c in cols)
                lines.append(f"| {method} | {cells} |")
                if reasons := row.get("undefined_reasons"):
                    detail = "; ".join(f"{key}: {value}" for key, value in reasons.items())
                    notes.append(f"- {method}: {detail}")
            lines.extend(["", *notes, ""])
    return "\n".join(lines)
