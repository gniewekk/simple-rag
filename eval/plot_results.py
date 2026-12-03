"""Generate raw monochrome/accent SVG evaluation charts from DeepEval JSON reports."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
HELIOS_REPORT = REPO_ROOT / "eval" / "report.json"
FASTAPI_REPORT = REPO_ROOT / "eval" / "report_fastapi.json"
CHARTS_DIR = REPO_ROOT / "eval" / "charts"

METRICS: list[tuple[str, str]] = [
    ("FaithfulnessMetric", "Faithfulness"),
    ("AnswerRelevancyMetric", "Answer Relevancy"),
    ("ContextualPrecisionMetric", "Contextual Precision"),
    ("ContextualRecallMetric", "Contextual Recall"),
]

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#ffffff",
        "border": "#111111",
        "text": "#111111",
        "muted": "#555555",
        "grid": "#e4e4e7",
        "axis": "#111111",
        "threshold": "#c92a2a",
        "bar_helios": "#18181b",
        "bar_fastapi": "#d9480f",
    },
    "dark": {
        "bg": "#0d1117",
        "border": "#30363d",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "grid": "#21262d",
        "axis": "#6e7681",
        "threshold": "#f85149",
        "bar_helios": "#e6edf3",
        "bar_fastapi": "#f0883e",
    },
}

FONT_MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace"


def build_svg(
    helios: dict[str, Any],
    fastapi: dict[str, Any],
    theme_name: str = "light",
) -> str:
    """Render a stark horizontal bar chart comparing Helios and FastAPI scores."""
    t = THEMES[theme_name]
    width, height = 660, 300

    chart_x = 228
    chart_w = 360
    plot_top = 66
    plot_bottom = 264

    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="simple-rag DeepEval baseline results">'
        ),
        (
            f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" '
            f'fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>'
        ),
        (
            f'  <text x="20" y="30" font-family="{FONT_MONO}" font-size="14" '
            f'font-weight="700" fill="{t["text"]}">DeepEval baseline</text>'
        ),
        (
            f'  <text x="20" y="48" font-family="{FONT_MONO}" font-size="10.5" '
            f'fill="{t["muted"]}">'
            "all-MiniLM-L6-v2 | chunk=1000/200 | top_k=4 | threshold=0.50</text>"
        ),
    ]

    # Vertical gridlines & x-axis labels
    for pct in (0, 25, 50, 75, 100):
        gx = chart_x + (pct / 100.0) * chart_w
        if pct == 0:
            stroke = t["axis"]
            dash = ""
        elif pct == 50:
            stroke = t["threshold"]
            dash = ' stroke-dasharray="4 3"'
        else:
            stroke = t["grid"]
            dash = ""

        parts.append(
            f'  <line x1="{gx:.1f}" y1="{plot_top}" x2="{gx:.1f}" '
            f'y2="{plot_bottom}" stroke="{stroke}" stroke-width="1"{dash}/>'
        )
        label_color = t["threshold"] if pct == 50 else t["muted"]
        parts.append(
            f'  <text x="{gx:.1f}" y="{plot_bottom + 18}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="10.5" fill="{label_color}">'
            f"{pct}%</text>"
        )

    # Bottom axis line
    parts.append(
        f'  <line x1="{chart_x}" y1="{plot_bottom}" x2="{chart_x + chart_w}" '
        f'y2="{plot_bottom}" stroke="{t["axis"]}" stroke-width="1"/>'
    )

    # Metric groups with direct row labels (no legend)
    block_start_y = 76
    block_step = 48
    bar_h = 14

    for idx, (metric_key, label) in enumerate(METRICS):
        by = block_start_y + idx * block_step
        h_val = float(helios["summary"][metric_key])
        f_val = float(fastapi["summary"][metric_key])

        parts.append(
            f'  <text x="20" y="{by + 20}" font-family="{FONT_MONO}" font-size="11.5" '
            f'font-weight="700" fill="{t["text"]}">{escape(label)}</text>'
        )

        rows = (
            ("helios", h_val, t["bar_helios"], by),
            ("fastapi", f_val, t["bar_fastapi"], by + 18),
        )
        for row_label, val, color, ry in rows:
            bw = max(val * chart_w, 0.0)
            parts.append(
                f'  <text x="{chart_x - 10}" y="{ry + 10.5:.1f}" text-anchor="end" '
                f'font-family="{FONT_MONO}" font-size="10.5" fill="{t["muted"]}">'
                f"{row_label}</text>"
            )
            parts.append(
                f'  <rect x="{chart_x}" y="{ry}" width="{bw:.1f}" '
                f'height="{bar_h}" fill="{color}"/>'
            )
            parts.append(
                f'  <text x="{width - 18}" y="{ry + 10.5:.1f}" text-anchor="end" '
                f'font-family="{FONT_MONO}" font-size="11" font-weight="700" '
                f'fill="{t["text"]}">{val * 100:.1f}%</text>'
            )

    parts.append("</svg>\n")
    return "\n".join(parts)


def main() -> None:
    helios = json.loads(HELIOS_REPORT.read_text(encoding="utf-8"))
    fastapi = json.loads(FASTAPI_REPORT.read_text(encoding="utf-8"))

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    for theme_name, filename in (
        ("light", "benchmark_overview.svg"),
        ("dark", "benchmark_overview_dark.svg"),
    ):
        svg = build_svg(helios, fastapi, theme_name=theme_name)
        out_path = CHARTS_DIR / filename
        out_path.write_text(svg, encoding="utf-8")
        print(f"Wrote {out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
