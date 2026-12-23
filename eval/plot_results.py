"""Generate clean light/dark SVG evaluation charts from DeepEval JSON reports."""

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
        "text": "#1f2328",
        "muted": "#656d76",
        "grid": "#e8ecef",
        "axis": "#d0d7de",
        "threshold": "#9a6700",
        "bar_helios": "#475569",
        "bar_fastapi": "#2563eb",
    },
    "dark": {
        "bg": "#0d1117",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "grid": "#21262d",
        "axis": "#30363d",
        "threshold": "#d29922",
        "bar_helios": "#94a3b8",
        "bar_fastapi": "#58a6ff",
    },
}

FONT_SANS = (
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', "
    "Helvetica, Arial, sans-serif"
)


def _rounded_bar(x: float, y: float, w: float, h: float, r: float, fill: str) -> str:
    """Horizontal bar with a subtle rounded right edge and flat left edge."""
    if w <= 0:
        return ""
    r = min(r, w / 2, h / 2)
    d = (
        f"M {x:.1f},{y:.1f} "
        f"L {x + w - r:.1f},{y:.1f} "
        f"Q {x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} "
        f"L {x + w:.1f},{y + h - r:.1f} "
        f"Q {x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} "
        f"L {x:.1f},{y + h:.1f} Z"
    )
    return f'  <path d="{d}" fill="{fill}"/>'


def build_svg(
    helios: dict[str, Any],
    fastapi: dict[str, Any],
    theme_name: str = "light",
) -> str:
    """Render a clean grouped horizontal bar chart comparing baseline scores."""
    t = THEMES[theme_name]
    width, height = 700, 324

    chart_x = 176
    chart_w = 450
    plot_top = 74
    plot_bottom = 266

    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="simple-rag DeepEval baseline results">'
        ),
        f'  <rect width="{width}" height="{height}" rx="8" fill="{t["bg"]}"/>',
        (
            f'  <text x="24" y="34" font-family="{FONT_SANS}" font-size="16" '
            f'font-weight="600" fill="{t["text"]}">Baseline RAG evaluation</text>'
        ),
        (
            f'  <text x="24" y="54" font-family="{FONT_SANS}" font-size="12" '
            f'fill="{t["muted"]}">'
            "DeepEval · all-MiniLM-L6-v2 · chunk 1000/200 · top_k 4</text>"
        ),
    ]

    # Inline legend (top right)
    legend_y = 30
    parts.extend(
        [
            f'  <rect x="448" y="{legend_y - 8}" width="10" height="10" rx="2" fill="{t["bar_helios"]}"/>',
            f'  <text x="464" y="{legend_y + 1}" font-family="{FONT_SANS}" font-size="11.5" fill="{t["muted"]}">Helios (n=8)</text>',
            f'  <rect x="552" y="{legend_y - 8}" width="10" height="10" rx="2" fill="{t["bar_fastapi"]}"/>',
            f'  <text x="568" y="{legend_y + 1}" font-family="{FONT_SANS}" font-size="11.5" fill="{t["muted"]}">FastAPI (n=16*)</text>',
        ]
    )

    # Vertical gridlines & x-axis labels
    for pct in (0, 25, 50, 75, 100):
        gx = chart_x + (pct / 100.0) * chart_w
        if pct == 0:
            stroke = t["axis"]
            dash = ""
            lw = "1"
        elif pct == 50:
            stroke = t["threshold"]
            dash = ' stroke-dasharray="3 3" stroke-opacity="0.7"'
            lw = "1"
        else:
            stroke = t["grid"]
            dash = ""
            lw = "1"

        parts.append(
            f'  <line x1="{gx:.1f}" y1="{plot_top}" x2="{gx:.1f}" '
            f'y2="{plot_bottom}" stroke="{stroke}" stroke-width="{lw}"{dash}/>'
        )
        label_color = t["threshold"] if pct == 50 else t["muted"]
        parts.append(
            f'  <text x="{gx:.1f}" y="{plot_bottom + 18}" text-anchor="middle" '
            f'font-family="{FONT_SANS}" font-size="11" fill="{label_color}">'
            f"{pct}%</text>"
        )

    # Subtle threshold caption above the 50% line
    tx = chart_x + 0.5 * chart_w
    parts.append(
        f'  <text x="{tx:.1f}" y="{plot_top - 6}" text-anchor="middle" '
        f'font-family="{FONT_SANS}" font-size="10" fill="{t["threshold"]}">'
        "pass threshold</text>"
    )

    # Metric rows
    block_start_y = 84
    block_step = 46
    bar_h = 12
    bar_gap = 4

    for idx, (metric_key, label) in enumerate(METRICS):
        by = block_start_y + idx * block_step
        h_val = float(helios["summary"][metric_key])
        f_val = float(fastapi["summary"][metric_key])

        parts.append(
            f'  <text x="{chart_x - 16}" y="{by + bar_h + 6:.1f}" text-anchor="end" '
            f'font-family="{FONT_SANS}" font-size="12.5" font-weight="500" '
            f'fill="{t["text"]}">{escape(label)}</text>'
        )

        rows = (
            (h_val, t["bar_helios"], by),
            (f_val, t["bar_fastapi"], by + bar_h + bar_gap),
        )
        for val, color, ry in rows:
            bw = max(val * chart_w, 0.0)
            parts.append(_rounded_bar(chart_x, ry, bw, bar_h, 2.5, color))
            parts.append(
                f'  <text x="{chart_x + bw + 8:.1f}" y="{ry + bar_h - 2:.1f}" '
                f'font-family="{FONT_SANS}" font-size="11" font-weight="500" '
                f'fill="{t["text"]}">{val * 100:.1f}%</text>'
            )

    # Minimal footnote
    parts.append(
        f'  <text x="24" y="{height - 16}" font-family="{FONT_SANS}" font-size="10.5" '
        f'fill="{t["muted"]}">'
        "*Excludes 2 unanswerable FastAPI questions from Answer Relevancy, Contextual Precision, and Contextual Recall (n=14).</text>"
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
