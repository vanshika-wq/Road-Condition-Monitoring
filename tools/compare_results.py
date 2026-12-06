"""Aggregate result JSONs into ablation & comparison tables (CSV, Markdown, PNG)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDERED_VARIANTS = [
    ("baseline", "YOLOv8n (Baseline)", False, False, False),
    ("dat", "+DAT (C2f_DAttn)", True, False, False),
    ("slim", "+Slim-neck (GSConv+VoVGSCSP)", False, True, False),
    ("mpdiou", "+MPDIoU", False, False, True),
    ("final", "Final (+DAT +Slim-neck +MPDIoU)", True, True, True),
]

CLASSES = ["D00", "D10", "D20", "D40"]


def load_results(results_dir: Path) -> dict[str, dict]:
    """Load all variant JSON files in results_dir."""
    loaded: dict[str, dict] = {}
    if not results_dir.exists():
        return loaded
    for path in sorted(results_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        variant = data.get("variant") or path.stem
        loaded[variant] = data
    return loaded


def _fmt(val: float | None, decimals: int = 3) -> str:
    if val is None:
        return "Pending"
    return f"{val:.{decimals}f}"


def build_rows(results: dict[str, dict]) -> list[dict]:
    """Build ordered rows from existing JSONs, keeping placeholders for pending runs."""
    rows: list[dict] = []
    seen: set[str] = set()

    for key, label, dat, slim, mpdiou in ORDERED_VARIANTS:
        seen.add(key)
        data = results.get(key)
        if data is None:
            rows.append(
                {
                    "variant": key,
                    "display_name": label,
                    "DAT": "Yes" if dat else "-",
                    "Slim-neck": "Yes" if slim else "-",
                    "MPDIoU": "Yes" if mpdiou else "-",
                    "precision": None,
                    "recall": None,
                    "mAP50": None,
                    "mAP50_95": None,
                    "D00": None,
                    "D10": None,
                    "D20": None,
                    "D40": None,
                    "params_m": None,
                    "weights_mb": None,
                    "fps_t4": None,
                }
            )
        else:
            m = data.get("metrics", {})
            ap = m.get("ap50_per_class", {})
            eff = data.get("efficiency", {})
            rows.append(
                {
                    "variant": key,
                    "display_name": data.get("display_name", label),
                    "DAT": "Yes" if data.get("dat", dat) else "-",
                    "Slim-neck": "Yes" if data.get("slim_neck", slim) else "-",
                    "MPDIoU": "Yes" if data.get("mpdiou", mpdiou) else "-",
                    "precision": m.get("precision"),
                    "recall": m.get("recall"),
                    "mAP50": m.get("mAP50"),
                    "mAP50_95": m.get("mAP50_95"),
                    "D00": ap.get("D00"),
                    "D10": ap.get("D10"),
                    "D20": ap.get("D20"),
                    "D40": ap.get("D40"),
                    "params_m": eff.get("params_m"),
                    "weights_mb": eff.get("weights_mb"),
                    "fps_t4": eff.get("fps_t4"),
                }
            )

    # Append any additional custom JSONs (e.g. dat_slim)
    for key, data in results.items():
        if key in seen:
            continue
        m = data.get("metrics", {})
        ap = m.get("ap50_per_class", {})
        eff = data.get("efficiency", {})
        rows.append(
            {
                "variant": key,
                "display_name": data.get("display_name", key),
                "DAT": "Yes" if data.get("dat") else "-",
                "Slim-neck": "Yes" if data.get("slim_neck") else "-",
                "MPDIoU": "Yes" if data.get("mpdiou") else "-",
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "mAP50": m.get("mAP50"),
                "mAP50_95": m.get("mAP50_95"),
                "D00": ap.get("D00"),
                "D10": ap.get("D10"),
                "D20": ap.get("D20"),
                "D40": ap.get("D40"),
                "params_m": eff.get("params_m"),
                "weights_mb": eff.get("weights_mb"),
                "fps_t4": eff.get("fps_t4"),
            }
        )
    return rows


def write_csv(rows: list[dict], out_csv: Path) -> None:
    fieldnames = [
        "variant",
        "display_name",
        "DAT",
        "Slim-neck",
        "MPDIoU",
        "precision",
        "recall",
        "mAP50",
        "mAP50_95",
        "D00",
        "D10",
        "D20",
        "D40",
        "params_m",
        "weights_mb",
        "fps_t4",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def write_markdown(rows: list[dict], out_md: Path) -> str:
    lines = [
        "## Ablation Study (50 Epochs, Tesla T4, 4-Class RDD2022 Test Split)",
        "",
        "| Model | DAT | Slim-neck | MPDIoU | P | R | mAP50 | mAP50-95 | Params (M) | Weights (MB) | FPS (T4) |",
        "|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['display_name']} | {r['DAT']} | {r['Slim-neck']} | {r['MPDIoU']} "
            f"| {_fmt(r['precision'])} | {_fmt(r['recall'])} | {_fmt(r['mAP50'])} | {_fmt(r['mAP50_95'])} "
            f"| {_fmt(r['params_m'], 2)} | {_fmt(r['weights_mb'], 2)} | {_fmt(r['fps_t4'], 1)} |"
        )

    lines.extend(
        [
            "",
            "## Per-Class AP@50 Comparison",
            "",
            "| Model | D00 (Longitudinal) | D10 (Transverse) | D20 (Alligator) | D40 (Pothole) | mAP50 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        lines.append(
            f"| {r['display_name']} | {_fmt(r['D00'])} | {_fmt(r['D10'])} "
            f"| {_fmt(r['D20'])} | {_fmt(r['D40'])} | {_fmt(r['mAP50'])} |"
        )

    md_text = "\n".join(lines) + "\n"
    out_md.write_text(md_text, encoding="utf-8")
    return md_text


def write_chart(rows: list[dict], out_png: Path) -> None:
    completed = [r for r in rows if r["mAP50"] is not None]
    if not completed:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Overall metrics per completed variant
    labels = [r["variant"] for r in completed]
    metrics = ["precision", "recall", "mAP50", "mAP50_95"]
    metric_names = ["Precision", "Recall", "mAP@50", "mAP@50-95"]
    x = list(range(len(labels)))
    width = 0.18

    ax0 = axes[0]
    for idx, (m_key, m_name) in enumerate(zip(metrics, metric_names)):
        vals = [r[m_key] or 0.0 for r in completed]
        offset = (idx - 1.5) * width
        bars = ax0.bar([xi + offset for xi in x], vals, width=width, label=m_name)
        for bar in bars:
            h = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, rotation=15)
    ax0.set_ylim(0, 1.0)
    ax0.set_title("Overall Detection Metrics (Test Split)")
    ax0.set_ylabel("Score")
    ax0.legend(fontsize=8)
    ax0.grid(axis="y", linestyle="--", alpha=0.4)

    # Right: Per-class AP50
    ax1 = axes[1]
    c_width = 0.18
    for idx, cls_name in enumerate(CLASSES):
        vals = [r[cls_name] or 0.0 for r in completed]
        offset = (idx - 1.5) * c_width
        bars = ax1.bar([xi + offset for xi in x], vals, width=c_width, label=cls_name)
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15)
    ax1.set_ylim(0, 1.0)
    ax1.set_title("Per-Class AP@50 (Test Split)")
    ax1.set_ylabel("AP@50")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def generate_all(results_dir: Path, out_dir: Path) -> tuple[Path, Path, Path]:
    results = load_results(results_dir)
    rows = build_rows(results)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "ablation_table.csv"
    out_md = out_dir / "ablation_table.md"
    out_png = out_dir / "ablation_chart.png"

    write_csv(rows, out_csv)
    md_text = write_markdown(rows, out_md)
    write_chart(rows, out_png)
    print(md_text)
    return out_csv, out_md, out_png


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate ablation tables and bar chart from results/*.json.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    out_csv, out_md, out_png = generate_all(args.results_dir, args.out_dir)
    print(f"Generated: {out_csv}, {out_md}, {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
