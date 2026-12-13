"""Plot probe accuracy by layer for both models, and the gap between them.

    python -m secpo_probe.plot_layers --results runs/placeholder/probes/results.json

The last layer is read after the model's final norm, so it is drawn with a hollow
marker and left out when the plot names the largest gap. Labels use the report's
terms: Layer, Base, SecPO, and the gap in percentage points.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .acts import MODEL_STYLE

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FS_SMALL, FS, FS_TITLE = 10, 11, 12  # sized to stay readable when a figure is placed at about 0.8 of the text width


def layer_axis_label(last: int) -> str:
    return f"Layer (hollow point: Layer {last}, read after the final norm)"


def model_label(m: str) -> str:
    return MODEL_STYLE.get(m, {"label": m})["label"]


def hollow_final_point(ax, x, y, color):
    """Mark the final index, which includes the final norm, as different from the block outputs."""
    ax.plot(x[-1], y[-1], marker="o", markersize=6, markerfacecolor="white",
            markeredgecolor=color, markeredgewidth=1.6, linestyle="none", zorder=3)


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=FS_SMALL)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--metric", default="test_acc", choices=["test_acc", "test_auroc"])
    ap.add_argument("--out", default=None, help="default: next to results.json")
    ap.add_argument("--title-note", default="", help="extra text for the title, e.g. PLACEHOLDER DATA")
    args = ap.parse_args()
    res = json.load(open(args.results))
    models = res["config"]["models"]
    name = {"test_acc": "accuracy", "test_auroc": "AUROC"}[args.metric]

    pct = args.metric == "test_acc"   # accuracy in percent and its gap in points, as in the report's tables
    k100 = 100.0                      # the AUROC gap is also drawn times 100
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.6, 4.3), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
    series = {}
    for m in models:
        rows = sorted((r for r in res["rows"] if r["model"] == m), key=lambda r: r["layer"])
        x = np.array([r["layer"] for r in rows])
        y = np.array([r[args.metric] for r in rows])
        st = MODEL_STYLE.get(m, {"color": MUTED, "label": m, "marker": "o"})
        scale = 100.0 if pct else 1.0
        if pct:
            ax.fill_between(x, [100 * r["test_acc_lo"] for r in rows], [100 * r["test_acc_hi"] for r in rows],
                            color=st["color"], alpha=0.15, linewidth=0)
        ax.plot(x, scale * y, color=st["color"], marker=st["marker"], markersize=4, linewidth=2, label=st["label"])
        hollow_final_point(ax, x, scale * y, st["color"])
        series[m] = y
    chance = 50 if pct else 0.5
    ax.axhline(chance, color=MUTED, linewidth=1, linestyle=":")
    ax.annotate("chance", (x[-1], chance), xytext=(0, 4), textcoords="offset points",
                ha="right", fontsize=FS_SMALL, color=MUTED)
    ax.set_ylabel(f"Test {name}" + (" (%)" if pct else ""), color=INK, fontsize=FS)
    ax.set_ylim((40, 102) if pct else (0.4, 1.02))
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.38), ncol=2, fontsize=FS)  # clear of the curves and of "chance"
    if args.title_note:
        ax.set_title(args.title_note, color=INK, fontsize=FS_TITLE, loc="left")
    style_axis(ax)

    diff = k100 * (series[models[1]] - series[models[0]])
    unit = "points" if pct else "x100"
    ax2.axhline(0, color=MUTED, linewidth=1)
    if pct:
        s = res["summary"]
        ax2.fill_between(x, k100 * np.array(s["diff_lo"]), k100 * np.array(s["diff_hi"]), color=MUTED, alpha=0.18,
                         linewidth=0, label="95% interval over test pairs")
        ax2.legend(frameon=False, loc="upper right", fontsize=FS_SMALL)
    ax2.plot(x, diff, color=INK, marker="o", markersize=3.5, linewidth=1.8)
    hollow_final_point(ax2, x, diff, INK)
    k = int(np.abs(diff[:-1]).argmax())  # the last layer includes the final norm, so it is not a candidate
    note = f"largest gap before the final norm: Layer {k} ({diff[k]:+.1f} {unit})"
    onset = res["summary"].get("onset_layer") if pct else None
    if onset is not None:
        for a in (ax, ax2):
            a.axvline(onset, color=MUTED, linewidth=0.8, alpha=0.6, zorder=0)
        note = f"vertical line: gap first exceeds {100 * res['summary'].get('onset_min_gap', 0.02):.0f} points (Layer {onset})\n" + note
    ax2.text(0.01, 0.04, note, transform=ax2.transAxes, ha="left", va="bottom", fontsize=FS_SMALL, color=INK)
    ax2.set_ylabel(f"Gap ({unit}),\n{model_label(models[1])} − {model_label(models[0])}", color=INK, fontsize=FS_SMALL)
    ax2.set_xlabel(layer_axis_label(int(x[-1])), color=INK, fontsize=FS)
    ax2.set_xticks(x[::4])
    ax2.margins(y=0.35)
    style_axis(ax2)

    out = args.out or os.path.join(os.path.dirname(args.results), f"{args.metric}_by_layer.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.splitext(out)[0] + ".pdf", bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
