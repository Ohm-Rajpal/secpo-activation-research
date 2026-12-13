"""The report's first figure: probe accuracy by layer for both models, and the gap for every training set.

    python -m secpo_probe.main_figure

Top panel: test accuracy on SEP of the main-run probes, Base and SecPO, with 95% intervals.
Bottom panel: the gap (SecPO minus Base, in points) of that run and of the three other
training sets, each with its 95% interval over test pairs. Everything is read from each
run's probes/results.json, so no GPU and no hidden states are needed. Writes
runs/paper_figures/main_figure.{pdf,png}.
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
from .plot_layers import FS, FS_SMALL, INK, MUTED, hollow_final_point, layer_axis_label, model_label, style_axis

# The main run is the key series (black, thick). The others are drawn thinner in colours that
# are not the blue and orange of the two models.
RUNS = [
    ("runs/real_crossed", "Alpaca, injection at end (2,000 pairs, top panel)", INK, "-", 2.2),
    ("runs/real_crossed_randpos", "Alpaca, random position (10,000 pairs)", "#7b5ea7", "-", 1.4),
    ("runs/selfinstruct_randpos", "Self-Instruct (10,000 pairs)", "#00a888", "-", 1.4),
    ("runs/dolly_randpos", "Dolly-15k (4,290 pairs)", MUTED, "--", 1.4),
]


def load(run: str) -> dict:
    return json.load(open(os.path.join(run, "probes", "results.json")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="runs/paper_figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.6, 5.0), sharex=True,
                                  gridspec_kw={"height_ratios": [1, 1], "hspace": 0.1})
    res = load(RUNS[0][0])
    models = res["config"]["models"]
    for m in models:
        rows = sorted((r for r in res["rows"] if r["model"] == m), key=lambda r: r["layer"])
        x = np.array([r["layer"] for r in rows])
        y = 100 * np.array([r["test_acc"] for r in rows])
        st = MODEL_STYLE[m]
        ax.fill_between(x, [100 * r["test_acc_lo"] for r in rows], [100 * r["test_acc_hi"] for r in rows],
                        color=st["color"], alpha=0.15, linewidth=0)
        ax.plot(x, y, color=st["color"], marker=st["marker"], markersize=3.5, linewidth=2, label=st["label"])
        hollow_final_point(ax, x, y, st["color"])
    ax.axhline(50, color=MUTED, linewidth=1, linestyle=":")
    ax.annotate("chance", (x[-1], 50), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=FS_SMALL, color=MUTED)
    ax.set_ylabel("Test accuracy on SEP (%)", color=INK, fontsize=FS)
    ax.set_ylim(40, 102)
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.4), ncol=2, fontsize=FS)
    style_axis(ax)

    ax2.axhline(0, color=MUTED, linewidth=1)
    for run, label, colour, dash, width in reversed(RUNS):  # the main run is drawn last, on top
        r = load(run)
        acc = {m: np.array([row["test_acc"] for row in sorted((q for q in r["rows"] if q["model"] == m),
                                                              key=lambda q: q["layer"])]) for m in models}
        diff = 100 * (acc[models[1]] - acc[models[0]])
        s = r["summary"]
        ax2.fill_between(x, 100 * np.array(s["diff_lo"]), 100 * np.array(s["diff_hi"]), color=colour, alpha=0.13, linewidth=0)
        ax2.plot(x, diff, color=colour, linestyle=dash, linewidth=width, label=label)
        hollow_final_point(ax2, x, diff, colour)
    handles, labels = ax2.get_legend_handles_labels()
    ax2.legend(handles[::-1], labels[::-1], frameon=False, loc="upper center", bbox_to_anchor=(0.46, -0.3), ncol=2,
               fontsize=FS_SMALL, handlelength=2.0, columnspacing=1.2, title="Training set of the probes",
               title_fontsize=FS_SMALL)  # below the axis, clear of every curve
    ax2.set_ylabel(f"Gap (points),\n{model_label(models[1])} − {model_label(models[0])}", color=INK, fontsize=FS)
    ax2.set_xlabel(layer_axis_label(int(x[-1])), color=INK, fontsize=FS)
    ax2.set_xticks(x[::4])
    style_axis(ax2)

    for layer in (13, 26):  # the two layers the text quotes
        for a in (ax, ax2):
            a.axvline(layer, color=MUTED, linewidth=0.8, linestyle=":", alpha=0.8, zorder=0)
        ax.annotate(f"Layer {layer}", (layer, 102), xytext=(0, 2), textcoords="offset points", ha="center",
                    va="bottom", fontsize=FS_SMALL, color=MUTED, annotation_clip=False)

    out = os.path.join(args.out, "main_figure.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.splitext(out)[0] + ".pdf", bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
