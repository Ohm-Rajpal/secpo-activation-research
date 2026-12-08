"""Two figures for the paper, drawn from result files only.

    python -m secpo_probe.paper_figures

No model is loaded and nothing is fit: every plotted number is read from a run's
probes/followup.json (analysis K) or probes/learning_curve.json. Writes, into --out
(default runs/paper_figures/), each figure as pdf and png, and paper_figures.json with
every plotted number and a config block.

    gap_by_layer_all_runs   Two stacked panels sharing the x axis, hidden-state indices 0 to 32.
                            Top: accuracy gap, SecPO minus Base, in points. Bottom: AUROC gap
                            x100. One line per run with its 95% band over test pairs.
    gap_by_training_size    Three panels side by side with a shared y axis, Layers 16, 20 and 26.
                            Accuracy gap in points against the number of training pairs (log
                            scale). Per source: one thin line per subset seed joined to the
                            all-pairs point, a thick line for the mean over the seeds, and the
                            all-pairs point with its 95% interval over test pairs. No sd bars:
                            the draws overlap, so their sd understates the spread.

Every gap is the second model minus the first, times 100. After drawing, the numbers are read
back from the figure's artists and compared with a second, separate read of the source files;
the largest difference is printed and written to the json, and the module fails if it is not 0
to rounding.

Colours: three hues of a colour-blind-checked categorical palette (blue, orange, aqua) and a
neutral gray for the main run, which is the reference the other runs are compared with. Over all
six pairs the smallest OKLab distance x100 is 12.8 under simulated protanopia and deuteranopia
and 18.9 with full colour vision, and every colour has a contrast of at least 3 to 1 on white.
Each series also has its own marker or dash, so no series is identified by colour alone.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

WIDTH_IN = 5.5
GRAY, BLUE, ORANGE, AQUA = "#666666", "#257de0", "#e76624", "#00a888"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

# label, run directory, colour, line style, marker
LAYER_RUNS = [
    ("Alpaca, injection at the end (2,000 pairs)", "runs/real_crossed", GRAY, (0, (4, 2)), None),
    ("Alpaca, random position (10,000 pairs)", "runs/real_crossed_randpos", BLUE, "-", "o"),
    ("Self-Instruct (10,000 pairs)", "runs/selfinstruct_randpos", ORANGE, "-", "s"),
    ("Dolly-15k (4,290 pairs)", "runs/dolly_randpos", AQUA, "-", "^"),
]
# label, run directory, colour, marker, cap width of the interval bar (two widths, so that neither bar hides the other at 10,000 pairs)
SIZE_RUNS = [
    ("Alpaca, random position", "runs/real_crossed_randpos", BLUE, "o", 3.6),
    ("Self-Instruct", "runs/selfinstruct_randpos", ORANGE, "s", 2.0),
]
SIZE_LAYERS = [16, 20, 26]
SIZE_TICKS = [500, 1000, 2000, 4290, 7000, 10000]


def load(run: str, name: str) -> dict:
    return json.load(open(os.path.join(run, "probes", name + ".json")))


def style() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "figure.dpi": 150,
    })


def tidy(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_color(INK)


# ---------------------------------------------------------------- figure a

def layer_series(run: str) -> dict:
    """Analysis K of a run, per hidden-state index, in points."""
    fu = load(run, "followup")
    layers = [L["layer"] for L in fu["layers"]]
    K = [L["K"] for L in fu["layers"]]
    pts = lambda xs: [100 * float(x) for x in xs]
    return {"run": run, "source": os.path.join(run, "probes", "followup.json") + ": layers[i].K",
            "n_train_pairs": fu["config"]["n_rows"]["train"] // 2, "layer": layers,
            "acc_gap": pts(k["acc_gap"] for k in K), "acc_gap_lo": pts(k["acc_gap_ci"][0] for k in K),
            "acc_gap_hi": pts(k["acc_gap_ci"][1] for k in K),
            "auroc_gap_x100": pts(k["auroc_gap"] for k in K), "auroc_gap_x100_lo": pts(k["auroc_gap_ci"][0] for k in K),
            "auroc_gap_x100_hi": pts(k["auroc_gap_ci"][1] for k in K)}


def fig_gap_by_layer(runs) -> tuple:
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(WIDTH_IN, 4.5))
    data, drawn = [], []
    panels = (("acc_gap", "Accuracy gap,\nSecPO − Base (points)"), ("auroc_gap_x100", "AUROC gap ×100,\nSecPO − Base"))
    for label, run, colour, dash, marker in runs:
        s = layer_series(run) | {"label": label, "colour": colour}
        data.append(s)
        x = np.asarray(s["layer"])
        for ax, (key, _) in zip(axes, panels):
            band = ax.fill_between(x, s[key + "_lo"], s[key + "_hi"], color=colour, alpha=0.16, linewidth=0)
            (line,) = ax.plot(x, s[key], color=colour, linewidth=1.5, linestyle=dash, marker=marker, markersize=3.6,
                              markevery=(2, 4), markeredgecolor="white", markeredgewidth=0.6, solid_capstyle="round",
                              label=label)
            drawn.append({"figure": "gap_by_layer_all_runs", "run": run, "quantity": key, "line": line, "band": band})
    for ax, (_, ylabel) in zip(axes, panels):
        ax.axhline(0, color=INK, linewidth=0.7, zorder=1.5)
        ax.set_ylabel(ylabel)
        tidy(ax)
    axes[1].set_xlabel("Layer")
    axes[1].set_xlim(-0.5, 32.5)
    axes[1].xaxis.set_major_locator(FixedLocator(list(range(0, 33, 4))))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, handlelength=2.6, columnspacing=1.6,
               labelspacing=0.35, bbox_to_anchor=(0.5, 1.0))   # above the panels: no place inside is free of data
    fig.align_ylabels(axes)
    fig.tight_layout(pad=0.4, h_pad=0.8, rect=(0, 0, 1, 0.925))
    return fig, data, drawn


# ---------------------------------------------------------------- figure b

def size_series(run: str, layers: list[int]) -> dict:
    """The learning curve of a run at `layers`, in points."""
    lc = load(run, "learning_curve")
    n_all = lc["config"]["n_all_pairs"]
    sizes = sorted(int(n) for n in lc["sizes"] if int(n) != n_all)
    out = {"run": run, "source": os.path.join(run, "probes", "learning_curve.json") + ": sizes[n].layers[l]",
           "train_pairs": sizes + [n_all], "n_seeds": lc["config"]["n_subsets"], "layers": {}}
    for l in layers:
        full = lc["sizes"][str(n_all)]["layers"][str(l)]
        per_size = [lc["sizes"][str(n)]["layers"][str(l)] for n in sizes]
        out["layers"][str(l)] = {
            "mean_gap": [100 * float(v["acc_gap"]) for v in per_size] + [100 * float(full["acc_gap"])],
            "gap_by_seed": [[100 * float(v["acc_gap_by_seed"][s]) for v in per_size] + [100 * float(full["acc_gap"])]
                            for s in range(lc["config"]["n_subsets"])],
            "all_pairs_gap": 100 * float(full["acc_gap"]),
            "all_pairs_gap_ci": [100 * float(c) for c in full["acc_gap_ci"]]}
    return out


def fig_gap_by_size(runs, layers) -> tuple:
    fig, axes = plt.subplots(1, len(layers), sharey=True, figsize=(WIDTH_IN, 2.75))
    data, drawn = [], []
    for label, run, colour, marker, cap in runs:
        s = size_series(run, layers) | {"label": label, "colour": colour}
        data.append(s)
        x = np.asarray(s["train_pairs"], dtype=float)
        for ax, l in zip(axes, layers):
            v = s["layers"][str(l)]
            seeds = [ax.plot(x, g, color=colour, linewidth=0.6, alpha=0.45, zorder=2)[0] for g in v["gap_by_seed"]]
            (mean,) = ax.plot(x, v["mean_gap"], color=colour, linewidth=1.8, solid_capstyle="round", zorder=3)
            lo, hi = v["all_pairs_gap_ci"]
            bar = ax.errorbar([x[-1]], [v["all_pairs_gap"]], yerr=[[v["all_pairs_gap"] - lo], [hi - v["all_pairs_gap"]]],
                              color=colour, marker=marker, markersize=4.6, markeredgecolor="white", markeredgewidth=0.7,
                              elinewidth=1.1, capsize=cap, capthick=1.1, linestyle="none", zorder=4)
            drawn.append({"figure": "gap_by_training_size", "run": run, "layer": l, "seeds": seeds, "mean": mean, "bar": bar})
    for ax, l in zip(axes, layers):
        ax.axhline(0, color=INK, linewidth=0.7, zorder=1.5)
        ax.set_xscale("log")
        ax.set_xlim(430, 11800)
        ax.xaxis.set_major_locator(FixedLocator(SIZE_TICKS))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{n:,}" for n in SIZE_TICKS], rotation=55, ha="right", rotation_mode="anchor")
        ax.set_title(f"Layer {l}", pad=3)
        ax.set_xlabel("Training pairs")
        tidy(ax)
    axes[0].set_ylabel("Accuracy gap,\nSecPO − Base (points)")
    handles = [Line2D([], [], color=c, linewidth=1.8, marker=m, markersize=4.6, markeredgecolor="white", markeredgewidth=0.7, label=lab)
               for lab, _, c, m, _ in runs]
    handles += [Line2D([], [], color=MUTED, linewidth=0.6, alpha=0.7, label="one random draw of the pairs"),
                Line2D([], [], color=MUTED, linewidth=1.8, label="mean of the five draws"),
                Line2D([], [], color=MUTED, linewidth=1.1, marker="|", markersize=7, markeredgewidth=1.1, linestyle="none",
                       label="all 10,000 pairs, 95% interval")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, handlelength=2.2, columnspacing=1.2,
               labelspacing=0.35, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.4, w_pad=0.9, rect=(0, 0, 1, 0.87))
    return fig, data, drawn


# ---------------------------------------------------------------- check against the source files

def reread_layers(run: str) -> dict:
    """A second read of analysis K, written apart from layer_series on purpose."""
    out = {"acc_gap": [], "acc_gap_lo": [], "acc_gap_hi": [], "auroc_gap_x100": [], "auroc_gap_x100_lo": [], "auroc_gap_x100_hi": []}
    with open(os.path.join(run, "probes", "followup.json")) as f:
        for L in json.load(f)["layers"]:
            for key, name in (("acc", "acc_gap"), ("auroc", "auroc_gap_x100")):
                out[name].append(L["K"][key + "_gap"] * 100)
                out[name + "_lo"].append(L["K"][key + "_gap_ci"][0] * 100)
                out[name + "_hi"].append(L["K"][key + "_gap_ci"][1] * 100)
    return out


def check(drawn: list[dict]) -> dict:
    """Largest absolute difference between what the artists hold and the source files, and the count of values compared."""
    worst, n = 0.0, 0

    def cmp(a, b) -> None:
        nonlocal worst, n
        a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
        if a.shape != b.shape:
            raise SystemExit(f"check: {a.shape} plotted values against {b.shape} in the source file")
        worst, n = max(worst, float(np.max(np.abs(a - b)))), n + a.size

    for d in drawn:
        if d["figure"] == "gap_by_layer_all_runs":
            src = reread_layers(d["run"])
            cmp(d["line"].get_ydata(), src[d["quantity"]])
            cmp(d["line"].get_xdata(), range(len(src[d["quantity"]])))
            ys = np.sort(d["band"].get_paths()[0].vertices[:, 1])   # the band's outline holds both bounds
            want = np.sort(np.concatenate([src[d["quantity"] + "_lo"], src[d["quantity"] + "_hi"]]))
            for v in want:                                          # every bound is on the outline
                cmp([ys[np.argmin(np.abs(ys - v))]], [v])
        else:
            with open(os.path.join(d["run"], "probes", "learning_curve.json")) as f:
                lc = json.load(f)
            n_all = str(lc["config"]["n_all_pairs"])
            sizes = sorted((k for k in lc["sizes"] if k != n_all), key=int)
            at = lambda k: lc["sizes"][k]["layers"][str(d["layer"])]
            full = at(n_all)
            for s, line in enumerate(d["seeds"]):
                cmp(line.get_ydata(), [at(k)["acc_gap_by_seed"][s] * 100 for k in sizes] + [full["acc_gap"] * 100])
                cmp(line.get_xdata(), [int(k) for k in sizes] + [int(n_all)])
            cmp(d["mean"].get_ydata(), [at(k)["acc_gap"] * 100 for k in sizes] + [full["acc_gap"] * 100])
            point, _, (segments,) = d["bar"].lines
            cmp(point.get_ydata(), [full["acc_gap"] * 100])
            cmp(point.get_xdata(), [int(n_all)])
            cmp(segments.get_segments()[0][:, 1], [c * 100 for c in full["acc_gap_ci"]])
    return {"max_abs_diff_points": worst, "n_values_compared": n,
            "how": "values read back from the drawn lines, bands and interval bars, against a second read of the source json files"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="runs/paper_figures")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    style()

    fig_a, data_a, drawn_a = fig_gap_by_layer(LAYER_RUNS)
    fig_b, data_b, drawn_b = fig_gap_by_size(SIZE_RUNS, SIZE_LAYERS)
    checks = check(drawn_a + drawn_b)
    if checks["max_abs_diff_points"] > 1e-9:
        raise SystemExit(f"a plotted value differs from its source file by {checks['max_abs_diff_points']:.3e} points")

    files = {}
    for name, fig in (("gap_by_layer_all_runs", fig_a), ("gap_by_training_size", fig_b)):
        files[name] = [os.path.join(args.out, f"{name}.{ext}") for ext in ("pdf", "png")]
        for path in files[name]:
            fig.savefig(path, dpi=args.dpi)
        plt.close(fig)
    config = {
        "out": args.out, "dpi": args.dpi, "width_inches": WIDTH_IN,
        "heights_inches": {"gap_by_layer_all_runs": 4.5, "gap_by_training_size": 2.75},
        "gap": "secpo minus base, in points (accuracy gap x100; AUROC gap x100)",
        "intervals": "95% percentile, paired bootstrap over the 2,000 test pairs, as stored in the source files",
        "gap_by_layer_all_runs": "analysis K of each run's probes/followup.json, hidden-state indices 0 to 32; a marker every fourth index is decoration, the line holds every index",
        "gap_by_training_size": "probes/learning_curve.json of the two runs; thin lines are subset seeds 0 to 4, each joined to the fit on all pairs; "
                                "the thick line is their mean; no sd is drawn because the draws overlap",
        "layers_of_gap_by_training_size": SIZE_LAYERS, "x_ticks_of_gap_by_training_size": SIZE_TICKS,
        "colours": {label: colour for label, _, colour, *_ in LAYER_RUNS},
        "colour_check": "all six pairs: smallest OKLab distance x100 is 12.8 under simulated protanopia or deuteranopia (Machado 2009, severity 1) "
                        "and 18.9 with full colour vision; contrast on white at least 3 to 1; the gray is neutral on purpose (the reference run)",
        "font": "DejaVu Sans, 7 to 8 pt at the figure's own width",
        "matplotlib": matplotlib.__version__,
    }
    json_path = os.path.join(args.out, "paper_figures.json")
    json.dump({"config": config, "checks": checks, "files": files,
               "figures": {"gap_by_layer_all_runs": {"series": data_a}, "gap_by_training_size": {"series": data_b}}},
              open(json_path, "w"), indent=1)
    print(f"check: {checks['n_values_compared']:,} plotted values compared with the source files, largest difference "
          f"{checks['max_abs_diff_points']:.1e} points")
    for name, paths in files.items():
        print(f"wrote {paths[0]} and {paths[1]}")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
