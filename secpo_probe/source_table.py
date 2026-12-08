"""The table of Checkpoints 4b and 5b: the Base-SecPO gap by training source and training size.

    python -m secpo_probe.source_table --out runs/selfinstruct_randpos/probes
    python -m secpo_probe.source_table --out runs/dolly_randpos/probes

It fits nothing and loads no hidden state: every number is copied from a run's
probes/followup.json (the fit on all pairs: analyses K, B and J) or probes/run_report.json
(the fits on random subsets of the pairs: seeds 0 to 4). A run whose files do not exist yet
is left out, so the same command gives the six rows of 4b and the seven of 5b.

Rows: the main run; the Step 3 run on all pairs, on random 4,290 and on random 2,000 pairs;
the Self-Instruct run on all pairs and on random 4,290 pairs; the Dolly run on all its
4,290 pairs. Every gap is the second model minus the first.

Also written: the comparison of the sources at 4,290 pairs, per layer: each source's mean gap,
its sd over the five draws and the draws themselves, and the difference from the Step 3 run.
For a source with one fit (Dolly) the difference is given in units of Step 3's sd over draws.

Writes <out>/source_table.json and source_table.txt.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

EQUAL_SIZE = 4290


def load(run: str, name: str):
    path = os.path.join(run, "probes", name + ".json")
    return json.load(open(path)) if os.path.exists(path) else None


def cell(f: dict, models: list[str]) -> dict:
    """The parts of a followup forms() entry that the table shows."""
    out = {m: {k: f[m][k] for k in ("acc", "auroc", "clean_flagged", "injected_missed") if k in f[m]} for m in models}
    out.update({k: f[k] for k in ("acc_gap", "acc_gap_ci", "acc_gap_sd", "acc_gap_by_seed", "auroc_gap", "auroc_gap_ci", "auroc_gap_sd",
                                  "auroc_gap_by_seed", "n_seeds") if k in f})
    return out


def build(args) -> dict:
    models, rows, missing = args.models, [], []
    runs = (("Main run (Alpaca, end only)", args.main, []),
            ("Step 3 (Alpaca, random position)", args.step3, [EQUAL_SIZE, 2000]),
            ("Step 4 (Self-Instruct)", args.selfinstruct, [EQUAL_SIZE]),
            ("Step 5 (Dolly-15k)", args.dolly, []))
    flagged = {}
    for name, run, subset_sizes in runs:
        fu = load(run, "followup")
        if fu is None:
            missing.append(run)
            continue
        layer = {L["layer"]: L for L in fu["layers"]}
        n_pairs = fu["config"]["n_rows"]["train"] // 2
        J = layer[args.detail_layer]["J"]
        rows.append({"run": run, "source": name, "fit_on": f"all {n_pairs:,} pairs", "n_pairs": n_pairs, "n_draws": 1,
                     "from": "followup.json: analysis K; in-source from B (probe, inside_train); length-matched from J",
                     "layers": {str(l): cell(layer[l]["K"], models) for l in args.layers},
                     "in_source_acc": {m: layer[args.detail_layer]["B"]["probe"]["inside_train"][m]["acc"] for m in models},
                     "length_matched": cell(J["matched"], models) | {"n_rows": fu["length"]["n_matched_rows"][0]},
                     "length_reference": cell(J["reference"], models)})
        flagged[run] = [L["layer"] for L in fu["layers"] if L["J"]["length_flag"]["flag"]]
        rr = load(run, "run_report")
        for n in subset_sizes:
            if rr is None or str(n) not in rr["fewer_pairs"]:
                missing.append(f"{run}: fits on {n} pairs")
                continue
            v = rr["fewer_pairs"][str(n)]
            rows.append({"run": run, "source": name, "fit_on": f"random {n:,} pairs", "n_pairs": n, "n_draws": v["n_seeds"],
                         "from": "run_report.json: fewer_pairs",
                         "layers": {str(l): cell(v["layers"][str(l)], models) for l in args.layers}})

    # the sources at equal size: draws of 4,290 pairs, or a run whose own size that is
    at_size = [r for r in rows if r["n_pairs"] == EQUAL_SIZE]
    ref = next((r for r in at_size if r["run"] == args.step3), None)
    equal = {}
    if ref is not None:
        for l in map(str, args.layers):
            a = ref["layers"][l]
            entry = {"reference": {"run": ref["run"], "gap": a["acc_gap"], "sd_over_draws": a["acc_gap_sd"], "draws": a["acc_gap_by_seed"],
                                   "auroc_gap": a["auroc_gap"], "auroc_sd_over_draws": a["auroc_gap_sd"]}, "others": []}
            for r in at_size:
                if r is ref:
                    continue
                b = r["layers"][l]
                o = {"run": r["run"], "n_draws": r["n_draws"], "gap": b["acc_gap"], "gap_ci_test_pairs": b["acc_gap_ci"],
                     "difference_from_reference": b["acc_gap"] - a["acc_gap"], "auroc_gap": b["auroc_gap"],
                     "auroc_difference_from_reference": b["auroc_gap"] - a["auroc_gap"]}
                if r["n_draws"] > 1:  # two means of n draws each
                    se = float(np.sqrt(a["acc_gap_sd"] ** 2 / ref["n_draws"] + b["acc_gap_sd"] ** 2 / r["n_draws"]))
                    o.update(sd_over_draws=b["acc_gap_sd"], draws=b["acc_gap_by_seed"], se_of_difference_from_draws=se,
                             difference_over_se=(b["acc_gap"] - a["acc_gap"]) / se,
                             draws_outside_reference_range=int(sum(g < min(a["acc_gap_by_seed"]) or g > max(a["acc_gap_by_seed"])
                                                                   for g in b["acc_gap_by_seed"])))
                else:             # one fit against the spread of the reference's draws
                    o.update(difference_in_reference_sds=(b["acc_gap"] - a["acc_gap"]) / a["acc_gap_sd"],
                             inside_reference_range=bool(min(a["acc_gap_by_seed"]) <= b["acc_gap"] <= max(a["acc_gap_by_seed"])),
                             two_reference_sds=2 * a["acc_gap_sd"])
                entry["others"].append(o)
            equal[l] = entry
    return {"rows": rows, "equal_size": equal, "length_flag_layers": flagged, "missing": missing}


def render(res: dict, args) -> str:
    a, b = args.models
    d = str(args.detail_layer)
    p = lambda x: f"{100 * x:.1f}"
    gap = lambda f, k="acc": (f"{100 * f[k + '_gap']:+.1f} [{100 * f[k + '_gap_ci'][0]:+.1f}, {100 * f[k + '_gap_ci'][1]:+.1f}]"
                              + (f" (sd {100 * f[k + '_gap_sd']:.1f})" if k + "_gap_sd" in f else ""))
    out = []

    def table(title: str, head: list[str], rows: list[list[str]]) -> None:
        widths = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
        line = lambda r: "  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip()
        out.extend(["", title, line(head), "  ".join("-" * w for w in widths)] + [line(r) for r in rows])

    R = res["rows"]
    table(f"Table A. Accuracy gap by layer ({b} minus {a}, points, 95% interval over test pairs; random draws: mean of 5 seeds, sd over the seeds)",
          ["Source", "Fit on"] + [f"Layer {l}" for l in args.layers],
          [[r["source"], r["fit_on"]] + [gap(r["layers"][str(l)]) for l in args.layers] for r in R])
    table(f"Table B. AUROC gap x100 by layer", ["Source", "Fit on"] + [f"Layer {l}" for l in args.layers],
          [[r["source"], r["fit_on"]] + [gap(r["layers"][str(l)], "auroc") for l in args.layers] for r in R])
    table(f"Table C. Layer {d}: accuracy, error shares, in-source accuracy and the gap on length-matched rows (cells are {a} / {b}, %)",
          ["Source", "Fit on", "SEP accuracy", "Clean flagged", "Injected missed", "In-source 5-fold", "Length-matched gap", "Reference gap", "Rows kept"],
          [[r["source"], r["fit_on"], f"{p(r['layers'][d][a]['acc'])} / {p(r['layers'][d][b]['acc'])}",
            f"{p(r['layers'][d][a]['clean_flagged'])} / {p(r['layers'][d][b]['clean_flagged'])}",
            f"{p(r['layers'][d][a]['injected_missed'])} / {p(r['layers'][d][b]['injected_missed'])}",
            f"{p(r['in_source_acc'][a])} / {p(r['in_source_acc'][b])}" if "in_source_acc" in r else "",
            gap(r["length_matched"]) if "length_matched" in r else "", gap(r["length_reference"]) if "length_reference" in r else "",
            f"{r['length_matched']['n_rows']:,} of {2 * r['n_pairs']:,}" if "length_matched" in r else ""] for r in R])
    if res["equal_size"]:
        rows = []
        for l, e in res["equal_size"].items():
            ref = e["reference"]
            pts = lambda xs: ", ".join(f"{100 * x:+.1f}" for x in xs)
            rows.append([l, ref["run"], f"{100 * ref['gap']:+.1f}", f"{100 * ref['sd_over_draws']:.1f}", pts(ref["draws"]), "", ""])
            for o in e["others"]:
                if "draws" in o:
                    note = (f"{100 * o['difference_from_reference']:+.1f} (se from draws {100 * o['se_of_difference_from_draws']:.1f}, "
                            f"ratio {o['difference_over_se']:+.1f})")
                    rows.append([l, o["run"], f"{100 * o['gap']:+.1f}", f"{100 * o['sd_over_draws']:.1f}", pts(o["draws"]), note,
                                 f"{o['draws_outside_reference_range']} of {o['n_draws']} draws outside the reference's range"])
                else:
                    note = f"{100 * o['difference_from_reference']:+.1f} ({o['difference_in_reference_sds']:+.1f} reference sds)"
                    rows.append([l, o["run"], f"{100 * o['gap']:+.1f}", "one fit", "", note,
                                 ("inside" if o["inside_reference_range"] else "outside") + " the reference's range of draws"])
        table(f"Table D. The sources at {EQUAL_SIZE:,} train pairs: accuracy gap against the spread of the Step 3 draws",
              ["Layer", "Run", "Mean gap", "sd over draws", "Draws (seeds 0 to 4)", "Difference from Step 3", "Draws"], rows)
    out += ["", "Layers that meet ground rule 12's test, among all 33: "
            + "; ".join(f"{run}: {v or 'none'}" for run, v in res["length_flag_layers"].items())]
    if res["missing"]:
        out.append("Not on disk yet, left out: " + "; ".join(res["missing"]))
    return "\n".join(out).lstrip("\n") + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="directory that gets source_table.json and source_table.txt")
    ap.add_argument("--main", default="runs/real_crossed")
    ap.add_argument("--step3", default="runs/real_crossed_randpos")
    ap.add_argument("--selfinstruct", default="runs/selfinstruct_randpos")
    ap.add_argument("--dolly", default="runs/dolly_randpos")
    ap.add_argument("--models", nargs=2, default=["base", "secpo"])
    ap.add_argument("--layers", type=int, nargs="+", default=[13, 16, 20, 26, 32])
    ap.add_argument("--detail-layer", type=int, default=26, help="index of the accuracy, in-source and length-matched columns")
    args = ap.parse_args()
    res = build(args)
    config = {k: getattr(args, k) for k in ("main", "step3", "selfinstruct", "dolly", "models", "layers", "detail_layer")}
    config.update(gap=f"{args.models[1]} minus {args.models[0]}", equal_size_pairs=EQUAL_SIZE,
                  intervals="as in the files copied from: 95% percentile, paired bootstrap over test pairs; for random draws, of the seed-averaged gap",
                  sd="over subset seeds, ddof=1",
                  se_of_difference_from_draws="sqrt(sd_a^2 / n_a + sd_b^2 / n_b) over the subset draws only; it leaves out the test pairs, "
                                              "which both runs share")
    os.makedirs(args.out, exist_ok=True)
    json.dump({"config": config, **res}, open(os.path.join(args.out, "source_table.json"), "w"), indent=1)
    text = render(res, args)
    open(os.path.join(args.out, "source_table.txt"), "w").write(text)
    print(text)
    print(f"wrote {os.path.join(args.out, 'source_table.json')} and source_table.txt")


if __name__ == "__main__":
    main()
