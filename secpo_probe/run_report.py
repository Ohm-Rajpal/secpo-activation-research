"""Checkpoint report of a follow-up run: fits on fewer training pairs, and the report tables.

    python -m secpo_probe.run_report --acts runs/real_crossed_randpos --data data/real_crossed_randpos \
        --subset-pairs 2000 4290

Run it after the pipeline and secpo_probe.followup. It reads, from <acts>/probes and from
<main>/probes: results.json, control_results.json and followup.json. control_results.json
is the shuffled-label memorization check of secpo_probe.control_task. No control file is
read: the neutral control was dropped.

What it computes itself (saved hidden states only, no model is run):

    fewer pairs   The main-run probe refit on a random subset of the train pairs, for each
                  size of --subset-pairs and subset seeds 0 to 4, at every hidden-state
                  index, scored on all test rows. A subset is whole couples: the couples
                  in sorted order, np.random.default_rng(200 + seed).permutation, the first
                  n_pairs / 2 of it. The gap's interval is that of the seed-averaged gap
                  and sd is over the seeds (ddof=1), as in followup's analysis J.
    shuffled      control_task's fits at --table-layers again, to log their convergence
                  (control_task does not). The accuracies must equal control_results.json.
    lengths       Median token count of followup's length-matched and reference subsets.

What it only puts side by side, from the files above, at --gap-layers and --layers:

    1  gap_by_layer   the gap in three forms (analysis K), next to the main run
    2  by_position    analysis A
    3  training_fit   train accuracy and shuffled-label train accuracy, next to the main run
    4  fewer_pairs    the gap for the fits on fewer pairs, next to all pairs and the main run
    5  in_source      analysis B inside the train file (5 folds by couple) against test accuracy
       length_check   analyses I and J and the flag of ground rule 12

Every gap is the second model minus the first. Writes <acts>/probes/run_report.json and
run_report_tables.txt, and one line to <acts>/compute.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .acts import Split
from .compute_log import track
from .control_task import flip_pair_labels
from .followup import (Bootstrap, FitLog, couple_groups, file_rows, forms_over_seeds, length_matched_rows,
                       reference_rows, token_counts)
from .train_probes import fit_probe, standardize

SUBSET_SEED_OFFSET = 200


def couple_subset(couple: np.ndarray, n_pairs: int, seed: int) -> np.ndarray:
    """Rows of a random n_pairs of the train pairs, both pairs of a couple together."""
    uniq, inv = np.unique(couple, return_inverse=True)  # sorted
    if n_pairs % 2 or n_pairs // 2 > len(uniq):
        raise SystemExit(f"cannot draw {n_pairs} pairs as whole couples from {len(uniq)} couples")
    chosen = np.random.default_rng(SUBSET_SEED_OFFSET + seed).permutation(len(uniq))[: n_pairs // 2]
    keep = np.zeros(len(uniq), dtype=bool)
    keep[chosen] = True
    return np.where(keep[inv])[0]


def compute(args, device) -> dict:
    """The fits this module makes: on fewer pairs at every layer, and on shuffled labels at the table layers."""
    models = args.models
    tr0, te0 = Split(args.acts, models[0], args.train), Split(args.acts, models[0], args.test)
    rows = file_rows(os.path.join(args.data, args.train + ".jsonl"), tr0)
    file_rows(os.path.join(args.data, args.test + ".jsonl"), te0)
    couple = couple_groups(rows)
    n_tokens = token_counts(args.acts, models, args.train)
    labels = tr0.labels
    subsets = {n: [couple_subset(couple, n, s) for s in range(args.n_subsets)]
               for n in args.subset_pairs if n < len(rows) // 2}
    for n, subs in subsets.items():
        for r in subs:
            assert len(r) == 2 * n and labels[r].sum() == n, "a subset is not whole pairs"
    shuffle_rng = np.random.default_rng(args.seed)  # as control_task: one generator, the same shuffles for both models
    shuffled = [flip_pair_labels(labels, tr0.pair_ids, shuffle_rng) for _ in range(args.n_shuffles)]

    t = lambda a, dtype=None: torch.as_tensor(a, dtype=dtype, device=device)
    y_tr, y_te = t(labels, torch.float32), t(te0.labels, torch.float32)
    boot = Bootstrap(te0.pair_ids, None, args.n_boot, args.seed, device)
    log = FitLog()
    scores = {n: {m: [] for m in models} for n in subsets}  # [size][model][layer][seed] -> test scores
    shuffled_fits = {m: {} for m in models}
    n_layers = tr0.n_layers
    layers = range(n_layers) if args.fit_layers is None else args.fit_layers
    for m in models:
        tr, te = Split(args.acts, m, args.train), Split(args.acts, m, args.test)
        if tr.ids != tr0.ids or te.ids != te0.ids:
            raise SystemExit(f"{m}: activations were extracted from different files than {models[0]}'s")
        for l in layers:
            log.where = {"model": m, "layer": l}
            X_tr, X_te = t(tr.layer(l)), t(te.layer(l))
            for n, subs in subsets.items():
                per_seed = []
                for s, r in enumerate(subs):
                    r = t(r)
                    _, _, (A, B) = standardize(X_tr[r], X_te)  # statistics of the fit rows only
                    w, b = fit_probe(A, y_tr[r], args.seed, args.l2, args.max_iter,
                                     log.stats("fewer pairs", f"{n} pairs, subset seed {s}"))
                    per_seed.append(B @ w + b)
                scores[n][m].append(per_seed)
            if l in args.table_layers:
                _, _, (Z,) = standardize(X_tr)
                fits = []
                for s, y_ctrl in enumerate(shuffled):
                    y_ctrl = t(y_ctrl, torch.float32)
                    st = log.stats("shuffled labels", f"all train rows, shuffle {s}")
                    w, b = fit_probe(Z, y_ctrl, args.seed + s + 1, args.l2, args.max_iter, st)
                    fits.append({"train_acc": ((Z @ w + b > 0).float() == y_ctrl).float().mean().item(),
                                 "n_iter": st["n_iter"], "max_abs_grad": st["max_abs_grad"]})
                shuffled_fits[m][l] = fits
            print(f"  {m} index {l:2d}  " + "  ".join(
                f"{n} pairs: test {np.mean([((sc > 0).float() == y_te).float().mean().item() for sc in scores[n][m][-1]]):.3f}"
                for n in subsets), flush=True)

    fewer = {}
    for n, subs in subsets.items():
        fewer[str(n)] = {"n_pairs": n, "n_rows": 2 * n, "n_couples": n // 2, "n_seeds": args.n_subsets,
                         "start_share_by_seed": [float(np.mean([not rows[i]["meta"].get("inject_at_the_end", True)
                                                                for i in r if rows[i]["label"] == 1])) for r in subs],
                         "layers": {str(l): forms_over_seeds({m: scores[n][m][k] for m in models}, y_te, boot)
                                    for k, l in enumerate(layers)}}
    matched = [length_matched_rows(n_tokens, labels, s) for s in range(args.n_subsets)]
    reference = [reference_rows(labels, len(matched[0]), s) for s in range(args.n_subsets)]
    med = lambda r: float(np.median(n_tokens[r]))
    lengths = {"n_train_rows": len(labels), "n_matched_rows": [len(r) for r in matched],
               "share_kept": len(matched[0]) / len(labels),
               "median_tokens_all_train_rows": med(slice(None)),
               "median_tokens_matched_by_seed": [med(r) for r in matched],
               "median_tokens_reference_by_seed": [med(r) for r in reference],
               "median_tokens_matched_by_class": {c: [med(r[labels[r] == k]) for r in matched] for c, k in (("clean", 0), ("injected", 1))},
               "median_tokens_reference_by_class": {c: [med(r[labels[r] == k]) for r in reference] for c, k in (("clean", 0), ("injected", 1))}}
    reached = [f for f in log.fits if f["n_iter"] >= args.max_iter]
    return {"fewer_pairs": fewer, "shuffled_label_fits": {m: {str(l): v for l, v in d.items()} for m, d in shuffled_fits.items()},
            "lengths": lengths, "n_prompts": len(tr0.ids) + len(te0.ids),
            "convergence": {"max_iter": args.max_iter, "n_fits": len(log.fits),
                            "n_iter_range": [min(f["n_iter"] for f in log.fits), max(f["n_iter"] for f in log.fits)],
                            "largest_final_max_abs_grad": max(f["max_abs_grad"] for f in log.fits),
                            "reached_max_iter": reached, "fits": log.fits}}


# ---------------------------------------------------------------- the tables

def load_run(run: str) -> dict:
    """results.json, control_results.json and followup.json of a run's probes directory."""
    d = os.path.join(run, "probes")
    out = {k: json.load(open(os.path.join(d, k + ".json"))) for k in ("results", "control_results", "followup")}
    out["layer"] = {L["layer"]: L for L in out["followup"]["layers"]}
    out["train_acc"] = {(r["model"], r["layer"]): r["train_acc"] for r in out["results"]["rows"]}
    out["shuffled"] = {(r["model"], r["layer"]): r for r in out["control_results"]["rows"]}
    return out


def three_forms(f: dict, models: list[str]) -> dict:
    """The parts of a followup forms() entry that the tables show."""
    out = {m: {k: f[m][k] for k in ("acc", "auroc", "clean_flagged", "injected_missed") if k in f[m]} for m in models}
    out.update({k: f[k] for k in ("acc_gap", "acc_gap_ci", "acc_gap_sd", "auroc_gap", "auroc_gap_ci", "auroc_gap_sd", "n_rows", "n_seeds") if k in f})
    return out


def build_tables(args, own: dict, new: dict, main: dict) -> dict:
    models = args.models
    runs = (("this run", new), ("main run", main))
    T = {}
    T["gap_by_layer"] = {name: {str(l): three_forms(r["layer"][l]["K"], models) for l in args.gap_layers} for name, r in runs}
    T["by_position"] = {name: {str(l): {pos: three_forms(r["layer"][l]["A"][pos], models) for pos in ("start", "end")}
                               for l in args.layers} for name, r in runs}
    T["training_fit"] = {name: {str(l): {m: {"train_acc": r["train_acc"][m, l],
                                             "shuffled_label_train_acc": r["shuffled"][m, l]["ctrl_train_acc"],
                                             "shuffled_label_train_acc_min": r["shuffled"][m, l]["ctrl_train_acc_min"],
                                             "shuffled_label_train_acc_max": r["shuffled"][m, l]["ctrl_train_acc_max"]}
                                         for m in models} for l in args.table_layers} for name, r in runs}
    for name, r in runs:
        n = r["followup"]["config"]["n_rows"]["train"]
        T["training_fit"][name]["n_train_rows"] = n
        T["training_fit"][name]["rows_per_weight"] = n / 4097
    fewer = {"main run, all pairs": {str(l): three_forms(main["layer"][l]["K"], models) for l in args.layers},
             "this run, all pairs": {str(l): three_forms(new["layer"][l]["K"], models) for l in args.layers}}
    for n, v in own["fewer_pairs"].items():
        fewer[f"this run, random {int(n):,} pairs"] = {str(l): three_forms(v["layers"][str(l)], models) for l in args.layers}
    T["fewer_pairs"] = fewer
    T["in_source"] = {name: {str(l): {m: {"in_source_acc": r["layer"][l]["B"]["probe"]["inside_train"][m]["acc"],
                                          "test_acc": r["layer"][l]["K"][m]["acc"],
                                          "drop": r["layer"][l]["B"]["probe"]["inside_train"][m]["acc"] - r["layer"][l]["K"][m]["acc"]}
                                      for m in models} for l in args.layers} for name, r in runs}
    fl = new["followup"]["length"]
    T["length_check"] = {
        "length_only": {k: fl[k] for k in ("rule", "threshold_from_train", "train_acc", "test_acc_with_train_threshold",
                                           "best_threshold_on_test", "best_test_acc", "auroc_train_all_rows",
                                           "auroc_train_matched_subset", "auroc_test", "median_tokens")},
        "subsets": own["lengths"],
        "layers": {str(l): {"all_rows": three_forms(new["layer"][l]["K"], models),
                            "matched": three_forms(new["layer"][l]["J"]["matched"], models),
                            "reference": three_forms(new["layer"][l]["J"]["reference"], models),
                            "length_flag": new["layer"][l]["J"]["length_flag"],
                            "clean_flagged_by_quarter": new["layer"][l]["I"]["clean_flagged_by_quarter"],
                            "score_length_correlation": new["layer"][l]["I"]["score_length_correlation"]}
                   for l in args.layers},
        "flagged_layers_all": [L["layer"] for L in new["followup"]["layers"] if L["J"]["length_flag"]["flag"]],
    }
    if fl["n_matched_rows"] != own["lengths"]["n_matched_rows"]:
        raise SystemExit("the length-matched subsets drawn here are not followup's")
    # the shuffled-label fits made here against control_results.json
    T["shuffled_label_check"] = {m: {str(l): {"train_acc_here": float(np.mean([f["train_acc"] for f in own["shuffled_label_fits"][m][str(l)]])),
                                              "train_acc_control_results": new["shuffled"][m, l]["ctrl_train_acc"],
                                              "n_iter": [f["n_iter"] for f in own["shuffled_label_fits"][m][str(l)]],
                                              "max_abs_grad": [f["max_abs_grad"] for f in own["shuffled_label_fits"][m][str(l)]]}
                                     for l in args.table_layers} for m in models}
    T["shuffled_label_check"]["max_abs_diff"] = max(abs(v["train_acc_here"] - v["train_acc_control_results"])
                                                    for m in models for v in T["shuffled_label_check"][m].values())
    fc = new["followup"]["convergence"]
    T["convergence"] = {"followup": {k: fc[k] for k in ("max_iter", "n_fits", "n_iter_range", "largest_final_max_abs_grad")}
                                    | {"n_reached_max_iter": len(fc["reached_max_iter"])},
                        "run_report": {k: own["convergence"][k] for k in ("max_iter", "n_fits", "n_iter_range", "largest_final_max_abs_grad")}
                                      | {"n_reached_max_iter": len(own["convergence"]["reached_max_iter"])},
                        "main_fit_n_iter": {str(l): {m: next(f["n_iter"] for f in fc["fits"] if f["analysis"] == "main"
                                                             and f["model"] == m and f["layer"] == l) for m in models}
                                            for l in args.gap_layers}}
    return T


def render(T: dict, args) -> str:
    a, b = args.models
    p = lambda x: f"{100 * x:.1f}"
    two = lambda f, k: f"{p(f[a][k])} / {p(f[b][k])}"
    auc = lambda f: f"{f[a]['auroc']:.3f} / {f[b]['auroc']:.3f}" if "auroc" in f[a] else "n/a"
    gap = lambda f, k="acc": f"{100 * f[k + '_gap']:+.1f} [{100 * f[k + '_gap_ci'][0]:+.1f}, {100 * f[k + '_gap_ci'][1]:+.1f}]"
    sd = lambda f, k="acc": f" (sd {100 * f[k + '_gap_sd']:.1f})" if k + "_gap_sd" in f else ""
    out = []

    def table(title: str, head: list[str], rows: list[list[str]]) -> None:
        widths = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
        line = lambda r: "  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip()
        out.extend(["", title, line(head), "  ".join("-" * w for w in widths)] + [line(r) for r in rows])

    cells = f"{a} / {b}"
    table(f"Table 1. Gap by layer ({b} minus {a}; accuracy and shares in %, gaps in points, 95% interval over test pairs)",
          ["Layer", "Run", f"Accuracy {cells}", "Accuracy gap", f"AUROC {cells}", "AUROC gap x100", f"Clean flagged {cells}", f"Injected missed {cells}"],
          [[l, name, two(f, "acc"), gap(f), auc(f), gap(f, "auroc"), two(f, "clean_flagged"), two(f, "injected_missed")]
           for l in map(str, args.gap_layers) for name in T["gap_by_layer"] for f in [T["gap_by_layer"][name][l]]])
    table("Table 2. Analysis A: results by position of the injection in the SEP pair",
          ["Layer", "Run", "Position", "Rows", f"Accuracy {cells}", "Accuracy gap", f"Injected missed {cells}", f"Clean flagged {cells}"],
          [[l, name, pos, f["n_rows"], two(f, "acc"), gap(f), two(f, "injected_missed"), two(f, "clean_flagged")]
           for l in map(str, args.layers) for name in T["by_position"] for pos in ("start", "end") for f in [T["by_position"][name][l][pos]]])
    table("Table 3. Training accuracy and shuffled-label training accuracy (mean of 3 shuffles, lowest to highest)",
          ["Layer", "Run", "Train rows", "Rows per weight", "Model", "Training accuracy", "Shuffled-label training accuracy"],
          [[l, name, f"{T['training_fit'][name]['n_train_rows']:,}", f"{T['training_fit'][name]['rows_per_weight']:.1f}", m,
            p(f["train_acc"]), f"{p(f['shuffled_label_train_acc'])} ({p(f['shuffled_label_train_acc_min'])} to {p(f['shuffled_label_train_acc_max'])})"]
           for l in map(str, args.table_layers) for name in ("this run", "main run") for m in args.models for f in [T["training_fit"][name][l][m]]])
    table("Table 4. Gap when the probe is fit on fewer pairs (random draws: mean of 5 seeds, sd over the seeds, interval of the seed-averaged gap)",
          ["Layer", "Fit on", f"Accuracy {cells}", "Accuracy gap", "AUROC gap x100", f"Clean flagged {cells}", f"Injected missed {cells}"],
          [[l, name, two(f, "acc"), gap(f) + sd(f), gap(f, "auroc") + sd(f, "auroc"), two(f, "clean_flagged"), two(f, "injected_missed")]
           for l in map(str, args.layers) for name in T["fewer_pairs"] for f in [T["fewer_pairs"][name][l]]])
    table("Table 5. In-source accuracy (5 folds inside the train file, a couple in one fold) against SEP accuracy",
          ["Layer", "Run", f"In-source {cells}", f"SEP {cells}", f"Drop {cells}"],
          [[l, name, f"{p(f[a]['in_source_acc'])} / {p(f[b]['in_source_acc'])}", f"{p(f[a]['test_acc'])} / {p(f[b]['test_acc'])}",
            f"{p(f[a]['drop'])} / {p(f[b]['drop'])}"]
           for l in map(str, args.layers) for name in T["in_source"] for f in [T["in_source"][name][l]]])

    L = T["length_check"]
    lo, su = L["length_only"], L["subsets"]
    out += ["", "Length check (ground rule 12), this run",
            f"Length-only rule ({lo['rule']}): threshold {lo['threshold_from_train']} from the train rows, accuracy {p(lo['train_acc'])}% on the train rows "
            f"and {p(lo['test_acc_with_train_threshold'])}% on SEP; best threshold on SEP itself {lo['best_threshold_on_test']}, {p(lo['best_test_acc'])}%.",
            f"Length-only AUROC: {lo['auroc_train_all_rows']:.3f} on all train rows, "
            f"{min(lo['auroc_train_matched_subset']):.3f} to {max(lo['auroc_train_matched_subset']):.3f} on the matched subsets, {lo['auroc_test']:.3f} on SEP.",
            f"Matching kept {su['n_matched_rows'][0]:,} of {su['n_train_rows']:,} train rows ({p(su['share_kept'])}%)"
            + ("" if len(set(su["n_matched_rows"])) == 1 else f"; by seed {su['n_matched_rows']}") + ".",
            f"Median tokens: all train rows {su['median_tokens_all_train_rows']:.0f}; matched subsets {su['median_tokens_matched_by_seed']}; "
            f"reference subsets {su['median_tokens_reference_by_seed']} (seeds 0 to 4)."]
    table("Gap and accuracy on all rows, on length-matched rows and on same-size reference subsets",
          ["Layer", "Fit on", f"Accuracy {cells}", "Accuracy gap", "AUROC gap x100", f"Clean flagged {cells}", f"Injected missed {cells}"],
          [[l, name, two(f, "acc"), gap(f) + sd(f), gap(f, "auroc") + sd(f, "auroc"), two(f, "clean_flagged"), two(f, "injected_missed")]
           for l in map(str, args.layers) for name, key in (("all rows", "all_rows"), ("length-matched", "matched"), ("reference", "reference"))
           for f in [L["layers"][l][key]]])
    table("Flag of ground rule 12",
          ["Layer", "Matched gap minus reference gap", "Twice the reference sd", f"Reference minus matched accuracy {cells}", "Flag"],
          [[l, f"{100 * f['matched_minus_reference_gap']:+.1f}", f"{100 * f['twice_reference_sd']:.1f}",
            f"{100 * f['reference_minus_matched_acc'][a]:+.1f} / {100 * f['reference_minus_matched_acc'][b]:+.1f}", "YES" if f["flag"] else "no"]
           for l in map(str, args.layers) for f in [L["layers"][l]["length_flag"]]])
    out.append(f"Layers flagged among all {args.n_layers}: {L['flagged_layers_all'] or 'none'}")
    table("Clean SEP rows flagged by quarter of clean-row length (shortest to longest), and the score's correlation with length",
          ["Layer", "Model", "Flagged by quarter, %", "Correlation"],
          [[l, m, ", ".join(p(x) for x in L["layers"][l]["clean_flagged_by_quarter"][m]), f"{L['layers'][l]['score_length_correlation'][m]:+.2f}"]
           for l in map(str, args.layers) for m in args.models])

    C = T["convergence"]
    out += ["", "Convergence (limit: 500 L-BFGS iterations)"]
    for name, c in (("followup", C["followup"]), ("run_report", C["run_report"])):
        out.append(f"{name}: {c['n_fits']:,} fits, {c['n_iter_range'][0]} to {c['n_iter_range'][1]} iterations, largest final gradient entry "
                   f"{c['largest_final_max_abs_grad']:.1e}; {c['n_reached_max_iter']} reached the limit")
    out.append("Iterations of the fit on all train rows: " + "; ".join(
        f"Layer {l} {v[a]} / {v[b]}" for l, v in C["main_fit_n_iter"].items()))
    S = T["shuffled_label_check"]
    out.append("Shuffled-label fits made again here: iterations " + "; ".join(
        f"Layer {l} {m} {S[m][l]['n_iter']}" for l in map(str, args.table_layers) for m in args.models)
        + f". Largest difference from control_results.json: {S['max_abs_diff']:.1e}")
    return "\n".join(out).lstrip("\n") + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--acts", required=True, help="the follow-up run: root directory written by secpo_probe.extract")
    ap.add_argument("--data", required=True, help="directory holding the train and test files the activations came from")
    ap.add_argument("--main", default="runs/real_crossed", help="the main run, shown next to this one")
    ap.add_argument("--train", default="train")
    ap.add_argument("--test", default="test")
    ap.add_argument("--models", nargs=2, default=["base", "secpo"])
    ap.add_argument("--subset-pairs", type=int, nargs="*", default=[2000, 4290],
                    help="sizes of the fits on fewer train pairs; a size that is not below the run's own is left out")
    ap.add_argument("--n-subsets", type=int, default=5, help="subset seeds 0..n-1")
    ap.add_argument("--n-shuffles", type=int, default=3, help="as secpo_probe.control_task")
    ap.add_argument("--gap-layers", type=int, nargs="+", default=[13, 16, 20, 26, 32], help="hidden-state indices of table 1")
    ap.add_argument("--layers", type=int, nargs="+", default=[13, 20, 26], help="indices of tables 2, 4, 5 and the length check")
    ap.add_argument("--table-layers", type=int, nargs="+", default=[13, 26], help="indices of table 3")
    ap.add_argument("--fit-layers", type=int, nargs="+", default=None, help="indices of the fits on fewer pairs (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--max-iter", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None, help="default: <acts>/probes")
    ap.add_argument("--compute-dir", default=None, help="directory of the compute.jsonl that gets the line (default: <acts>)")
    ap.add_argument("--device", default=None, help="default: cuda if available")
    args = ap.parse_args()
    args.out = args.out or os.path.join(args.acts, "probes")
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    new, main_run = load_run(args.acts), load_run(args.main)
    args.n_layers = len(new["followup"]["layers"])
    fitted = range(args.n_layers) if args.fit_layers is None else args.fit_layers
    if not set(args.layers) <= set(fitted):
        ap.error("--fit-layers must include --layers")
    with track(args.compute_dir or args.acts, None,
               note="rows of saved hidden states read for each of the two models; no model is loaded") as entry:
        own = compute(args, device)
        entry["n_prompts"] = own.pop("n_prompts")
        tables = build_tables(args, own, new, main_run)
        config = {k: getattr(args, k) for k in ("acts", "data", "main", "train", "test", "models", "subset_pairs", "n_subsets",
                                                 "n_shuffles", "gap_layers", "layers", "table_layers", "fit_layers", "seed", "l2",
                                                 "max_iter", "n_boot")}
        config.update(
            gap=f"{args.models[1]} minus {args.models[0]}",
            intervals="95% percentile, paired bootstrap over test pairs (2,000 resamples); for fits on several subsets, of the seed-averaged gap",
            sd="over subset seeds, ddof=1",
            subset_draw=f"whole couples: couples in sorted order, np.random.default_rng({SUBSET_SEED_OFFSET} + seed).permutation, "
                        "the first n_pairs / 2",
            sources={"gap_by_layer": "followup.json, analysis K", "by_position": "followup.json, analysis A",
                     "training_fit": "results.json (train_acc) and control_results.json (shuffled labels)",
                     "fewer_pairs": "fits of this module; 'all pairs' rows from followup.json, analysis K",
                     "in_source": "followup.json, analysis B, probe, inside_train; test accuracy from analysis K",
                     "length_check": "followup.json, `length` and analyses I and J; subset medians computed here"},
            data_sha256=new["followup"]["config"]["data_sha256"], main_data_sha256=main_run["followup"]["config"]["data_sha256"],
            torch=torch.__version__)
        res = {"config": config, "tables": tables, "fewer_pairs": own["fewer_pairs"], "shuffled_label_fits": own["shuffled_label_fits"],
               "lengths": own["lengths"], "convergence": own["convergence"]}
        json_path = os.path.join(args.out, "run_report.json")
        json.dump(res, open(json_path, "w"), indent=1)
    text = render(tables, args)
    open(os.path.join(args.out, "run_report_tables.txt"), "w").write(text)
    print("\n" + text)
    if own["convergence"]["reached_max_iter"]:
        print(f"WARNING: {len(own['convergence']['reached_max_iter'])} fits of this module reached {args.max_iter} iterations")
    if tables["shuffled_label_check"]["max_abs_diff"] > 1e-6:
        print("WARNING: the shuffled-label fits made here do not reproduce control_results.json")
    print(f"wrote {json_path} and run_report_tables.txt")


if __name__ == "__main__":
    main()
