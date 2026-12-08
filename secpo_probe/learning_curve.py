"""Learning curve of the Base-SecPO gap: the probe fit on random subsets of the train pairs.

    python -m secpo_probe.learning_curve --acts runs/real_crossed_randpos --data data/real_crossed_randpos

Saved hidden states only; no model is run. For each size of --sizes and subset seeds 0 to
--n-subsets - 1 the main-run probe is refit on a random subset of the train pairs and scored
on all test rows, at the hidden-state indices of --layers. The subsets are those of
secpo_probe.run_report: whole couples, the couples in sorted order,
np.random.default_rng(200 + seed).permutation, the first n_pairs / 2 of it. So the pairs of a
seed at one size are among the pairs of the same seed at every larger size. The fit on all
train pairs is made again as the last point (one fit, no draw).

Per size and layer: the mean gap (second model minus first), its sd over the draws (ddof=1),
the 95% interval of the seed-averaged gap from the paired bootstrap over test pairs, each
model's accuracy, the AUROC gap, and each model's share of clean test rows flagged and of
injected test rows missed.

Checks written to the json: the fit on all pairs against followup.json (analysis K), and any
size that run_report.json already holds against it.

Writes <acts>/probes/learning_curve.json and learning_curve_tables.txt, and one line to
<acts>/compute.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import torch

from .acts import Split
from .compute_log import track
from .followup import Bootstrap, FitLog, couple_groups, file_rows, forms, forms_over_seeds
from .run_report import SUBSET_SEED_OFFSET, couple_subset
from .train_probes import fit_probe, standardize


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compute(args, device) -> dict:
    models = args.models
    tr0, te0 = Split(args.acts, models[0], args.train), Split(args.acts, models[0], args.test)
    rows = file_rows(os.path.join(args.data, args.train + ".jsonl"), tr0)
    file_rows(os.path.join(args.data, args.test + ".jsonl"), te0)
    couple = couple_groups(rows)
    labels = tr0.labels
    n_all = len(rows) // 2
    sizes = sorted(args.sizes)
    if sizes[-1] >= n_all:
        raise SystemExit(f"--sizes must be below the run's own {n_all} pairs; the fit on all pairs is made anyway")
    subsets = {n: [couple_subset(couple, n, s) for s in range(args.n_subsets)] for n in sizes}
    for n, subs in subsets.items():
        for r in subs:
            assert len(r) == 2 * n and labels[r].sum() == n, "a subset is not whole pairs"
    for s in range(args.n_subsets):  # nested: a seed's smaller subset lies inside its larger ones
        for small, large in zip(sizes, sizes[1:]):
            assert set(subsets[small][s]) <= set(subsets[large][s]), "the subsets of a seed are not nested"

    t = lambda a, dtype=None: torch.as_tensor(a, dtype=dtype, device=device)
    y_tr, y_te = t(labels, torch.float32), t(te0.labels, torch.float32)
    boot = Bootstrap(te0.pair_ids, None, args.n_boot, args.seed, device)
    log = FitLog()
    scores = {n: {m: {} for m in models} for n in sizes}  # [size][model][layer] -> test scores per seed
    full = {m: {} for m in models}                        # [model][layer] -> test scores of the fit on all pairs
    for m in models:
        tr, te = Split(args.acts, m, args.train), Split(args.acts, m, args.test)
        if tr.ids != tr0.ids or te.ids != te0.ids:
            raise SystemExit(f"{m}: activations were extracted from different files than {models[0]}'s")
        for l in args.layers:
            log.where = {"model": m, "layer": l}
            X_tr, X_te = t(tr.layer(l)), t(te.layer(l))
            for n, subs in subsets.items():
                per_seed = []
                for s, r in enumerate(subs):
                    r = t(r)
                    _, _, (A, B) = standardize(X_tr[r], X_te)  # statistics of the fit rows only
                    w, b = fit_probe(A, y_tr[r], args.seed, args.l2, args.max_iter,
                                     log.stats("learning curve", f"{n} pairs, subset seed {s}"))
                    per_seed.append(B @ w + b)
                scores[n][m][l] = per_seed
            _, _, (A, B) = standardize(X_tr, X_te)
            w, b = fit_probe(A, y_tr, args.seed, args.l2, args.max_iter, log.stats("learning curve", "all train rows"))
            full[m][l] = B @ w + b
            acc = lambda sc: ((sc > 0).float() == y_te).float().mean().item()
            print(f"  {m} index {l:2d}  " + "  ".join(f"{n}: {np.mean([acc(sc) for sc in scores[n][m][l]]):.3f}" for n in sizes)
                  + f"  all {n_all}: {acc(full[m][l]):.3f}", flush=True)

    start_share = lambda r: float(np.mean([not rows[i]["meta"].get("inject_at_the_end", True) for i in r if rows[i]["label"] == 1]))
    out_sizes = {}
    for n, subs in subsets.items():
        out_sizes[str(n)] = {"n_pairs": n, "n_rows": 2 * n, "n_couples": n // 2, "n_draws": args.n_subsets,
                             "rows_per_weight": 2 * n / 4097, "start_share_by_seed": [start_share(r) for r in subs],
                             "layers": {str(l): forms_over_seeds({m: scores[n][m][l] for m in models}, y_te, boot) for l in args.layers}}
    out_sizes[str(n_all)] = {"n_pairs": n_all, "n_rows": 2 * n_all, "n_couples": n_all // 2, "n_draws": 1, "all_pairs": True,
                             "rows_per_weight": 2 * n_all / 4097, "start_share_by_seed": [start_share(range(len(rows)))],
                             "layers": {str(l): forms({m: full[m][l] for m in models}, y_te, boot, scores=True) for l in args.layers}}
    reached = [f for f in log.fits if f["n_iter"] >= args.max_iter]
    return {"sizes": out_sizes, "n_prompts": len(tr0.ids) + len(te0.ids), "n_all": n_all,
            "convergence": {"max_iter": args.max_iter, "n_fits": len(log.fits),
                            "n_iter_range": [min(f["n_iter"] for f in log.fits), max(f["n_iter"] for f in log.fits)],
                            "largest_final_max_abs_grad": max(f["max_abs_grad"] for f in log.fits),
                            "reached_max_iter": reached, "fits": log.fits}}


def leaf_diff(a, b) -> float:
    """Largest absolute difference between the numbers of two nested structures with the same keys in `a`."""
    if isinstance(a, dict):
        return max([leaf_diff(v, b[k]) for k, v in a.items() if k in b] or [0.0])
    if isinstance(a, list):
        return max([leaf_diff(x, y) for x, y in zip(a, b)] or [0.0])
    return abs(a - b) if isinstance(a, (int, float)) and not isinstance(a, bool) else 0.0


def checks(args, own: dict) -> dict:
    """The fit on all pairs against followup.json, and the sizes run_report.json already has."""
    d = os.path.join(args.acts, "probes")
    out = {}
    fu = {L["layer"]: L for L in json.load(open(os.path.join(d, "followup.json")))["layers"]}
    keys = ("acc_gap", "acc_gap_ci", "auroc_gap", "auroc_gap_ci")
    full = own["sizes"][str(own["n_all"])]["layers"]
    out["all_pairs_against_followup_K"] = {"max_abs_diff": max(
        max(leaf_diff({k: full[str(l)][k] for k in keys}, fu[l]["K"]), *(leaf_diff(full[str(l)][m], fu[l]["K"][m]) for m in args.models))
        for l in args.layers)}
    rr_path = os.path.join(d, "run_report.json")
    if os.path.exists(rr_path):
        rr = json.load(open(rr_path))["fewer_pairs"]
        same = [n for n in own["sizes"] if n in rr]
        out["against_run_report"] = {"sizes": [int(n) for n in same], "max_abs_diff": max(
            [leaf_diff(own["sizes"][n]["layers"][str(l)], rr[n]["layers"][str(l)]) for n in same for l in args.layers] or [0.0])}
    return out


def render(res: dict, args) -> str:
    a, b = args.models
    p = lambda x: f"{100 * x:.1f}"
    two = lambda f, k: f"{p(f[a][k])} / {p(f[b][k])}"
    gap = lambda f, k="acc": f"{100 * f[k + '_gap']:+.1f} [{100 * f[k + '_gap_ci'][0]:+.1f}, {100 * f[k + '_gap_ci'][1]:+.1f}]"
    sd = lambda f, k="acc": f"{100 * f[k + '_gap_sd']:.1f}" if k + "_gap_sd" in f else "one fit"
    spread = lambda f: (f"{100 * min(f['acc_gap_by_seed']):+.1f} to {100 * max(f['acc_gap_by_seed']):+.1f}"
                        if "acc_gap_by_seed" in f else "")
    head = ["Layer", "Train pairs", "Rows per weight", f"Accuracy {a} / {b}", "Accuracy gap", "sd over draws", "Lowest to highest draw",
            "AUROC gap x100", "sd", f"Clean flagged {a} / {b}", f"Injected missed {a} / {b}"]
    rows = [[l, f"{v['n_pairs']:,}" + (" (all)" if v.get("all_pairs") else ""), f"{v['rows_per_weight']:.1f}", two(f, "acc"), gap(f), sd(f),
             spread(f), gap(f, "auroc"), sd(f, "auroc"), two(f, "clean_flagged"), two(f, "injected_missed")]
            for l in map(str, args.layers) for v in res["sizes"].values() for f in [v["layers"][l]]]
    widths = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    line = lambda r: "  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip()
    c = res["convergence"]
    out = [f"Learning curve of the gap ({b} minus {a}; accuracy and shares in %, gaps in points). Random draws: mean of "
           f"{args.n_subsets} seeds, sd over the seeds, 95% interval of the seed-averaged gap over test pairs.",
           line(head), "  ".join("-" * w for w in widths)] + [line(r) for r in rows]
    out += ["", f"Convergence: {c['n_fits']:,} fits, {c['n_iter_range'][0]} to {c['n_iter_range'][1]} iterations, largest final gradient entry "
                f"{c['largest_final_max_abs_grad']:.1e}; {len(c['reached_max_iter'])} reached the limit of {c['max_iter']}",
            "Checks: " + "; ".join(f"{k} max abs diff {v['max_abs_diff']:.1e}" + (f" (sizes {v['sizes']})" if "sizes" in v else "")
                                   for k, v in res["checks"].items())]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--acts", required=True, help="run directory written by secpo_probe.extract")
    ap.add_argument("--data", required=True, help="directory holding the train and test files the activations came from")
    ap.add_argument("--train", default="train")
    ap.add_argument("--test", default="test")
    ap.add_argument("--models", nargs=2, default=["base", "secpo"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 2000, 4290, 7000], help="train pairs per subset; the fit on all pairs is added")
    ap.add_argument("--n-subsets", type=int, default=5, help="subset seeds 0..n-1")
    ap.add_argument("--layers", type=int, nargs="+", default=[13, 16, 20, 26, 32], help="hidden-state indices")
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

    with track(args.compute_dir or args.acts, None,
               note="rows of saved hidden states read for each of the two models; no model is loaded") as entry:
        own = compute(args, device)
        entry["n_prompts"] = own.pop("n_prompts")
        config = {k: getattr(args, k) for k in ("acts", "data", "train", "test", "models", "sizes", "n_subsets", "layers", "seed",
                                                 "l2", "max_iter", "n_boot")}
        config.update(
            gap=f"{args.models[1]} minus {args.models[0]}",
            intervals="95% percentile, paired bootstrap over test pairs; for a size with several draws, of the seed-averaged gap",
            sd="over subset seeds, ddof=1; the fit on all pairs is one fit and has none",
            subset_draw=f"whole couples: couples in sorted order, np.random.default_rng({SUBSET_SEED_OFFSET} + seed).permutation, "
                        "the first n_pairs / 2; the subsets of a seed are nested",
            n_all_pairs=own["n_all"],
            data_sha256={s: sha256(os.path.join(args.data, getattr(args, s) + ".jsonl")) for s in ("train", "test")},
            torch=torch.__version__)
        res = {"config": config, "sizes": own["sizes"], "checks": checks(args, own), "convergence": own["convergence"]}
        res["n_all"] = own["n_all"]
        json_path = os.path.join(args.out, "learning_curve.json")
        res_out = {k: v for k, v in res.items() if k != "n_all"}
        json.dump(res_out, open(json_path, "w"), indent=1)
    text = render(res, args)
    open(os.path.join(args.out, "learning_curve_tables.txt"), "w").write(text)
    print("\n" + text)
    if res["convergence"]["reached_max_iter"]:
        print(f"WARNING: {len(res['convergence']['reached_max_iter'])} fits reached {args.max_iter} iterations")
    for k, v in res["checks"].items():
        if v["max_abs_diff"] > 1e-6:
            print(f"WARNING: check {k} differs by {v['max_abs_diff']:.2e}")
    print(f"wrote {json_path} and learning_curve_tables.txt")


if __name__ == "__main__":
    main()
