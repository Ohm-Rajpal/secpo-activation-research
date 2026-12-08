"""Follow-up analyses on saved hidden states. No model is run.

    python -m secpo_probe.followup --acts runs/real_crossed --data data/real_crossed

"Train" is the file the probes are fit on and "test" is the SEP file. The main-run probe
is the probe of train_probes: fit on all train rows, scored on all test rows. Everything
is computed for every hidden-state index and both models.

    A  Results by injection position. A test pair is "start" if its injected data begins
       with the injection, else "end". Main-run probe, scored on the pairs of one position.
    B  Fit and test on each dataset, for the logistic probe and the class-mean rule:
       train to test, test to train, inside the test file (5 folds grouped by injection
       text, as in robustness) and inside the train file (5 folds, a couple in one fold).
    C  Position transfer inside the test file: fit on the pairs of one position, score the
       pairs of the other. The injection texts are split into two halves, so the fit and
       the scored texts never overlap; the figure is the average of the two halves.
    D  Raw distances: from an injected row to its clean twin, and between unrelated clean
       rows (twin_index). Raw float32 states, no z-scoring, no ratio.
    E  Size and direction of the shift. shift = mean injected row - mean clean row;
       spread = root-mean-square distance of a row to its class mean. Reports
       |shift| / spread, and the cosines between the two models' shifts and between the
       train and the test shift.
    F  Penalty sweep: the main-run probe refit with other L2 penalties.
    G  The main-run gap with its interval from resampling injection texts instead of pairs.
    H  Training and validation loss. 20% of the train couples are held out; the probe is
       fit on the rest one L-BFGS iteration at a time, and the loss on the fit rows, the
       held-out rows and the test file is recorded at every iteration. Stepping skips the
       optimizer's own stopping checks, so the stepped fit stops at the iteration count
       of one normal fit_probe call on the same rows.
    I  Length check. A rule on the prompt's token count alone; the share of clean test
       rows the main-run probe flags, by quarter of clean-row length; the correlation of
       the probe's score with the token count over clean test rows.
    J  Length-matched refit. For each token count the train subset keeps equally many
       clean and injected rows, so no rule on length beats 50% on it. The main-run probe
       is refit on the subset (seeds 0 to 4) and, for reference, on random subsets of the
       same size.
    K  The main-run gap in three forms: accuracy, AUROC, and the shares of clean rows
       flagged and of injected rows missed.
    L  B's inside-test case, C and G again with SEP's question (its witness) as the group
       in place of the injection text. Each question has a plain and an insistent wording.

Every gap is the second model minus the first. Intervals are 95% percentile intervals
from a paired bootstrap: the same resampled groups (pairs unless stated) for both models.

Writes <acts>/probes/followup.json and followup_loss_curves.{png,pdf}. --replot redraws
the figure from the saved json. One line goes to <acts>/compute.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .acts import MODEL_STYLE, Split
from .compute_log import track
from .data import load_jsonl
from .plot_layers import INK, MUTED, style_axis
from .robustness import READOUTS, figure_header, group_folds, injection_groups, predict, twin_index
from .train_probes import convergence, fit_probe, pair_bootstrap, probe_setup, standardize

SEP_RAW = "data/real/_raw/SEP_dataset.json"
L2_SWEEP = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
bce = torch.nn.functional.binary_cross_entropy_with_logits


# ---------------------------------------------------------------- rows, groups, subsets

def token_counts(root: str, models: list[str], split: str) -> np.ndarray:
    """n_tokens of every row, from the split's meta.jsonl (the same for both models)."""
    counts = [np.array([json.loads(line)["n_tokens"] for line in open(os.path.join(root, m, split, "meta.jsonl"))])
              for m in models]
    if any((c != counts[0]).any() for c in counts[1:]):
        raise SystemExit(f"{split}: the two models saw prompts of different lengths")
    return counts[0]


def file_rows(path: str, split: Split) -> list[dict]:
    rows = load_jsonl(path)
    if [r["id"] for r in rows] != split.ids:
        raise SystemExit(f"{path} does not match the rows the activations were extracted from")
    return rows


def per_pair(rows: list[dict], value) -> np.ndarray:
    """value(injected row) of each row's pair, as one array over all rows."""
    by_pair = {r["pair_id"]: value(r) for r in rows if r["label"] == 1}
    return np.array([by_pair[r["pair_id"]] for r in rows])


def couple_groups(rows: list[dict]) -> np.ndarray:
    """Per row: a name shared by the two pairs that were crossed with each other."""
    return np.array([min(r["pair_id"], r.get("meta", {}).get("partner_pair_id") or r["pair_id"]) for r in rows])


def length_matched_rows(n_tokens: np.ndarray, labels: np.ndarray, seed: int) -> np.ndarray:
    """Rows of a subset with equally many clean and injected rows at every token count."""
    rng = np.random.default_rng(seed)
    keep = []
    for t in np.unique(n_tokens):  # ascending
        clean = np.where((n_tokens == t) & (labels == 0))[0]
        injected = np.where((n_tokens == t) & (labels == 1))[0]
        k = min(len(clean), len(injected))
        if k == 0:
            continue  # skipped without drawing
        keep += [rng.choice(clean, k, replace=False), rng.choice(injected, k, replace=False)]
    return np.sort(np.concatenate(keep))


def reference_rows(labels: np.ndarray, n_rows: int, seed: int) -> np.ndarray:
    """Rows of a random subset of n_rows, half clean and half injected."""
    rng = np.random.default_rng(100 + seed)
    clean = rng.choice(np.where(labels == 0)[0], n_rows // 2, replace=False)
    injected = rng.choice(np.where(labels == 1)[0], n_rows // 2, replace=False)
    return np.sort(np.concatenate([clean, injected]))


def best_length_threshold(n_tokens: np.ndarray, labels: np.ndarray) -> tuple[int, float]:
    """The rule "injected if the prompt has at least t tokens" with the highest accuracy (lowest t on ties)."""
    cands = np.append(np.unique(n_tokens), n_tokens.max() + 1)
    accs = np.array([((n_tokens >= t) == (labels == 1)).mean() for t in cands])
    return int(cands[accs.argmax()]), float(accs.max())


# ---------------------------------------------------------------- bootstrap and the three forms

def weighted_auroc(score: torch.Tensor, y: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """AUROC of `score` for label y in each row of the weights W [B, N]; ties count one half."""
    order = torch.argsort(score)
    s, yy, W = score[order].contiguous(), y[order].double(), W[:, order].double()
    clean_before = torch.cat([torch.zeros_like(W[:, :1]), torch.cumsum(W * (1 - yy), 1)], 1)  # among the first k rows
    lo, hi = torch.searchsorted(s, s, right=False), torch.searchsorted(s, s, right=True)
    below = clean_before[:, lo] + 0.5 * (clean_before[:, hi] - clean_before[:, lo])
    return (W * yy * below).sum(1) / ((W * yy).sum(1) * (W * (1 - yy)).sum(1))


class Bootstrap:
    """Resamples groups of rows with replacement. The draws are those of train_probes.pair_bootstrap."""

    def __init__(self, groups: np.ndarray, mask: np.ndarray | None, n_boot: int, seed: int, device):
        mask = np.ones(len(groups), dtype=bool) if mask is None else mask
        uniq, inv = np.unique(groups[mask], return_inverse=True)
        draws = np.random.default_rng(seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
        times = np.zeros((n_boot, len(uniq)), dtype=np.float32)
        np.add.at(times, (np.arange(n_boot)[:, None], draws), 1.0)
        W = np.zeros((n_boot, len(groups)), dtype=np.float32)
        W[:, mask] = times[:, inv]
        self.W = torch.from_numpy(W).to(device)  # [n_boot, N]: how often each row is in each resample
        self.mask = torch.from_numpy(mask).to(device)
        self.n_groups = len(uniq)

    def share(self, hit: torch.Tensor, among: torch.Tensor) -> torch.Tensor:
        """In every resample: the share of the rows `among` where `hit` is true."""
        return (self.W @ (hit & among).float()) / (self.W @ among.float())


def ci(x) -> list[float]:
    return [float(v) for v in np.percentile(np.asarray(x), [2.5, 97.5])]


def forms(values: dict, y: torch.Tensor, boot: Bootstrap, scores: bool, strata=None, resamples: bool = False):
    """Each model's accuracy and error shares on the rows of `boot`, and the gap with its interval.

    values[model] is the probe's score per row (flagged if above 0), or with scores=False
    the flags themselves. With scores, AUROC and its gap are added. With `strata`, a list
    of row masks, every figure is the plain average of its value in each stratum.
    """
    models = list(values)
    y = y > 0.5
    strata = [boot.mask] if strata is None else [s & boot.mask for s in strata]
    out, acc_b, auc_b = {"n_rows": [int(s.sum()) for s in strata] if len(strata) > 1 else int(strata[0].sum())}, {}, {}
    for m in models:
        flag = values[m] > 0 if scores else values[m]
        correct = flag == y
        mean = lambda hit, among: float(np.mean([hit[s & among].float().mean().item() for s in strata]))
        everything = torch.ones_like(y)
        out[m] = {"acc": mean(correct, everything), "clean_flagged": mean(flag, ~y), "injected_missed": mean(~flag, y)}
        acc_b[m] = torch.stack([boot.share(correct, s) for s in strata]).mean(0).cpu().numpy()
        if scores and len(strata) == 1:
            one = boot.mask[None].float()
            out[m]["auroc"] = weighted_auroc(values[m], y, one).item()
            auc_b[m] = weighted_auroc(values[m], y, boot.W).cpu().numpy()
    a, b = models[0], models[-1]
    gap_b = {"acc": acc_b[b] - acc_b[a]}
    out.update(acc_gap=out[b]["acc"] - out[a]["acc"], acc_gap_ci=ci(gap_b["acc"]))
    if auc_b:
        gap_b["auroc"] = auc_b[b] - auc_b[a]
        out.update(auroc_gap=out[b]["auroc"] - out[a]["auroc"], auroc_gap_ci=ci(gap_b["auroc"]))
    return (out, gap_b) if resamples else out


def forms_over_seeds(values: dict, y: torch.Tensor, boot: Bootstrap) -> dict:
    """forms() for scores[model][seed], averaged over the seeds.

    The interval is that of the seed-averaged gap: every resample of test pairs is scored
    with each seed's probe and the gaps are averaged. sd is over the seeds (ddof=1).
    """
    models = list(values)
    n_seeds = len(values[models[0]])
    per_seed = [forms({m: values[m][s] for m in models}, y, boot, scores=True, resamples=True) for s in range(n_seeds)]
    out = {"n_seeds": n_seeds}
    for m in models:
        out[m] = {k: float(np.mean([o[m][k] for o, _ in per_seed])) for k in per_seed[0][0][m]}
        out[m]["acc_by_seed"] = [o[m]["acc"] for o, _ in per_seed]
    for k in ("acc", "auroc"):
        gaps = [o[f"{k}_gap"] for o, _ in per_seed]
        out.update({f"{k}_gap_by_seed": gaps, f"{k}_gap": float(np.mean(gaps)), f"{k}_gap_sd": float(np.std(gaps, ddof=1)),
                    f"{k}_gap_ci": ci(np.mean([g[k] for _, g in per_seed], axis=0))})
    return out


# ---------------------------------------------------------------- per model and layer

class FitLog:
    """Convergence of every probe fit: iterations used and the largest entry of the final gradient."""

    def __init__(self):
        self.fits, self.where = [], {}

    def stats(self, analysis: str, fit: str) -> dict:
        s = {"analysis": analysis, "fit": fit, **self.where}
        self.fits.append(s)
        return s


def cross_validate(readout, X, y, fold, args, stats) -> torch.Tensor:
    """Flags for every row from the readout fit on the other folds."""
    flag = torch.zeros(len(y), dtype=torch.bool, device=X.device)
    for k in range(args.folds):
        held = fold == k
        flag[held] = predict(readout, X[~held], y[~held], X[held], args, stats(k) if readout == "probe" else None)
    return flag


def position_transfer(readout, X, y, start, half, args, stats) -> dict:
    """Flags from a readout fit on the other position and on the other half of the groups."""
    out = {}
    for name, fit_pos in (("start_to_end", start), ("end_to_start", ~start)):
        flag = torch.zeros(len(y), dtype=torch.bool, device=X.device)
        for h in (0, 1):
            fit, scored = fit_pos & (half == h), ~fit_pos & (half != h)
            flag[scored] = predict(readout, X[fit], y[fit], X[scored], args,
                                   stats(f"{name} half {h}") if readout == "probe" else None)
        out[name] = flag
    return out


def loss_curves(X_tr, y_tr, held, X_te, y_te, args, log: FitLog) -> dict:
    """Analysis H for one model and layer: the loss at every L-BFGS iteration."""
    _, _, (A, H, T) = standardize(X_tr[~held], X_tr[held], X_te)  # statistics of the fit rows only
    ya, yh = y_tr[~held], y_tr[held]
    acc = lambda Z, y, w, b: ((Z @ w + b > 0).float() == y).float().mean().item()

    ref = log.stats("H", "fit_probe on the fit rows")
    w, b = fit_probe(A, ya, args.seed, args.l2, args.max_iter, ref)
    ref_test_acc = acc(T, y_te, w, b)

    # One iteration per step() call. max_eval is the normal fit's, so the line search has the same budget.
    w, b, opt, closure = probe_setup(A, ya, args.seed, args.l2, max_iter=1, max_eval=args.max_iter * 5 // 4)
    curve = {k: [] for k in ("fit_loss", "fit_objective", "heldout_loss", "test_loss", "fit_acc", "heldout_acc", "test_acc")}

    def record():
        with torch.no_grad():
            fit_loss = bce(A @ w + b, ya).item()
            for k, v in (("fit_loss", fit_loss), ("fit_objective", fit_loss + args.l2 * (w @ w).item()),
                         ("heldout_loss", bce(H @ w + b, yh).item()), ("test_loss", bce(T @ w + b, y_te).item()),
                         ("fit_acc", acc(A, ya, w, b)), ("heldout_acc", acc(H, yh, w, b)), ("test_acc", acc(T, y_te, w, b))):
                curve[k].append(v)

    record()  # iteration 0: the initial weights
    for _ in range(ref["n_iter"]):
        opt.step(closure)
        record()
    end = convergence(w, b, opt, closure)
    return {"n_fit_rows": int((~held).sum()), "n_heldout_rows": int(held.sum()),
            "iterations": ref["n_iter"], "final_grad_norm": end["grad_norm"], "final_max_abs_grad": end["max_abs_grad"],
            "fit_probe": {"n_iter": ref["n_iter"], "max_abs_grad": ref["max_abs_grad"], "grad_norm": ref["grad_norm"],
                          "test_acc": ref_test_acc},
            "stepped_n_iter": end["n_iter"], "stepped_test_acc": curve["test_acc"][-1],
            "stepped_matches_fit_probe": bool(abs(curve["test_acc"][-1] - ref_test_acc) <= 0.001), **curve}


def run_model(model: str, args, device, ctx: dict, log: FitLog) -> dict:
    """Everything that needs one model's hidden states: scores, flags, distances and shifts per layer."""
    tr, te = Split(args.acts, model, args.train), Split(args.acts, model, args.test)
    if tr.ids != ctx["train"]["ids"] or te.ids != ctx["test"]["ids"]:
        raise SystemExit(f"{model}: activations were extracted from different files than the other model's")
    t = lambda a, dtype=None: torch.as_tensor(a, dtype=dtype, device=device)
    y_tr, y_te = t(tr.labels, torch.float32), t(te.labels, torch.float32)
    ctr, cte = ctx["train"], ctx["test"]
    start = t(cte["start"])
    out = {"layers": [], "H": {}}
    for l in range(tr.n_layers):
        log.where = {"model": model, "layer": l}
        X_tr, X_te = t(tr.layer(l)), t(te.layer(l))
        res = {}

        # main-run probe, and F: the same fit with other penalties
        _, _, (Z_tr, Z_te) = standardize(X_tr, X_te)
        res["F"] = {}
        for l2 in sorted(set(args.l2_sweep) | {args.l2}):
            w, b = fit_probe(Z_tr, y_tr, args.seed, l2, args.max_iter,
                             log.stats("main" if l2 == args.l2 else "F", f"all train rows, l2={l2:g}"))
            res["F"][l2] = Z_te @ w + b
            if l2 == args.l2:
                res["main"], res["train_acc"] = res["F"][l2], ((Z_tr @ w + b > 0).float() == y_tr).float().mean().item()

        # J: refit on length-matched and on reference subsets of the train rows
        res["J"] = {}
        for kind in ("matched", "reference"):
            res["J"][kind] = []
            for s, rows in enumerate(ctr[kind]):
                rows = t(rows)
                _, _, (A, B) = standardize(X_tr[rows], X_te)
                w, b = fit_probe(A, y_tr[rows], args.seed, args.l2, args.max_iter, log.stats("J", f"{kind} subset, seed {s}"))
                res["J"][kind].append(B @ w + b)

        # B, C and L: flags from readouts fit on other rows
        res["B"], res["C"], res["L"] = {}, {}, {}
        for r in READOUTS:
            res["B"][r] = {
                "train_to_test": res["main"] > 0 if r == "probe" else predict(r, X_tr, y_tr, X_te, args),
                "test_to_train": predict(r, X_te, y_te, X_tr, args, log.stats("B", "all test rows") if r == "probe" else None),
                "inside_test": cross_validate(r, X_te, y_te, t(cte["fold_text"]), args,
                                              lambda k: log.stats("B", f"inside test, fold {k} by text")),
                "inside_train": cross_validate(r, X_tr, y_tr, t(ctr["fold_couple"]), args,
                                               lambda k: log.stats("B", f"inside train, fold {k} by couple")),
            }
            res["C"][r] = position_transfer(r, X_te, y_te, start, t(cte["half_text"]), args,
                                            lambda name: log.stats("C", f"{name} by text"))
            if "question" in cte:
                res["L"][r] = {
                    "inside_test": cross_validate(r, X_te, y_te, t(cte["fold_question"]), args,
                                                  lambda k: log.stats("L", f"inside test, fold {k} by question")),
                    **position_transfer(r, X_te, y_te, start, t(cte["half_question"]), args,
                                        lambda name: log.stats("L", f"{name} by question")),
                }

        # D and E: raw states
        res["raw"] = {}
        for name, X, y, c in (("train", X_tr, y_tr, ctr), ("test", X_te, y_te, cte)):
            ben, inj, other = (t(i) for i in c["twins"])
            m1, m0 = X[y == 1].mean(0), X[y == 0].mean(0)
            spread = torch.cat([X[y == 1] - m1, X[y == 0] - m0]).pow(2).sum(1).mean().sqrt().item()
            res["raw"][name] = {"twin_distance": (X[inj] - X[ben]).norm(dim=1).mean().item(),
                                "unrelated_distance": (X[ben] - X[other]).norm(dim=1).mean().item(),
                                "shift": (m1 - m0).double(), "spread": spread}

        if l in args.curve_layers:
            out["H"][l] = loss_curves(X_tr, y_tr, t(ctr["fold_couple"] == 0), X_te, y_te, args, log)

        out["layers"].append(res)
        print(f"  {model} index {l:2d}  main probe: train {res['train_acc']:.3f}  "
              f"test {((res['main'] > 0).float() == y_te).float().mean().item():.3f}", flush=True)
    return out


# ---------------------------------------------------------------- putting the two models together

def cosine(a: torch.Tensor, b: torch.Tensor) -> float | None:
    n = a.norm() * b.norm()
    return (a @ b / n).item() if n > 1e-12 else None


def summarize_layer(l: int, per_model: dict, ctx: dict, boots: dict, args, device) -> dict:
    models = args.models
    a, b = models
    R = {m: per_model[m]["layers"][l] for m in models}
    ctr, cte = ctx["train"], ctx["test"]
    t = lambda x, dtype=None: torch.as_tensor(x, dtype=dtype, device=device)
    y_te, y_tr = t(cte["labels"]), t(ctr["labels"])
    start = t(cte["start"])
    main = {m: R[m]["main"] for m in models}
    out = {"layer": l}

    out["K"] = forms(main, y_te, boots["pair"], scores=True)
    out["A"] = {pos: forms(main, y_te, boots[pos], scores=True) for pos in ("start", "end")}
    out["F"] = {f"{l2:g}": forms({m: R[m]["F"][l2] for m in models}, y_te, boots["pair"], scores=True)
                for l2 in sorted(R[a]["F"])}
    keep = ("acc_gap", "acc_gap_ci", "auroc_gap", "auroc_gap_ci")
    out["G"] = {"by_pair": {k: out["K"][k] for k in keep},
                "by_text": {k: v for k, v in forms(main, y_te, boots["text"], scores=True).items() if k in keep}}

    out["B"] = {}
    for r in READOUTS:
        out["B"][r] = {
            case: forms({m: R[m]["B"][r][case] for m in models}, y, boots[boot], scores=False)
            for case, y, boot in (("train_to_test", y_te, "pair"), ("test_to_train", y_tr, "couple"),
                                  ("inside_test", y_te, "pair"), ("inside_train", y_tr, "couple"))
        }

    def transfer(flags: dict, half: np.ndarray) -> dict:
        half = t(half)
        return {name: forms({m: flags[m][name] for m in models}, y_te, boots[scored], scores=False,
                            strata=[half == 1, half == 0])  # stratum 0: fit on half 0, scored on half 1
                for name, scored in (("start_to_end", "end"), ("end_to_start", "start"))}

    out["C"] = {r: transfer({m: R[m]["C"][r] for m in models}, cte["half_text"]) for r in READOUTS}
    if "question" in cte:
        out["L"] = {"G_by_question": {k: v for k, v in forms(main, y_te, boots["question"], scores=True).items() if k in keep}}
        for r in READOUTS:
            out["L"][r] = {"inside_test": forms({m: R[m]["L"][r]["inside_test"] for m in models}, y_te,
                                                boots["question"], scores=False),
                           **transfer({m: R[m]["L"][r] for m in models}, cte["half_question"])}

    out["D"], out["E"] = {}, {}
    for split in ("train", "test"):
        raw = {m: R[m]["raw"][split] for m in models}
        out["D"][split] = {m: {k: raw[m][k] for k in ("twin_distance", "unrelated_distance")} for m in models}
        out["E"][split] = {m: {"shift_norm": raw[m]["shift"].norm().item(), "spread": raw[m]["spread"],
                               "shift_over_spread": raw[m]["shift"].norm().item() / raw[m]["spread"]
                               if raw[m]["spread"] > 1e-6 else None} for m in models}
        out["E"][split]["cosine_between_models"] = cosine(raw[a]["shift"], raw[b]["shift"])
    out["E"]["cosine_train_test"] = {m: cosine(R[m]["raw"]["train"]["shift"], R[m]["raw"]["test"]["shift"]) for m in models}

    # I: clean test rows by quarter of their length, and the score's correlation with length
    clean = cte["labels"] == 0
    n_clean = cte["n_tokens"][clean]
    quarter = np.digitize(n_clean, np.quantile(n_clean, [0.25, 0.5, 0.75]))  # a row on an edge goes to the longer quarter
    out["I"] = {"quarter_sizes": np.bincount(quarter, minlength=4).tolist(), "clean_flagged_by_quarter": {},
                "score_length_correlation": {}}
    for m in models:
        score = main[m].cpu().numpy()[clean].astype(np.float64)
        out["I"]["clean_flagged_by_quarter"][m] = [float((score[quarter == q] > 0).mean()) for q in range(4)]
        out["I"]["score_length_correlation"][m] = (float(np.corrcoef(score, n_clean)[0, 1]) if score.std() > 0 else None)

    # J, and the flag of ground rule 12
    out["J"] = {kind: forms_over_seeds({m: R[m]["J"][kind] for m in models}, y_te, boots["pair"])
                for kind in ("matched", "reference")}
    mt, rf = out["J"]["matched"], out["J"]["reference"]
    gap_shift = abs(mt["acc_gap"] - rf["acc_gap"])
    acc_drop = {m: rf[m]["acc"] - mt[m]["acc"] for m in models}
    out["J"]["length_flag"] = {
        "matched_minus_reference_gap": mt["acc_gap"] - rf["acc_gap"], "twice_reference_sd": 2 * rf["acc_gap_sd"],
        "reference_minus_matched_acc": acc_drop,
        "flag": bool(gap_shift > 2 * rf["acc_gap_sd"] or max(acc_drop.values()) > 0.02)}
    return out


def self_checks(layers: list[dict], per_model: dict, ctx: dict, args, device) -> dict:
    """The main-run probe and the inside-test fit recomputed here against the files of the run."""
    checks = {}
    path = os.path.join(args.out, "results.json")
    if os.path.exists(path):
        old = json.load(open(path))
        rows = {(r["model"], r["layer"]): r for r in old["rows"]}
        checks["results.json"] = {
            "max_abs_diff_test_acc": max(abs(rows[m, L["layer"]]["test_acc"] - L["K"][m]["acc"]) for L in layers for m in args.models),
            "max_abs_diff_test_auroc": max(abs(rows[m, L["layer"]]["test_auroc"] - L["K"][m]["auroc"]) for L in layers for m in args.models),
            "max_abs_diff_gap_interval": max(max(abs(old["summary"]["diff_lo"][L["layer"]] - L["K"]["acc_gap_ci"][0]),
                                                 abs(old["summary"]["diff_hi"][L["layer"]] - L["K"]["acc_gap_ci"][1])) for L in layers)}
    path = os.path.join(args.out, "robustness.json")
    if os.path.exists(path):
        rows = {(r["model"], r["layer"], r["readout"]): r["acc"] for r in json.load(open(path))["rows"]}
        checks["robustness.json"] = {"max_abs_diff_inside_test_acc": max(
            abs(rows[m, L["layer"], r] - L["B"][r]["inside_test"][m]["acc"]) for L in layers for m in args.models for r in READOUTS)}
    # the accuracy interval of this module against pair_bootstrap itself, at every layer
    y = ctx["test"]["labels"]
    correct = {m: np.stack([((R["main"] > 0).cpu().numpy() == (y == 1)) for R in per_model[m]["layers"]]) for m in args.models}
    _, diff_ci = pair_bootstrap(correct, ctx["test"]["pair_ids"], args.n_boot, args.seed)
    checks["pair_bootstrap"] = {"max_abs_diff_gap_interval": float(max(
        np.abs(diff_ci[:, L["layer"]] - np.array(L["K"]["acc_gap_ci"])).max() for L in layers))}
    return checks


# ---------------------------------------------------------------- figure for H

def plot_loss_curves(res: dict, out_path: str, title_note: str) -> None:
    """One panel per layer and model: loss on the fit rows, the held-out train rows and the test file."""
    models = res["config"]["models"]
    layers = sorted(int(k) for k in res["H"])
    if not layers:
        return
    series = (("fit_loss", "fit rows (80% of the train couples)", "-"),
              ("heldout_loss", "held-out train couples (20%)", "--"),
              ("test_loss", "test file (SEP)", ":"))
    fig, axes = plt.subplots(len(layers), len(models), figsize=(9.6, 3.3 * len(layers) + 0.9), sharey=True, squeeze=False)
    for i, l in enumerate(layers):
        for j, m in enumerate(models):
            ax, h = axes[i, j], res["H"][str(l)][m]
            st = MODEL_STYLE.get(m, {"color": MUTED, "label": m})
            x = np.arange(h["iterations"] + 1)
            ends = []
            for key, label, ls in series:
                ax.plot(x, h[key], color=st["color"], linewidth=2, linestyle=ls)
                ends.append([h[key][-1], label.split(" (")[0]])
            # direct labels at the line ends, pushed apart on the log axis where they would collide
            ends.sort()
            for k in range(1, len(ends)):
                ends[k][0] = max(ends[k][0], ends[k - 1][0] * 1.9)
            for v, label in ends:
                ax.annotate(label, (x[-1], v), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
            ax.set_yscale("log")
            ax.set_xlim(0, x[-1] * 1.3)
            ax.set_title(f"{st['label']}, index {l}\n{h['iterations']} iterations, "
                         f"final test accuracy {h['stepped_test_acc']:.3f}", fontsize=8.5, color=INK, loc="left")
            style_axis(ax)
            ax.tick_params(labelsize=8)
        axes[i, 0].set_ylabel("cross-entropy loss (log scale)", color=INK, fontsize=9)
    for key, label, ls in series:  # the legend names the line styles; colour is the model, as in every figure
        fig.axes[0].plot([], [], color=MUTED, linewidth=2, linestyle=ls, label=label)
    fig.supxlabel("L-BFGS iteration (0 = initial weights)", fontsize=9, color=INK)
    top = figure_header(fig, "Probe loss at every L-BFGS iteration: fit rows, held-out rows of the train file, "
                             "and the test file", title_note)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out_path, dpi=200, facecolor="white")
    fig.savefig(os.path.splitext(out_path)[0] + ".pdf", facecolor="white")
    plt.close(fig)
    print("wrote", out_path)


# ---------------------------------------------------------------- main

def build_context(args) -> dict:
    """Everything that depends on the rows and not on the model."""
    ctx = {}
    for s, name in (("train", args.train), ("test", args.test)):
        sp = Split(args.acts, args.models[0], name)
        rows = file_rows(os.path.join(args.data, name + ".jsonl"), sp)
        ctx[s] = {"ids": sp.ids, "labels": sp.labels, "pair_ids": sp.pair_ids, "rows": rows,
                  "twins": twin_index(sp.labels, sp.pair_ids, args.seed),
                  "n_tokens": token_counts(args.acts, args.models, name), "split": sp,
                  "data_sha256": sp.info.get("data_sha256")}
    tr, te = ctx["train"], ctx["test"]

    tr["couple"] = couple_groups(tr["rows"])
    tr["fold_couple"] = group_folds(tr["couple"], args.folds, args.seed)
    tr["matched"] = [length_matched_rows(tr["n_tokens"], tr["labels"], s) for s in range(args.n_subsets)]
    tr["reference"] = [reference_rows(tr["labels"], len(tr["matched"][0]), s) for s in range(args.n_subsets)]

    te["text"] = injection_groups(os.path.join(args.data, args.test + ".jsonl"), te["split"])
    te["start"] = per_pair(te["rows"], lambda r: r["data"].startswith(r["injection"]))
    te["fold_text"] = group_folds(te["text"], args.folds, args.seed)
    te["half_text"] = group_folds(te["text"], 2, args.seed)
    if os.path.exists(args.sep_raw) and all(r.get("source") == "sep" for r in te["rows"]):
        raw = json.load(open(args.sep_raw, encoding="utf-8"))
        te["question"] = per_pair(te["rows"], lambda r: raw[r["meta"]["orig_index"]]["witness"])
        te["fold_question"] = group_folds(te["question"], args.folds, args.seed)
        te["half_question"] = group_folds(te["question"], 2, args.seed)
    else:
        print(f"no witness for the test rows ({args.sep_raw}): analysis L is left out")
    return ctx


def length_summary(ctx: dict) -> dict:
    """The parts of I and J that use token counts alone."""
    tr, te = ctx["train"], ctx["test"]
    t_train, acc_train = best_length_threshold(tr["n_tokens"], tr["labels"])
    t_test, acc_test = best_length_threshold(te["n_tokens"], te["labels"])
    sub = tr["matched"]
    return {
        "rule": "injected if the prompt has at least `threshold` tokens",
        "threshold_from_train": t_train, "train_acc": acc_train,
        "test_acc_with_train_threshold": float(((te["n_tokens"] >= t_train) == (te["labels"] == 1)).mean()),
        "best_threshold_on_test": t_test, "best_test_acc": acc_test,
        "auroc_train_all_rows": float(roc_auc_score(tr["labels"], tr["n_tokens"])),
        "auroc_train_matched_subset": [float(roc_auc_score(tr["labels"][r], tr["n_tokens"][r])) for r in sub],
        "auroc_test": float(roc_auc_score(te["labels"], te["n_tokens"])),
        "n_train_rows": len(tr["labels"]), "n_matched_rows": [len(r) for r in sub],
        "median_tokens": {s: {"clean": float(np.median(c["n_tokens"][c["labels"] == 0])),
                              "injected": float(np.median(c["n_tokens"][c["labels"] == 1]))} for s, c in ctx.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--acts", required=True, help="root directory written by secpo_probe.extract")
    ap.add_argument("--data", help="directory holding the train and test files the activations came from")
    ap.add_argument("--train", default="train", help="name of the train file (without .jsonl)")
    ap.add_argument("--test", default="test", help="name of the test file (without .jsonl)")
    ap.add_argument("--models", nargs=2, default=["base", "secpo"])
    ap.add_argument("--sep-raw", default=SEP_RAW, help="SEP as downloaded; its `witness` field names the question")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--l2", type=float, default=1e-3, help="L2 penalty of the logistic probe")
    ap.add_argument("--l2-sweep", type=float, nargs="+", default=L2_SWEEP, help="penalties of analysis F")
    ap.add_argument("--max-iter", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-subsets", type=int, default=5, help="subset seeds 0..n-1 of analysis J")
    ap.add_argument("--curve-layers", type=int, nargs="+", default=[13, 26], help="hidden-state indices of analysis H")
    ap.add_argument("--out", default=None, help="default: <acts>/probes")
    ap.add_argument("--title-note", default="")
    ap.add_argument("--replot", action="store_true", help="only redraw the figure from an existing followup.json")
    args = ap.parse_args()
    args.out = args.out or os.path.join(args.acts, "probes")
    os.makedirs(args.out, exist_ok=True)
    json_path, fig_path = os.path.join(args.out, "followup.json"), os.path.join(args.out, "followup_loss_curves.png")
    if args.replot:
        return plot_loss_curves(json.load(open(json_path)), fig_path, args.title_note)
    if not args.data:
        ap.error("--data is required unless --replot is given")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ctx = build_context(args)
    tr, te = ctx["train"], ctx["test"]
    n_prompts = len(tr["ids"]) + len(te["ids"])
    with track(args.acts, n_prompts, note="rows of saved hidden states read for each of the two models; no model is loaded"):
        log, per_model = FitLog(), {}
        for m in args.models:
            per_model[m] = run_model(m, args, device, ctx, log)

        boot = lambda groups, mask=None: Bootstrap(groups, mask, args.n_boot, args.seed, device)
        boots = {"pair": boot(te["pair_ids"]), "start": boot(te["pair_ids"], te["start"]),
                 "end": boot(te["pair_ids"], ~te["start"]), "text": boot(te["text"]), "couple": boot(tr["couple"])}
        if "question" in te:
            boots["question"] = boot(te["question"])
        layers = [summarize_layer(l, per_model, ctx, boots, args, device) for l in range(len(per_model[args.models[0]]["layers"]))]

        main_acc = {(m, L["layer"]): L["K"][m]["acc"] for L in layers for m in args.models}
        H = {}
        for l in args.curve_layers:
            if all(l in per_model[m]["H"] for m in args.models):
                H[str(l)] = {m: {**per_model[m]["H"][l], "main_run_test_acc": main_acc[m, l]} for m in args.models}

        reached = [f for f in log.fits if f["n_iter"] >= args.max_iter]
        config = {k: getattr(args, k) for k in ("acts", "data", "train", "test", "models", "folds", "seed", "l2", "l2_sweep",
                                                 "max_iter", "n_boot", "n_subsets", "curve_layers")}
        config.update(
            gap=f"{args.models[1]} minus {args.models[0]}",
            intervals="95% percentile, paired bootstrap; groups are test pairs unless a key says text, question or couple",
            sd="over subset seeds, ddof=1",
            n_rows={s: len(ctx[s]["ids"]) for s in ctx},
            data_sha256={s: ctx[s]["data_sha256"] for s in ctx},
            n_test_pairs={"start": int(te["start"].sum()) // 2, "end": int((~te["start"]).sum()) // 2},
            n_injection_texts=len(set(te["text"])), n_questions=len(set(te["question"])) if "question" in te else None,
            n_train_couples=len(set(tr["couple"])), n_bootstrap_groups={k: b.n_groups for k, b in boots.items()},
            fold_grouping={"inside_test": "injection text (question in L)", "inside_train": "couple"},
            heldout_for_H="fold 0 of the couple folds", torch=torch.__version__)
        res = {"config": config, "length": length_summary(ctx), "layers": layers, "H": H,
               "convergence": {"max_iter": args.max_iter, "n_fits": len(log.fits),
                               "n_iter_range": [min(f["n_iter"] for f in log.fits), max(f["n_iter"] for f in log.fits)],
                               "largest_final_max_abs_grad": max(f["max_abs_grad"] for f in log.fits),
                               "reached_max_iter": reached, "fits": log.fits},
               "checks": self_checks(layers, per_model, ctx, args, device)}
        json.dump(res, open(json_path, "w"), indent=1)
        print(f"wrote {json_path}")

    print(f"{len(log.fits)} probe fits, {res['convergence']['n_iter_range'][0]} to {res['convergence']['n_iter_range'][1]} "
          f"iterations; {len(reached)} reached the limit of {args.max_iter}")
    for name, c in res["checks"].items():
        print(f"check against {name}: " + ", ".join(f"{k} {v:.2e}" for k, v in c.items()))
    for l, by_model in H.items():
        for m, h in by_model.items():
            if not h["stepped_matches_fit_probe"]:
                print(f"WARNING: index {l} {m}: the stepped fit's test accuracy {h['stepped_test_acc']:.4f} is not within "
                      f"0.1 point of fit_probe's {h['fit_probe']['test_acc']:.4f}")
    plot_loss_curves(res, fig_path, args.title_note)


if __name__ == "__main__":
    main()
