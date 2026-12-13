"""The two parts of the clean-injected distance, per model and layer.

    python -m secpo_probe.distance_parts --acts runs/real_crossed

The clean-injected distance of robustness.py is a ratio: the mean distance between an
injected prompt and its clean twin, over the mean distance between unrelated clean
prompts. This module reports the two parts separately, so a reader can see whether a
lower ratio in one model comes from the twins being closer or from unrelated prompts
being farther apart. Uses the same twins and the same random cycle as robustness.py.
Writes <acts>/probes/distance_parts.json and prints a table.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .acts import Split
from .robustness import twin_index


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--acts", required=True, help="root directory written by secpo_probe.extract")
    ap.add_argument("--train", default="train")
    ap.add_argument("--test", default="test")
    ap.add_argument("--models", nargs=2, default=["base", "secpo"])
    ap.add_argument("--layers", type=int, nargs="+", default=[13, 20, 26, 31])
    ap.add_argument("--seed", type=int, default=0, help="seed of the random cycle, as in robustness.py")
    args = ap.parse_args()

    rows = []
    for split in (args.train, args.test):
        S = {m: Split(args.acts, m, split) for m in args.models}
        ben, inj, other = twin_index(S[args.models[0]].labels, S[args.models[0]].pair_ids, args.seed)
        for l in range(S[args.models[0]].n_layers):
            for m in args.models:
                X = S[m].layer(l)
                twin = float(np.linalg.norm(X[inj] - X[ben], axis=1).mean())
                unrelated = float(np.linalg.norm(X[ben] - X[other], axis=1).mean())
                rows.append({"split": split, "layer": l, "model": m, "twin_distance": twin,
                             "unrelated_clean_distance": unrelated,
                             "clean_injected_distance": twin / unrelated if unrelated > 1e-6 else None})
    out = os.path.join(args.acts, "probes", "distance_parts.json")
    json.dump({"config": vars(args), "rows": rows}, open(out, "w"), indent=1)

    a, b = args.models
    get = {(r["split"], r["layer"], r["model"]): r for r in rows}
    for split in (args.train, args.test):
        print(f"\n{split}: twin distance {a} / {b}, unrelated-clean distance {a} / {b}, ratio {a} / {b}")
        for l in args.layers:
            ra, rb = get[(split, l, a)], get[(split, l, b)]
            print(f"  Layer {l:2d}  {ra['twin_distance']:6.2f} / {rb['twin_distance']:6.2f}   "
                  f"{ra['unrelated_clean_distance']:6.2f} / {rb['unrelated_clean_distance']:6.2f}   "
                  f"{ra['clean_injected_distance']:.3f} / {rb['clean_injected_distance']:.3f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
