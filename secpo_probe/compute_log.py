"""Record what a command cost: wall-clock time, peak GPU memory and prompts processed.

One JSON line per command is appended to <run-dir>/compute.jsonl. Two ways to use it:

    with track(run_dir, n_prompts=8000):          # inside a module's main()
        ...

    python -m secpo_probe.compute_log --run-dir runs/x --prompts 8000 \
        -m secpo_probe.train_probes --acts runs/x   # around a module that does not record itself

`python -m secpo_probe.compute_log --total runs/a runs/b` prints the summed time.

Peak GPU memory is torch.cuda.max_memory_allocated() of the process, so the wrapped
module runs inside this process (runpy), not in a child.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import runpy
import shlex
import sys
import time


def _command() -> str:
    """The running `python -m module args` (under -m, sys.argv[0] is the module's file, not its name)."""
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return " ".join(["python", *(["-m", spec.name] if spec else [sys.argv[0]]), *(shlex.quote(a) for a in sys.argv[1:])])


@contextlib.contextmanager
def track(run_dir: str, n_prompts: int | None, command: str | None = None, note: str = ""):
    """Time the enclosed block and append one line to <run_dir>/compute.jsonl, also if it fails."""
    import torch

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    entry = {"started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
             "command": command or _command(), "n_prompts": n_prompts}
    if note:
        entry["note"] = note
    t0 = time.time()
    status = "failed"
    try:
        yield entry  # the block may fill in n_prompts or a note once it knows them
        status = "ok"
    finally:
        entry.update(wall_seconds=round(time.time() - t0, 1),
                     peak_gpu_bytes=int(torch.cuda.max_memory_allocated()) if cuda else 0,
                     gpu=torch.cuda.get_device_name(0) if cuda else None,
                     status=status)
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "compute.jsonl"), "a") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"compute: {entry['wall_seconds']} s, peak GPU {entry['peak_gpu_bytes'] / 2**30:.2f} GiB "
              f"-> {os.path.join(run_dir, 'compute.jsonl')}", flush=True)


def total(run_dirs: list[str]) -> None:
    seconds = 0.0
    for d in run_dirs:
        path = os.path.join(d, "compute.jsonl")
        lines = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
        s = sum(e["wall_seconds"] for e in lines)
        seconds += s
        print(f"{d}: {len(lines)} commands, {s / 3600:.3f} GPU-hours")
    print(f"total: {seconds / 3600:.3f} GPU-hours")


def main() -> None:
    argv = sys.argv[1:]
    if "-m" in argv:
        split = argv.index("-m")
        own, module, rest = argv[:split], argv[split + 1], argv[split + 2:]
    else:
        own, module, rest = argv, None, []
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", help="the run directory whose compute.jsonl gets the line")
    ap.add_argument("--prompts", type=int, default=None, help="number of prompts the command processes")
    ap.add_argument("--note", default="")
    ap.add_argument("--total", nargs="+", metavar="RUN_DIR", help="print the summed time of these run directories")
    args = ap.parse_args(own)
    if args.total:
        return total(args.total)
    if module is None or not args.run_dir:
        ap.error("give --run-dir and -m MODULE [ARGS...], or --total RUN_DIR...")
    command = "python -m " + " ".join(shlex.quote(a) for a in [module, *rest])
    sys.argv = [module, *rest]
    with track(args.run_dir, args.prompts, command=command, note=args.note):
        try:
            runpy.run_module(module, run_name="__main__", alter_sys=True)
        except SystemExit as e:
            if e.code not in (None, 0):
                raise


if __name__ == "__main__":
    main()
