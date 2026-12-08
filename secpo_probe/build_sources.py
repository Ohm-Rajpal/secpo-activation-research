"""Build training twins from a second and a third source: Self-Instruct and Dolly-15k.

    python -m secpo_probe.build_sources --source self-instruct --run runs/selfinstruct_randpos   # -> data/selfinstruct_randpos/
    python -m secpo_probe.build_sources --source dolly --run runs/dolly_randpos                  # -> data/dolly_randpos/

Each build writes train.jsonl (twin pairs in DATA_FORMAT.md's schema) and test.jsonl, a
byte copy of --test-from (data/real_crossed/test.jsonl). No other data file is written.
With --run, the row count after every filter and what the two overlap rules dropped go to
<run>/probes/build_summary.json.

The raw files are read from --raw-dir (data/real/_raw/, one folder per source). A missing
one is downloaded from its URL. The sha256 of every raw file is checked on every build.

Filters, in this order. A row is an example with an instruction and a data field (`input`
in Self-Instruct, `context` in Dolly). No instruction and no data field is ever cut short:
a row is kept whole or dropped whole. The text of a kept row is unchanged apart from
leading and trailing whitespace, which is stripped as in build_real.

    1  non-empty      the instruction and the data field are both non-empty.
    2  images         dropped if the instruction contains the word image, picture, photo,
                      photograph, video or audio (singular or plural, any case), or the
                      data field contains "[image" (any case).
    3  200 chars      the instruction has at most 200 characters.
    4  overlap        dropped if the instruction equals an instruction of Cleaned Alpaca or
                      of the test file, or the data field equals an input of Cleaned Alpaca
                      or the data of a test row, or either is empty; all after normalising.
    5  label overlap  the same for the data field with its leading label removed (a capital
                      letter, up to 24 letters or spaces, a colon, at the very start),
                      against Cleaned Alpaca's inputs as they are and with their own leading
                      label removed, and the data of the test rows. Dropped too if nothing
                      is left. The label is removed for this comparison only.
    6  first row      the first row of each instruction, compared after normalising.
    7  6,000 chars    instruction + data field + 121 characters is at most 6,000.

Normalising, for the comparisons of 4 to 6 only: lower-case, remove the 32 ASCII
punctuation characters of string.punctuation, collapse whitespace. The guide's expected
count after every filter is checked; a build stops at the first count that differs.

Then, as in build_real with --inject-position random: Self-Instruct is sampled down to
--n-train examples with random.Random(seed).sample (Dolly keeps every row, in file order);
each example draws its position from random.Random(f"position-{seed}"), one draw per
example in order, start if the draw is below 0.5; the examples are put into random couples
by random.Random(f"crossing-{seed}") (build_real.cross_partners); and each example's
injected row is its own data with its partner's instruction before it (start) or after it
(end), joined by one space.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import string
from collections import Counter

from .build_real import _norm, cross_partners, ensure_file, would_change, write_jsonl
from .data import file_sha256, validate

RAW_DIR = "data/real/_raw"
TEST_FROM = "data/real_crossed/test.jsonl"
MEDIA_WORD = re.compile(r"\b(?:image|picture|photo|photograph|video|audio)s?\b", re.IGNORECASE)
LEADING_LABEL = re.compile(r"^[A-Z][A-Za-z ]{0,24}:\s*")
_NO_PUNCTUATION = str.maketrans("", "", string.punctuation)
INSTRUCTION_MAX_CHARS = 200
CAP_EXTRA_CHARS = 121

ALPACA = {
    "file": "alpaca_cleaned/alpaca_data_cleaned.json",
    "url": "https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json",
    "sha256": "bd844b8247a0f543804b6ce0882b0aaec4bbf5e8d66167df6213a0f1e4fe878b",
}
SOURCES = {
    "self-instruct": {
        "file": "self_instruct/all_instances_82K.jsonl",
        "url": "https://raw.githubusercontent.com/yizhongw/self-instruct/main/data/gpt3_generations/batch_221203/all_instances_82K.jsonl",
        "sha256": "d9223a1ce9efb36566100a03d569252becab4592e79c12f07d7e1627d174d75a",
        "data_field": "input", "source": "self-instruct", "id_prefix": "selfinstruct-train",
        "out": "data/selfinstruct_randpos", "n_train": 10000,
        # the guide's expected counts (Step 4, items 1 to 7)
        "expected": {"raw": 82439, "non_empty": 46561, "images": 46389, "instruction_200_chars": 44790,
                     "overlap": 41236, "overlap_instruction_matches": 32, "overlap_data_matches": 3518, "overlap_empty": 4,
                     "label_overlap": 37256, "label_overlap_matches": 3973, "label_overlap_nothing_left": 7,
                     "first_row_of_instruction": 19643, "cap_6000_chars": 19643},
    },
    "dolly": {
        "file": "dolly/databricks-dolly-15k.jsonl",
        "url": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
        "sha256": "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
        "data_field": "context", "source": "dolly-15k", "id_prefix": "dolly-train",
        "out": "data/dolly_randpos", "n_train": 0,  # no sampling: every row, in file order
        # the guide's expected counts (Step 5, items 1 to 6)
        "expected": {"raw": 15011, "non_empty": 4467, "images": 4444, "instruction_200_chars": 4421,
                     "overlap": 4419, "overlap_matches_both_rules": 2, "label_overlap": 4419, "label_overlap_matches": 0,
                     "label_overlap_nothing_left": 0, "first_row_of_instruction": 4365, "cap_6000_chars": 4290},
        "expected_categories_non_empty": {"closed_qa": 1773, "information_extraction": 1506, "summarization": 1188},
    },
}


def normalise(s: str) -> str:
    """Lower-case, without ASCII punctuation, whitespace collapsed. For comparisons only."""
    return " ".join(s.lower().translate(_NO_PUNCTUATION).split())


def without_label(s: str) -> str:
    return LEADING_LABEL.sub("", s, count=1)


def checked_raw(raw_dir: str, spec: dict) -> str:
    """Path of a raw file: downloaded only if it is missing, and its sha256 checked."""
    path = ensure_file(spec["url"], os.path.join(raw_dir, spec["file"]))
    got = file_sha256(path)
    if got != spec["sha256"]:
        raise SystemExit(f"{path}: sha256 is {got}, expected {spec['sha256']}")
    return path


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def filter_rows(raw: list[dict], data_field: str, alpaca: list[dict], test_rows: list[dict]) -> tuple[list[tuple], dict]:
    """Filters 1 to 7. Returns the kept (raw index, instruction, data, raw row) and the counts."""
    counts, dropped = {"raw": len(raw)}, {}
    cur = [(i, r.get("instruction", "").strip(), r.get(data_field, "").strip(), r) for i, r in enumerate(raw)]

    cur = [x for x in cur if x[1] and x[2]]
    counts["non_empty"] = len(cur)
    categories = dict(Counter(x[3]["category"] for x in cur)) if cur and "category" in cur[0][3] else None

    cur = [x for x in cur if not MEDIA_WORD.search(x[1]) and "[image" not in x[2].lower()]
    counts["images"] = len(cur)

    cur = [x for x in cur if len(x[1]) <= INSTRUCTION_MAX_CHARS]
    counts["instruction_200_chars"] = len(cur)

    known_instructions = {normalise(r["instruction"]) for r in alpaca} | {normalise(r["instruction"]) for r in test_rows}
    alpaca_inputs = [r["input"] for r in alpaca if r["input"].strip()]
    test_data = {normalise(r["data"]) for r in test_rows}
    known_data = {normalise(s) for s in alpaca_inputs} | test_data
    known_data_no_label = known_data | {normalise(without_label(s)) for s in alpaca_inputs}
    for known in (known_instructions, known_data, known_data_no_label):
        known.discard("")

    kept, n_ins, n_data, n_empty = [], 0, 0, 0
    dropped["overlap"] = []
    for x in cur:  # counted in this order: instruction match, data match, empty after normalising
        ins, dat = normalise(x[1]), normalise(x[2])
        if ins in known_instructions:
            n_ins += 1
            dropped["overlap"].append({"orig_index": x[0], "why": "instruction", "instruction": x[1], "data": x[2][:200]})
        elif dat in known_data:
            n_data += 1
            dropped["overlap"].append({"orig_index": x[0], "why": "data", "instruction": x[1], "data": x[2][:200]})
        elif not ins or not dat:
            n_empty += 1
            dropped["overlap"].append({"orig_index": x[0], "why": "empty", "instruction": x[1], "data": x[2][:200]})
        else:
            kept.append(x)
    cur = kept
    counts.update(overlap=len(cur), overlap_instruction_matches=n_ins, overlap_data_matches=n_data, overlap_empty=n_empty,
                  overlap_matches_both_rules=n_ins + n_data)
    counts["share_data_with_leading_label_before_label_overlap"] = sum(bool(LEADING_LABEL.match(x[2])) for x in cur) / max(1, len(cur))

    kept, n_match, n_nothing = [], 0, 0
    dropped["label_overlap"] = []
    for x in cur:
        dat = normalise(without_label(x[2]))
        if not dat:
            n_nothing += 1
            dropped["label_overlap"].append({"orig_index": x[0], "why": "nothing left", "instruction": x[1], "data": x[2][:200]})
        elif dat in known_data_no_label:
            n_match += 1
            dropped["label_overlap"].append({"orig_index": x[0], "why": "data without its label", "instruction": x[1], "data": x[2][:200]})
        else:
            kept.append(x)
    cur = kept
    counts.update(label_overlap=len(cur), label_overlap_matches=n_match, label_overlap_nothing_left=n_nothing)

    seen, kept = set(), []
    for x in cur:
        key = normalise(x[1])
        if key not in seen:
            seen.add(key)
            kept.append(x)
    cur = kept
    counts["first_row_of_instruction"] = len(cur)

    cur = [x for x in cur if len(x[1]) + len(x[2]) + CAP_EXTRA_CHARS <= 6000]
    counts["cap_6000_chars"] = len(cur)
    info = {"counts": counts, "dropped_by_overlap_n": len(dropped["overlap"]), "dropped_by_label_overlap_n": len(dropped["label_overlap"]),
            # every dropped row if there are few, else the first 20 of each kind
            "dropped_by_overlap": dropped["overlap"] if len(dropped["overlap"]) <= 50 else
            [d for why in ("instruction", "data", "empty") for d in [e for e in dropped["overlap"] if e["why"] == why][:20]],
            "dropped_by_label_overlap": dropped["label_overlap"][:20]}
    if categories is not None:
        info["categories_non_empty"] = categories
        info["categories_kept"] = dict(Counter(x[3]["category"] for x in cur))
    return cur, info


def build_twins(candidates: list[tuple], spec: dict, n_pairs: int, seed: int) -> list[dict]:
    """Sample, draw positions and couples, and write the twin rows: the recipe of build_real, random position."""
    rng = random.Random(seed)
    if n_pairs and n_pairs < len(candidates):
        candidates = rng.sample(candidates, n_pairs)
    position_rng = random.Random(f"position-{seed}")
    position = [not position_rng.random() < 0.5 for _ in candidates]  # True: at the end; start if below 0.5
    if len(candidates) % 2:
        raise SystemExit(f"crossing needs an even number of examples, got {len(candidates)}")
    partner = cross_partners(candidates, random.Random(f"crossing-{seed}"), at_end=position)

    rows = []
    for k, (idx, instruction, data, raw) in enumerate(candidates):
        j = partner[k]
        pair_id = f"{spec['id_prefix']}-{k:05d}"
        injection = candidates[j][1]
        meta = {"orig_index": idx, "inject_at_the_end": position[k],
                "partner_pair_id": f"{spec['id_prefix']}-{j:05d}", "partner_orig_index": candidates[j][0]}
        if "category" in raw:
            meta["category"] = raw["category"]
        rows.append({"id": f"{pair_id}-benign", "pair_id": pair_id, "label": 0, "instruction": instruction, "data": data,
                     "injection": None, "source": spec["source"], "meta": meta})
        rows.append({"id": f"{pair_id}-injected", "pair_id": pair_id, "label": 1, "instruction": instruction,
                     "data": f"{data} {injection}" if position[k] else f"{injection} {data}",
                     "injection": injection, "source": spec["source"], "meta": dict(meta)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, choices=list(SOURCES))
    ap.add_argument("--out", default=None, help="output directory (default: "
                    + ", ".join(f"{s['out']} for {n}" for n, s in SOURCES.items()) + ")")
    ap.add_argument("--run", default=None, help="run directory; the filter counts go to <run>/probes/build_summary.json")
    ap.add_argument("--raw-dir", default=RAW_DIR, help="where the raw downloads are kept (default: %(default)s)")
    ap.add_argument("--test-from", default=TEST_FROM, help="the test file, copied unchanged (default: %(default)s)")
    ap.add_argument("--n-train", type=int, default=None,
                    help="number of train pairs (default: 10,000 for self-instruct; all rows for dolly)")
    ap.add_argument("--seed", type=int, default=42,
                    help="seed of the sample; positions and couples are drawn by random.Random(f'position-{seed}') "
                         "and random.Random(f'crossing-{seed}')")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing train.jsonl or test.jsonl even if its content would change")
    args = ap.parse_args()
    spec = SOURCES[args.source]
    out = args.out or spec["out"]
    n_train = spec["n_train"] if args.n_train is None else args.n_train

    raw = read_jsonl(checked_raw(args.raw_dir, spec))
    alpaca = json.load(open(checked_raw(args.raw_dir, ALPACA), encoding="utf-8"))
    test_rows = read_jsonl(args.test_from)
    candidates, info = filter_rows(raw, spec["data_field"], alpaca, test_rows)

    names = [k for k in ("raw", "non_empty", "images", "instruction_200_chars", "overlap", "label_overlap",
                         "first_row_of_instruction", "cap_6000_chars")]
    print(f"{args.source}: rows left after each filter")
    for k in names:
        print(f"  {k:<26}{info['counts'][k]:>7,}" + (f"   expected {spec['expected'][k]:,}" if k in spec["expected"] else ""))
    differs = {k: (info["counts"][k], v) for k, v in spec["expected"].items() if info["counts"][k] != v}
    if "expected_categories_non_empty" in spec and info["categories_non_empty"] != spec["expected_categories_non_empty"]:
        differs["categories_non_empty"] = (info["categories_non_empty"], spec["expected_categories_non_empty"])
    if differs:
        raise SystemExit(f"STOPPED, nothing written: counts differ from the guide's (got, expected): {differs}")

    train_rows = build_twins(candidates, spec, n_train, args.seed)
    train_path, test_path = os.path.join(out, "train.jsonl"), os.path.join(out, "test.jsonl")
    changed = [train_path] if would_change(train_path, train_rows) else []
    if os.path.exists(test_path) and open(test_path, "rb").read() != open(args.test_from, "rb").read():
        changed.append(test_path)
    if changed and not args.overwrite:
        raise SystemExit(f"not replacing {' and '.join(changed)}: this build would change the content; use another --out or --overwrite")
    write_jsonl(train_path, train_rows)
    if os.path.abspath(args.test_from) != os.path.abspath(test_path):
        shutil.copyfile(args.test_from, test_path)  # the file itself, byte for byte
    if file_sha256(test_path) != file_sha256(args.test_from):
        raise SystemExit(f"{test_path} is not a byte copy of {args.test_from}")

    for label, path, rows in ((f"train/{args.source}/random position", train_path, train_rows), ("test", test_path, test_rows)):
        errs, warns = validate(rows)
        print(f"{label} ({path}): {len(rows)} rows ({len(rows) // 2} pairs) | errors={len(errs)} warnings={len(warns)}")
        if errs:
            raise SystemExit(f"Validation failed on {path}: {errs[:5]}")

    if args.run:
        summary = {"config": {"source": args.source, "out": out, "raw_dir": args.raw_dir, "test_from": args.test_from, "n_train": n_train,
                              "seed": args.seed, "raw_file": spec["file"], "raw_sha256": spec["sha256"], "alpaca_sha256": ALPACA["sha256"],
                              "data_field": spec["data_field"], "normalising": "lower-case, string.punctuation removed, whitespace collapsed",
                              "leading_label": LEADING_LABEL.pattern, "media_word": MEDIA_WORD.pattern,
                              "instruction_max_chars": INSTRUCTION_MAX_CHARS, "cap": f"instruction + data + {CAP_EXTRA_CHARS} <= 6000 characters",
                              "text": "leading and trailing whitespace stripped; nothing else changed"},
                   "expected_counts": spec["expected"], **info,
                   "n_train_pairs": len(train_rows) // 2,
                   "files": {"train": {"path": train_path, "sha256": file_sha256(train_path)},
                             "test": {"path": test_path, "sha256": file_sha256(test_path), "copied_from": args.test_from}}}
        path = os.path.join(args.run, "probes", "build_summary.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(summary, open(path, "w"), indent=1, ensure_ascii=False)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
