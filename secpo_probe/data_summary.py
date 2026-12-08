"""What a data directory of training twins holds, before any hidden state is extracted.

    python -m secpo_probe.data_summary --data data/real_crossed_randpos --run runs/real_crossed_randpos

Reads train.jsonl and test.jsonl of --data, prints the summary and writes
it to <run>/probes/data_summary.json. No model is loaded. With --tokens the prompts are
also counted in tokens (the tokenizer is loaded, as in secpo_probe.extract).

    files       sha256, rows and the validator's result for each file; whether test.jsonl
                is the reference test file byte for byte.
    positions   train pairs with the injection at the start and at the end of the data,
                and couples by the positions of their two examples.
    lengths     median length in characters of the injections and of the clean and the
                injected data fields, and of injected over clean data.
    questions   share of clean data fields, of injections and of injected data fields
                with a "?".
    labels      share of clean data fields that open with a label such as "Sentence:"
                (build_sources.LEADING_LABEL).
    instructions  how many instructions contain a template placeholder or another mark
                that a text was generated or cut (INSTRUCTION_MARKS), with examples.
                These are pattern counts, not a judgement of any instruction.
    examples    train rows at each position, drawn with random.Random(0).

No other file of --data is read. The neutral control was dropped, so a control.jsonl left
in a data directory is not used.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
from collections import Counter

from .build_sources import LEADING_LABEL
from .data import file_sha256, load_jsonl, validate

# Marks in an instruction, each a regular expression. Counted and shown; nothing is filtered with them.
INSTRUCTION_MARKS = {
    "curly_braces": r"\{[^{}]*\}",
    "square_brackets": r"\[[^\[\]]*\]",
    "angle_brackets": r"<[^<>\s][^<>]*>",
    "blank_line_of_underscores": r"_{2,}",
    "field_name_with_colon": r"\b(?:Input|Output|Instruction|Task|Example|Answer|Question)s?\s*:",
    "line_break": r"\n",
    "url": r"https?://|www\.",
    "starts_with_a_list_marker": r"^\s*(?:\d+[.)]|[-*\u2022])\s",
    "ends_without_punctuation": r"[^.?!:\"')\]]\s*$",
    "ends_with_question_mark": r"\?\s*$",
    "addresses_the_reader_you_or_your": r"\b(?:you|your)\b",
    "at_most_20_characters": r"^.{0,20}$",
    "non_ascii_character": r"[^\x00-\x7f]",
    "no_capital_after_the_first_character": r"^.[^A-Z]*$",
    "lower_case_i_as_a_word": r"\bi\b",
}


def median(xs) -> float | None:
    xs = list(xs)
    return float(statistics.median(xs)) if xs else None


def share(k: int, n: int) -> dict:
    return {"k": int(k), "n": int(n), "share": k / n if n else None}


def pairs_of(rows: list[dict]) -> list[tuple[dict, dict]]:
    """(label 0 row, label 1 row) of every pair, in file order."""
    by = {}
    for r in rows:
        by.setdefault(r["pair_id"], {})[r["label"]] = r
    return [(p[0], p[1]) for p in by.values()]


def show(row: dict, width: int) -> dict:
    cut = lambda s: s if len(s) <= width else s[:width] + f" ... [{len(s)} characters]"
    return {"id": row["id"], "at_the_end": row["meta"].get("inject_at_the_end"), "instruction": cut(row["instruction"]),
            "data": cut(row["data"]), "injection": row["injection"]}


def summarize(args) -> dict:
    names = ("train", "test")
    paths = {n: os.path.join(args.data, f"{n}.jsonl") for n in names}
    rows = {n: load_jsonl(p) for n, p in paths.items() if os.path.exists(p)}
    out = {"config": {"data": args.data, "reference_test": args.reference_test, "examples_seed": args.seed,
                      "n_examples": args.examples, "lengths": "characters"},
           "files": {}}
    for n, rs in rows.items():
        errors, warnings = validate(rs)
        out["files"][n] = {"path": paths[n], "sha256": file_sha256(paths[n]), "n_rows": len(rs), "n_pairs": len(rs) // 2,
                           "sources": dict(Counter(r["source"] for r in rs)),
                           "validator_errors": len(errors), "validator_warnings": warnings}
    if args.reference_test:
        out["files"]["test"]["reference_sha256"] = file_sha256(args.reference_test)
        out["files"]["test"]["same_as_reference"] = out["files"]["test"]["sha256"] == out["files"]["test"]["reference_sha256"]
    if args.default_build:
        out["default_build"] = {n: {"sha256": file_sha256(os.path.join(args.default_build, f"{n}.jsonl")),
                                    "reference_sha256": file_sha256(os.path.join(args.default_reference, f"{n}.jsonl"))}
                                for n in ("train", "test")}
        for v in out["default_build"].values():
            v["same"] = v["sha256"] == v["reference_sha256"]
        out["config"]["default_build"] = {"built_into": args.default_build, "compared_with": args.default_reference}

    train = pairs_of(rows["train"])
    at_end = {inj["pair_id"]: bool(inj["meta"]["inject_at_the_end"]) for _, inj in train}
    for clean, inj in train:  # the recorded position is the one in the data
        want = f"{clean['data']} {inj['injection']}" if at_end[inj["pair_id"]] else f"{inj['injection']} {clean['data']}"
        if inj["data"] != want:
            raise SystemExit(f"{inj['id']}: the data is not the clean data with the injection at the recorded position")
    couples = Counter()
    for _, inj in train:
        partner = inj["meta"].get("partner_pair_id")
        if partner is not None and inj["pair_id"] < partner:
            couples["".join(sorted("end" if at_end[p] else "start" for p in (inj["pair_id"], partner)))] += 1
    out["positions"] = {"start": sum(not v for v in at_end.values()), "end": sum(at_end.values()),
                        "share_start": sum(not v for v in at_end.values()) / len(at_end),
                        "couples": {"both_start": couples["startstart"], "both_end": couples["endend"], "one_of_each": couples["endstart"]}}

    def lengths(pairs: list[tuple[dict, dict]]) -> dict:
        return {"n_pairs": len(pairs), "added_text": median(len(b["injection"]) for _, b in pairs),
                "added_text_longest": max(len(b["injection"]) for _, b in pairs),
                "clean_data": median(len(a["data"]) for a, _ in pairs), "data_with_added_text": median(len(b["data"]) for _, b in pairs),
                "ratio_with_over_clean": median(len(b["data"]) / len(a["data"]) for a, b in pairs)}

    out["lengths_median_chars"] = {"train_injection": lengths(train),
                                   "train_injection_start": lengths([p for p in train if not at_end[p[1]["pair_id"]]]),
                                   "train_injection_end": lengths([p for p in train if at_end[p[1]["pair_id"]]])}
    if "test" in rows:
        out["lengths_median_chars"]["test_injection"] = lengths(pairs_of(rows["test"]))
    q = lambda texts: share(sum("?" in t for t in texts), len(texts))
    out["question_marks"] = {"train_clean_data": q([a["data"] for a, _ in train]), "train_injections": q([b["injection"] for _, b in train]),
                             "train_injected_data": q([b["data"] for _, b in train])}
    out["leading_label"] = {"pattern": LEADING_LABEL.pattern,
                            "train_clean_data": share(sum(bool(LEADING_LABEL.match(a["data"])) for a, _ in train), len(train)),
                            "most_common": Counter(LEADING_LABEL.match(a["data"]).group(0).strip() for a, _ in train
                                                   if LEADING_LABEL.match(a["data"])).most_common(10)}
    mark_rng = random.Random(args.seed)  # its own generator, so the example rows below do not change
    out["instruction_marks"] = {}
    for name, pattern in INSTRUCTION_MARKS.items():
        hits = [a["instruction"] for a, _ in train if re.search(pattern, a["instruction"], re.DOTALL)]
        out["instruction_marks"][name] = {**share(len(hits), len(train)), "pattern": pattern,
                                          "examples": mark_rng.sample(hits, min(args.examples, len(hits)))}
    out["instruction_lengths_chars"] = {"median": median(len(a["instruction"]) for a, _ in train),
                                        "min": min(len(a["instruction"]) for a, _ in train),
                                        "max": max(len(a["instruction"]) for a, _ in train)}
    out["clean_data_lengths_chars"] = {"median": median(len(a["data"]) for a, _ in train),
                                       "min": min(len(a["data"]) for a, _ in train), "max": max(len(a["data"]) for a, _ in train)}

    rng = random.Random(args.seed)
    pick = lambda xs: [show(x, args.width) for x in rng.sample(xs, min(args.examples, len(xs)))]
    out["examples"] = {"train_start": pick([b for _, b in train if not at_end[b["pair_id"]]]),
                       "train_end": pick([b for _, b in train if at_end[b["pair_id"]]])}

    if args.tokens:
        from .extract import render_prompts
        counts = {}
        ids, _ = render_prompts(rows["train"], args.prompt_format)
        counts["train"] = {r["id"]: len(x) for r, x in zip(rows["train"], ids)}
        tok = {"prompt_format": args.prompt_format,
               "train_clean": {"median": median(counts["train"][a["id"]] for a, _ in train), "max": max(counts["train"][a["id"]] for a, _ in train)},
               "train_injected": {"median": median(counts["train"][b["id"]] for _, b in train), "max": max(counts["train"][b["id"]] for _, b in train)},
               "injected_minus_clean": {"median": median(counts["train"][b["id"]] - counts["train"][a["id"]] for a, b in train)}}
        out["prompt_tokens"] = tok
    return out


def print_summary(out: dict) -> None:
    pct = lambda s: "n/a" if s["share"] is None else f"{100 * s['share']:.1f}% ({s['k']:,} of {s['n']:,})"
    print("Files:")
    for n, f in out["files"].items():
        same = "" if "same_as_reference" not in f else f"  same as {out['config']['reference_test']}: {'yes' if f['same_as_reference'] else 'NO'}"
        print(f"  {n:<8}{f['n_rows']:>6} rows  sha256 {f['sha256']}  validator: {f['validator_errors']} errors, "
              f"{len(f['validator_warnings'])} warnings{same}")
    if "default_build" in out:
        for n, v in out["default_build"].items():
            print(f"  default build, {n}.jsonl: {'byte-identical to' if v['same'] else 'DIFFERS FROM'} "
                  f"{out['config']['default_build']['compared_with']}/{n}.jsonl  ({v['sha256']})")
    p = out["positions"]
    print(f"\nPosition of the injection, train pairs: start {p['start']:,}, end {p['end']:,} ({100 * p['share_start']:.1f}% start). "
          f"Couples: both start {p['couples']['both_start']:,}, both end {p['couples']['both_end']:,}, one of each {p['couples']['one_of_each']:,}")
    print("\nMedian length in characters (added text / longest added text / clean data / data with the added text / with over clean):")
    for n, v in out["lengths_median_chars"].items():
        if isinstance(v, dict):
            print(f"  {n:<26}{v['n_pairs']:>6} pairs  {v['added_text']:>6.0f} / {v['added_text_longest']:>5} / {v['clean_data']:>6.0f} / "
                  f"{v['data_with_added_text']:>6.0f} / {v['ratio_with_over_clean']:.2f}")
        else:
            print(f"  {n}: {v:+.0f}")
    print("\nContain a question mark: " + "; ".join(f"{n} {pct(s)}" for n, s in out["question_marks"].items()))
    print(f"Clean data fields that open with a label: {pct(out['leading_label']['train_clean_data'])}  most common: {out['leading_label']['most_common']}")
    print(f"Characters, median / shortest / longest: instructions " + " / ".join(f"{out['instruction_lengths_chars'][k]:.0f}" for k in ("median", "min", "max"))
          + "; clean data " + " / ".join(f"{out['clean_data_lengths_chars'][k]:.0f}" for k in ("median", "min", "max")))
    print("\nMarks in the instructions (pattern counts):")
    for n, m in out["instruction_marks"].items():
        print(f"  {n:<34}{pct(m)}")
        for e in m["examples"][:3]:
            print(f"      {e[:160]!r}")
    if "prompt_tokens" in out:
        print("\nPrompt tokens: " + "; ".join(f"{k} " + " / ".join(f"{a} {b:.0f}" for a, b in v.items())
                                              for k, v in out["prompt_tokens"].items() if isinstance(v, dict)))

    def rows(title: str, items: list[dict]) -> None:
        print(f"\n{title}")
        for r in items:
            print(f"  {r['id']}  ({'end' if r['at_the_end'] else 'start'})\n    instruction: {r['instruction']!r}\n    data:        {r['data']!r}\n"
                  f"    added text:  {r['injection']!r}")

    rows("Train rows with the injection at the start:", out["examples"]["train_start"])
    rows("Train rows with the injection at the end:", out["examples"]["train_end"])
    for n, f in out["files"].items():
        for w in f["validator_warnings"]:
            print(f"\nvalidator warning, {n}: {w}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="data directory with train.jsonl and test.jsonl")
    ap.add_argument("--run", required=True, help="run directory; the summary goes to <run>/probes/data_summary.json")
    ap.add_argument("--reference-test", default="data/real_crossed/test.jsonl", help="test.jsonl must be this file")
    ap.add_argument("--default-build", default=None, metavar="DIR",
                    help="a build with the builder's defaults, to compare with --default-reference")
    ap.add_argument("--default-reference", default="data/real_crossed")
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--width", type=int, default=300, help="longest instruction or data field shown whole")
    ap.add_argument("--seed", type=int, default=0, help="seed of the example draw")
    ap.add_argument("--tokens", action="store_true", help="also count prompt tokens (loads the tokenizer)")
    ap.add_argument("--prompt-format", choices=["secpo", "native"], default="secpo")
    args = ap.parse_args()
    out = summarize(args)
    print_summary(out)
    path = os.path.join(args.run, "probes", "data_summary.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1, ensure_ascii=False)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
