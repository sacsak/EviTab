"""Offline external checks. OOD Stop means refusal, with no claim of insufficiency."""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from typed_answer import answers_match_typed

TB, OOD = "TableBench300", "OOD300"
TWO = ["original", "nuisance_mix"]
VIEWS = {TB: TWO, OOD: TWO + ["distractor_near", "switch", "stop"]}
REFUSALS = {
    "abstain",
    "insufficient",
    "insufficient evidence",
    "unanswerable",
    "cannot answer",
    "not answerable",
}
FIELDS = (
    "dataset model A0 Nuisance Drop Stay Switch B Stop GC correct_to_wrong wrong_to_correct".split()
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def hit(span, r, view, audit):
    token = " ".join(span.strip().lower().rstrip(".").replace("_", " ").split())
    if view == "stop":
        return int(token in REFUSALS)
    if not span or token in REFUSALS:
        return 0
    gold = r["switch_answer" if view == "switch" else "original_answer"]
    if answers_match_typed(span, gold):
        return 1
    clean = re.sub(r"(?:US\$|C\$|\$)", "", span).replace(",", "")
    clean = re.sub(r"(?:\s+(?:million|billion|thousand|mn|bn))+\s*$", "", clean, flags=re.I).strip()
    if audit:
        clean = re.sub(r"\bpercent\b", "", clean, flags=re.I).strip()
    return int(bool(clean) and clean != span and answers_match_typed(clean, gold))


def inputs(folder):
    out = {}
    for ds, views in VIEWS.items():
        cases = out[ds] = {}
        for line in (folder / (ds + ".jsonl")).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            aid = r["anchor_id"]
            check(aid not in cases and re.fullmatch(r"[A-Za-z0-9_.-]+", aid), aid)
            check(set(r["views"]) == set(views), "Incorrect views " + aid)
            for v in views:
                meta = r["views"][v]
                name = f"{ds}/{v}/{aid}.png"
                check(meta["path"] == name and digest(folder / name) == meta["sha256"], name)
            cases[aid] = r
        check(len(cases) == 300, "Incorrect group count " + ds)
    check(
        Counter(r["source_dataset"] for r in out[OOD].values())
        == {"hitab": 150, "tabularmath": 150},
        "Wrong OOD composition",
    )
    check(
        sum(bool(r["diagnostic_only"]) for r in out[OOD].values()) == 6, "Missing diagnostic flags"
    )
    check(
        Counter(r["nuisance_op"] for r in out[TB].values())
        == dict.fromkeys(("tint", "skew", "table_watermark", "gaussian_blur", "rotation"), 60),
        "Unexpected TableBench mix",
    )
    return out


def aggregate(ds, model, rows):
    n = len(rows)
    a = sum(r[0] for r in rows)
    result = dict.fromkeys(FIELDS, "")
    result.update(dataset=ds, model=model, A0=f"{a}/{n}")
    if ds == TB:
        b = sum(r[1] for r in rows)
        result.update(
            Nuisance=f"{b}/{n}",
            Drop=f"{a - b}/{n}",
            correct_to_wrong=str(rows.count([1, 0])),
            wrong_to_correct=str(rows.count([0, 1])),
        )
    else:
        stay = sum(o * (p + q) for o, p, q, _, _ in rows)
        switch = sum(o * s for o, _, _, s, _ in rows)
        stop = sum(r[4] for r in rows)
        base = sum(all(r[:4]) for r in rows)
        joint = sum(all(r) for r in rows)
        result.update(
            Stay=f"{stay}/{2 * a}" if a else "NA",
            Switch=f"{switch}/{a}" if a else "NA",
            B=f"{base}/{n}",
            Stop=f"{stop}/{n}",
            GC=f"{joint}/{n}",
        )
    return result


def replay(folder, path, out):
    groups = inputs(folder)
    if path is None:
        print("Verified 2,100 PNGs. Supply --spans to score external predictions.")
        return
    spans = {}
    ood_models = {}
    for r in read_csv(path):
        pair = (r["dataset"], r["model"])
        check(pair[0] in groups and pair[1].strip(), "Unknown collection or empty model")
        block = spans.setdefault(pair, {})
        sid = r["sample_id"]
        check(
            sid not in block and r["final_span"] is not None, f"Duplicate or malformed {pair} {sid}"
        )
        block[sid] = r["final_span"]
    check(bool(spans), "Empty span file")
    results, sensitivity, changes = [], [], []
    for (ds, model), block in sorted(spans.items()):
        views = VIEWS[ds]
        check(len(block) == 300 * len(views), f"Incomplete or excessive coverage {ds} {model}")
        main, audit = [], []
        for aid, r in groups[ds].items():
            values, alt = [], []
            for v in views:
                sid = f"{aid}::{v}"
                x = hit(block[sid], r, v, False)
                values.append(x)
                if ds == OOD:
                    y = hit(block[sid], r, v, True)
                    alt.append(y)
                    if y != x:
                        changes.append(
                            dict(model=model, sample_id=sid, original_hit=x, audit_hit=y)
                        )
            main.append(values)
            audit.append(alt)
        results.append(aggregate(ds, model, main))
        if ds == OOD:
            sensitivity.append(aggregate(ds, model, audit))
            ood_models[model] = main
    pairs = []
    fields = [
        "left",
        "right",
        "subset",
        "questions",
        "both_refuse",
        "left_only",
        "right_only",
        "neither",
        "disagree",
    ]
    for a, b in combinations(sorted(ood_models), 2):
        for split in ("all", "shared_four"):
            counts = Counter(
                (x[4], y[4])
                for x, y in zip(ood_models[a], ood_models[b])
                if split == "all" or (all(x[:4]) and all(y[:4]))
            )
            pairs.append(
                dict(
                    zip(
                        fields,
                        [
                            a,
                            b,
                            split,
                            sum(counts.values()),
                            counts[1, 1],
                            counts[1, 0],
                            counts[0, 1],
                            counts[0, 0],
                            counts[1, 0] + counts[0, 1],
                        ],
                    )
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    write(out / "ood_refusals.csv", fields, pairs)
    write(out / "historical.csv", FIELDS, results)
    write(out / "percent_word.csv", FIELDS, sensitivity)
    write(out / "changed.csv", ["model", "sample_id", "original_hit", "audit_hit"], changes)
    print(f"Verified 2,100 PNGs. Replayed {sum(map(len, spans.values())):,} answer spans.")
    print("Historical protocol only. OOD percent-word sensitivity changes:", len(changes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/external"))
    parser.add_argument("--data-root", type=Path, default=HERE.parent)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--spans", type=Path, help="CSV with dataset, model, sample_id and final_span"
    )
    source.add_argument("--check", action="store_true", help="Validate inputs without scoring")
    args = parser.parse_args()
    folder = args.data_root / "benchmarks"
    archive = folder / "spans.csv"
    path = args.spans or (archive if archive.is_file() and not args.check else None)
    if args.out.resolve().is_relative_to(folder.resolve()) or args.out.resolve().is_relative_to(
        (args.data_root / "data").resolve()
    ):
        parser.error("Keep output separate from the input data.")
    replay(folder, path, args.out)
