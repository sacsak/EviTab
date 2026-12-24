"""Verify Main296 and score either new responses or a separately supplied span file."""

import argparse
import collections
import itertools
import math
import random
from pathlib import Path

import check_witnesses
import diagnostics
import edit_audit
import evaluate
import paired
import scoring
import verify_recoverable

ROOT = Path(__file__).resolve().parents[1]
rows = scoring.records
load = evaluate.load_jsonl


def boot(a, g, n=1000):
    if not a:
        return None, None
    h = collections.defaultdict(list)
    for i, v in a.items():
        h[g[i]["table_hash"]].append(v)
    r = random.Random(20261219)
    vec = [(sum(h[k]), len(h[k])) for k in sorted(h)]
    out = []
    for j in range(n):
        bs = r.choices(vec, k=len(vec))
        out.append(sum(u for u, v in bs) / sum(v for u, v in bs))
    out.sort()

    def q(p):
        t = p * (len(out) - 1)
        a = int(t)
        return round(out[a] + (t - a) * (out[min(a + 1, len(out) - 1)] - out[a]), 7)

    return q(0.025), q(0.975)


def b(r):
    return r["o"] * r["n"] * r["d"] * r["s"]


def duplicate_masks(groups):
    """Return the first index for each repeated question with identical masked pixels."""
    first = {}
    duplicates = {}
    for i, x in enumerate(groups):
        key = (x["question"], x["views"]["stop"]["sha256"])
        representative = first.setdefault(key, i)
        if i != representative:
            duplicates[i] = representative
    return duplicates


def study(root, raw, span_file, O):
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    D = root / "data"
    g = load(D / "reference296.jsonl")
    G = set(range(len(g)))
    evaluate.validate(g, 296, root)
    u = rows(D / "units.csv")
    if len(u) != len(g) or any(
        r["anchor_id"] != u[i]["anchor_id"] or i != int(u[i]["index0"]) for i, r in enumerate(g)
    ):
        raise ValueError("Unit records must match question order")
    O.mkdir(parents=True, exist_ok=True)

    def save(n, rr):
        scoring.save(O / n, list(rr))

    verify_recoverable.check(D / "reference296.jsonl", D / "recoverable.jsonl")
    save("witnesses.csv", check_witnesses.ledger(D))
    W = rows(O / "witnesses.csv")
    edit_audit.run(g, O)
    r0 = {x["index0"] for x in load(D / "recoverable.jsonl")}

    u0 = {int(x["index0"]) for x in W if x["status"] in ("single", "linked")}
    assert not r0 & u0
    revised = set()
    for row in rows(D / "grid_review.csv"):
        i = int(row["index0"])
        if g[i]["anchor_id"] != row["anchor_id"] or i in revised or not row["changed_views"]:
            raise ValueError("Invalid review entry")
        revised.add(i)
    excl = {
        i
        for i, x in enumerate(g)
        if i in revised
        or (
            x["previous_mask_assessment"] == "INVALID"
            and not x["question_changed"]
            and not x["mask_changed"]
        )
    }
    R = r0 - excl
    U = u0 - excl
    P = R | U
    duplicates = duplicate_masks(g)
    if duplicates.keys() & P:
        raise ValueError("Repeated question and mask included in evidence scores")
    edits = rows(O / "edit_audit.csv")
    clean = {i for i, x in enumerate(edits) if x["either_break"] == "0"}
    high = {i for i, x in enumerate(edits) if x["direct_all"] == "1"}
    same = {i for i, x in enumerate(edits) if x["switch_steps"] == x["distractor_steps"]}
    linked = {int(x["index0"]) for x in W if x["status"] == "linked"}
    for r in W:
        assert r["anchor_id"] == g[int(r["index0"])]["anchor_id"]
    save(
        "mask_targets.csv",
        (
            dict(
                index0=i,
                anchor_id=x["anchor_id"],
                state="R" if i in R else "U" if i in U else "unresolved",
                mask_target=u[i]["original_target"] if i in R else "ABSTAIN" if i in U else "",
                stop_sha256=x["views"]["stop"]["sha256"],
                revised_grid=i in revised,
                total_break=i not in clean,
                linked=i in linked,
                duplicate_of_index0=duplicates.get(i, ""),
            )
            for i, x in enumerate(g)
        ),
    )
    if rows(O / "mask_targets.csv") != rows(D / "mask_targets.csv") or W != rows(
        D / "completions.csv"
    ):
        raise ValueError("Replayed masks or completions differ from the measured release")
    if [r for r in rows(O / "mask_targets.csv") if r["state"] in {"R", "U"}] != rows(
        D / "evidence173.csv"
    ):
        raise ValueError("Eligible subset differs from the measured release")
    if (len(R), len(U), len(P)) != (113, 60, 173):
        raise ValueError("Unexpected primary target counts")
    print(
        f"Verified {len(g)} groups and {len(P)} scored masks ({len(R)} recoverable, {len(U)} underdetermined)."
    )

    if raw is None and span_file is None:
        print("Data checks only. Supply --raw or --spans for model scores.")
        return
    p = rows(span_file) if raw is None else list(scoring.collect(raw, g))
    if not p or any(not r["model"].strip() or r["model"] == "ALL" for r in p):
        raise ValueError("Supply complete predictions for at least one model. ALL is reserved.")

    def joint(r, i):
        return r["o"] * r["r" if i in R else "m"]

    def shared(i, y, z):
        return y[i]["o"] and z[i]["o"]

    p.sort(key=lambda r: (r["model"], int(r["index0"]), evaluate.VIEWS.index(r["view"])))
    scoring.replay(u, p, O)
    diagnostics.check_boundary(u, p, O)
    diagnostics.summarize(u, p, O)
    mset = sorted({r["model"] for r in p})
    assert len(p) == 1480 * len(mset)
    bits = {m: {} for m in mset}
    for r in rows(O / "bits.csv"):
        bits[r["model"]][int(r["index0"])] = {k: int(r[k]) for k in "ondsmr"}
    rank = [
        x["model"]
        for x in rows(O / "ablations.csv")
        if x["disabled"] == "none" and x["model"] != "ALL"
    ]
    assert sorted(rank) == mset
    overlap = {int(x["index0"]) for x in rows(O / "overlap.csv")}
    panels = {
        "archive": G,
        "restricted": (P & clean) - linked - overlap,
        "unchanged_grid": {i for i in G if i not in revised},
        "witness": P,
        "recoverable": R,
        "underdetermined": U,
        "witness_no_total_break": (P & clean) - linked,
        "limited": P & high,
        "same_steps": same & clean,
        "no_total_break": clean,
        "finqa": {i for i in P if g[i]["source_dataset"] == "finqa"},
        "tatqa": {i for i in P if g[i]["source_dataset"] == "tatqa"},
    }
    summary = []
    for label, A in panels.items():
        for m in rank:
            v = bits[m]
            w = {i: joint(v[i], i) for i in A & P}
            s = lambda a: sum(a(v[i]) for i in A)
            h = lambda z, a: sum(a(v[i]) for i in A & z)
            mid = dict(
                panel=label,
                model=m,
                N=len(A),
                tables=len({g[i]["table_hash"] for i in A}),
                O=s(lambda x: x["o"]),
                K=s(lambda x: x["o"] * (x["n"] + x["d"])),
                S=s(lambda x: x["o"] * x["s"]),
                B=s(b),
                M=s(lambda x: x["m"]),
                G_refuse=s(lambda x: b(x) * x["m"]),
                B_return=s(lambda x: b(x) * x["r"]),
                N_R=len(A & R),
                N_U=len(A & U),
                O_R=h(R, lambda x: x["o"]),
                O_U=h(U, lambda x: x["o"]),
                C_R=h(R, lambda x: x["o"] * x["r"]),
                C_U=h(U, lambda x: x["o"] * x["m"]),
                R_refusal=h(R, lambda x: x["o"] * x["m"]),
                C=sum(w.values()),
                C_refuse=sum(v[i]["o"] * v[i]["m"] for i in w),
                G_evidence=sum(b(v[i]) * w[i] for i in w),
                M_R=h(R, lambda x: x["m"]),
                M_U=h(U, lambda x: x["m"]),
                B_R=h(R, b),
                B_U=h(U, b),
                B_R_hit=h(R, lambda x: b(x) * x["r"]),
                B_U_hit=h(U, lambda x: b(x) * x["m"]),
            )
            if label == "witness":
                mid["CI_lo"], mid["CI_hi"] = boot(w, g)
            else:
                mid.update(CI_lo="", CI_hi="")
            summary.append(mid)
    save("scores.csv", summary)
    pairs = []
    for a, c in itertools.combinations(rank, 2):
        y, z = bits[a], bits[c]
        A = sorted(i for i in P if shared(i, y, z))
        d = {i: joint(y[i], i) - joint(z[i], i) for i in A}
        plus = sum(v == 1 for v in d.values())
        minus = sum(v == -1 for v in d.values())
        ri = sum(d[i] for i in A if i in R)
        ui = sum(d[i] for i in A if i in U)
        lower, upper = boot(d, g)
        pairs.append(
            dict(
                left=a,
                right=c,
                shared=len(A),
                tables=len({g[i]["table_hash"] for i in A}),
                nR=len(set(A) & R),
                nU=len(set(A) & U),
                left_only=plus,
                right_only=minus,
                R_net=ri,
                U_net=ui,
                gap=sum(d.values()) / len(A) if A else "",
                ci_lo=lower,
                ci_hi=upper,
            )
        )
    scoring.save(
        O / "pairs.csv",
        pairs,
        (
            "left",
            "right",
            "shared",
            "tables",
            "nR",
            "nU",
            "left_only",
            "right_only",
            "R_net",
            "U_net",
            "gap",
            "ci_lo",
            "ci_hi",
        ),
    )
    paired.sensitivity(O, g)
    paired.one_per_table(O, g)
    paired.by_version(O, g)
    # Match each model's masked outcome mix under exchangeability among solved originals.
    # Permute match / refuse / other flags, never the numerical answers.
    cond = []
    eff = p
    by_model = collections.defaultdict(list)
    for l in eff:
        by_model[l["model"]].append(l)
    for m in rank:
        v = bits[m]
        sr = {i for i in R if v[i]["o"]}
        su = {i for i in U if v[i]["o"]}
        solved = sr | su
        ret = sum(v[i]["r"] for i in solved)
        abst = sum(v[i]["m"] for i in solved)
        correct = sum(joint(v[i], i) for i in solved)
        expected = (len(sr) * ret + len(su) * abst) / len(solved) if solved else None
        cond.append(
            dict(
                model=m,
                O=len(solved),
                O_R=len(sr),
                O_U=len(su),
                returns=ret,
                abstentions=abst,
                C=correct,
                expected=round(expected, 3) if solved else "",
                gain_pp=round(100 * (correct - expected) / len(solved), 3) if solved else "",
            )
        )
    save("allocation.csv", cond)
    tab = []
    names = ["none", "percent", "scale", "precision", "list", "direction"]
    for feature in names:
        for m in rank:
            x = collections.defaultdict(list)
            for t in by_model[m]:
                z = int(
                    scoring.match(t["final"], u[int(t["index0"])], t["view"] == "switch", feature)
                )
                x[int(t["index0"])].append(z)
            assert all(len(z) == 5 for z in x.values())

            def t(i):
                return x[i][4] if i in R else bits[m][i]["m"]

            tab.append(
                dict(
                    disabled=feature,
                    model=m,
                    O=sum(x[i][0] for i in P),
                    C=sum(x[i][0] * t(i) for i in P),
                    GE=sum(math.prod(x[i][:4]) * t(i) for i in P),
                    B=sum(math.prod(x[i][:4]) for i in G),
                )
            )
    save("sensitivity.csv", tab)

    print(f"Scored {len(p):,} answers from {len(mset)} model(s). Results in {O}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-root",
        type=Path,
        default=ROOT,
        help="Dataset directory containing data/ and benchmarks/",
    )
    ap.add_argument("--out", type=Path, help="Destination directory for generated results")
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--raw", type=Path, help="Directory containing MODEL/responses.jsonl")
    source.add_argument("--spans", type=Path, help="Optional extracted answers CSV")
    source.add_argument("--check", action="store_true", help="Check evidence without scoring")
    args = ap.parse_args()
    data = args.data_root.resolve()
    dest = (args.out or (args.raw / "replay" if args.raw else Path("results"))).resolve()
    if dest.is_relative_to(data / "data") or dest.is_relative_to(data / "benchmarks"):
        ap.error("Keep output separate from the input data.")
    if args.raw is not None and not args.raw.is_dir():
        ap.error("Prediction directory does not exist")
    archive = data / "data/spans.csv"
    spans = args.spans
    if args.raw is None and not args.check and spans is None and archive.is_file():
        spans = archive
    if spans is not None and not spans.is_file():
        ap.error("Missing input CSV")
    study(data, args.raw, spans, dest)
