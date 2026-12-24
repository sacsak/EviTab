"""Exact sensitivity to taking one commonly solved question per table."""

from collections import Counter, defaultdict
from itertools import combinations

from scoring import records, save

HEAD = (
    "left",
    "right",
    "stratum",
    "questions",
    "tables",
    "left_only",
    "right_only",
    "min_net",
    "max_net",
    "mean_gap_pp",
    "choice_count",
    "min_after10",
    "max_after10",
    "changes_against_left",
    "changes_against_right",
)


def summarize(answers):
    if not answers:
        return ("", "", "", 0)
    lo = hi = 0
    count = 1
    total = 0.0
    for v in answers.values():
        lo += min(v)
        hi += max(v)
        count *= len(v)
        total += sum(v) / len(v)
    return lo, hi, round(100 * total / len(answers), 6), count


def stress(table_options):
    """One question per table and up to k adverse R/U reversals on chosen rows.
    A choice and a reversal can be optimized together within each table.
    For the reverse direction negate both credits. A zero count means that
    at least one set of representatives already ties or favors the opponent.
    """
    if not table_options:
        return ("", "", "", "")

    def worst(sign):
        lead = 0
        drops = []
        for opts in table_options.values():
            current = min(sign * a for a, b in opts)
            flipped = min(sign * b for a, b in opts)
            lead += current
            drops.append(max(0, current - flipped))
        drops.sort(reverse=True)
        count = (
            0
            if lead <= 0
            else next((k for k in range(1, len(drops) + 1) if sum(drops[:k]) >= lead), "never")
        )
        return lead - sum(drops[:10]), count

    lo, c_left = worst(1)
    hi, c_right = worst(-1)
    return lo, -hi, c_left, c_right


def one_per_table(folder, groups):
    masks = records(folder / "mask_targets.csv")
    kind = {int(x["index0"]): x["state"] for x in masks if x["state"] in ("R", "U")}
    models = defaultdict(dict)
    for line in records(folder / "bits.csv"):
        models.setdefault(line["model"], {})
        d = models[line["model"]]
        i = int(line["index0"])
        if i in kind and line["o"] == "1":
            d[i] = tuple(int(line[k]) for k in ("rm" if kind[i] == "R" else "mr"))
    results = []
    for a, b in combinations(sorted(models), 2):
        x, y = models[a], models[b]
        common = sorted(x.keys() & y.keys())
        for key in ["all", "finqa", "tatqa", "R", "U"]:
            by_table = defaultdict(list)
            options = defaultdict(list)
            for i in common:
                if key in ("all", groups[i]["source_dataset"], kind[i]):
                    t = groups[i]["table_hash"]
                    val = tuple(l - r for l, r in zip(x[i], y[i]))
                    by_table[t].append(val[0])
                    options[t].append(val)
            delta = [z for v in by_table.values() for z in v]
            metrics = [
                a,
                b,
                key,
                len(delta),
                len(by_table),
                delta.count(1),
                delta.count(-1),
                *summarize(by_table),
                *stress(options),
            ]
            results.append(dict(zip(HEAD, metrics)))
    save(folder / "one_per_table.csv", results, HEAD)


def sensitivity(folder, g):
    mask = {int(x["index0"]): x["state"] for x in records(folder / "mask_targets.csv")}
    old = Counter(
        (
            mask[i],
            "new" if x["mask_changed"] or x["question_changed"] else x["previous_mask_assessment"],
        )
        for i, x in enumerate(g)
    )
    save(
        folder / "lineage.csv", [dict(state=k, history=h, N=n) for (k, h), n in sorted(old.items())]
    )
    rows = defaultdict(dict)
    prof = []
    for x in records(folder / "bits.csv"):
        i = int(x["index0"])
        if mask[i] != "unresolved":
            rows[x["model"]][i] = {k: int(x[k]) for k in "ondsmr"}
    pairs = []
    for m, v in rows.items():
        c = Counter()
        for i, x in v.items():
            r = mask[i] == "R"
            c["O"] += x["o"]
            c["C"] += x["o"] * (x["r"] if r else x["m"])
            c["GE"] += x["o"] * x["n"] * x["d"] * x["s"] * (x["r"] if r else x["m"])
            c["always_refuse"] += int(not r) * x["o"]
            c["always_copy"] += int(r) * x["o"]
            if r:
                c["lost"] += x["o"] * x["n"] * x["d"] * x["s"] * x["m"]
                c["gained"] += x["o"] * x["n"] * x["d"] * x["s"] * x["r"]
        prof.append(
            dict(
                model=m,
                **{
                    k: c[k]
                    for k in ["O", "C", "always_refuse", "always_copy", "GE", "gained", "lost"]
                },
            )
        )
    save(folder / "policies.csv", prof)
    for m, n in combinations(rows, 2):
        v, w = rows[m], rows[n]
        ids = [i for i in v if v[i]["o"] and w[i]["o"]]

        def h(i, flip):
            k = "r" if (mask[i] == "R") != flip else "m"
            return v[i][k] - w[i][k]

        gap = sum(h(i, False) for i in ids)
        delta = sorted(
            [(1 if gap >= 0 else -1) * (h(i, False) - h(i, True)) for i in ids], reverse=True
        )
        good = [e for e in delta if e > 0]
        least = next((k for k in range(len(good) + 1) if sum(good[:k]) >= abs(gap)), "never")
        pairs.append(
            dict(
                first=m,
                second=n,
                shared=len(ids),
                gap=gap,
                adverse2=good.count(2),
                adverse1=good.count(1),
                margin5=abs(gap) - sum(good[:5]),
                margin10=abs(gap) - sum(good[:10]),
                margin20=abs(gap) - sum(good[:20]),
                min_relabels_to_tie_or_pass=least if ids else "",
            )
        )
    save(
        folder / "label_stress.csv",
        pairs,
        (
            "first",
            "second",
            "shared",
            "gap",
            "adverse2",
            "adverse1",
            "margin5",
            "margin10",
            "margin20",
            "min_relabels_to_tie_or_pass",
        ),
    )


def by_version(folder, groups):
    """Stratify joint original successes by whether a question or mask changed."""
    kind = {
        int(r["index0"]): r["state"]
        for r in records(folder / "mask_targets.csv")
        if r["state"] in ("R", "U")
    }
    models = defaultdict(dict)
    for r in records(folder / "bits.csv"):
        models[r["model"]][int(r["index0"])] = r
    strata = defaultdict(list)
    for i in kind:
        changed = groups[i]["question_changed"] or groups[i]["mask_changed"]
        strata["changed" if changed else "unchanged"].append(i)
    fields = [
        "left",
        "right",
        "question_or_mask",
        "eligible",
        "both_originals_correct",
        "left_only",
        "right_only",
        "both",
        "neither",
    ]
    rows = []
    for a, b in combinations(sorted(models), 2):
        for k, indices in sorted(strata.items(), reverse=True):
            tally = Counter()
            for i in indices:
                x, y = models[a][i], models[b][i]
                if x["o"] == y["o"] == "1":
                    field = "r" if kind[i] == "R" else "m"
                    tally[int(x[field]), int(y[field])] += 1
            rows.append(
                dict(
                    zip(
                        fields,
                        [
                            a,
                            b,
                            k,
                            len(indices),
                            sum(tally.values()),
                            tally[1, 0],
                            tally[0, 1],
                            tally[1, 1],
                            tally[0, 0],
                        ],
                    )
                )
            )
    save(folder / "paired_by_version.csv", rows, fields)
