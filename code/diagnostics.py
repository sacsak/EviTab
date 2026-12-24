"""Extract paper diagnostics from audited units and compact final spans."""

import json
from collections import Counter
from decimal import Decimal as D

import evaluate
from scoring import NUM, SUFFIX, UNITS, match, number, save


def measure(rules, spans):
    out = Counter()
    saved = []
    for x in spans:
        if x["view"] == "stop":
            continue
        r = rules[int(x["index0"])]
        sw = x["view"] == "switch"
        ans, ref = x["legacy"], r["switch_target" if sw else "original_target"]
        base = evaluate.answers_match(ans, ref)
        score = match(x["final"], r, sw)
        missing_pct = missing_scale = False
        if not base:
            # Single-change counterfactuals. No new tolerance, extraction or syntax allowed.
            if (
                r["unit"] == "percent"
                and (not sw or r["switch_multiplier"] == "1")
                and not ref.startswith("[")
            ):
                if ref.endswith("%") and not ans.endswith("%"):
                    missing_pct = evaluate.answers_match(ans + "%", ref)
                elif ans.endswith("%") and not ref.endswith("%"):
                    missing_pct = evaluate.answers_match(ans[:-1].strip(), ref)
            val = number(ans, False)
            if val and val[2] and r["unit"] in UNITS and not ref.startswith("["):
                # Change only the explicit magnitude. Leave any currency and other tokens intact.
                if SUFFIX.search(ans):
                    bare = SUFFIX.sub("", ans).strip()
                    nm = NUM.search(bare)
                    if nm:
                        converted = D(nm[0].replace(",", "")) * D(UNITS[val[2]]) / UNITS[r["unit"]]
                        candidate = bare[: nm.start()] + format(converted, "f") + bare[nm.end() :]
                        missing_scale = evaluate.answers_match(candidate, ref)
        out.update(
            dict(
                n=1,
                old=int(base),
                now=int(score),
                gained=int(score and not base),
                lost=int(base and not score),
                percent_only=int(missing_pct),
                scale_only=int(missing_scale),
                percent_only_now_hit=int(missing_pct and score),
                scale_only_now_hit=int(missing_scale and score),
            )
        )
        saved.append(
            dict(
                model=x["model"],
                index0=x["index0"],
                view=x["view"],
                pct_toggle_only=int(missing_pct),
                scale_conversion_only=int(missing_scale),
                hit=int(score),
            )
        )
    return out, saved


def ablation(rules, spans):
    groups = {}
    for x in spans:
        i = int(x["index0"])
        groups.setdefault((x["model"], i), {})[x["view"]] = x["final"]
    for disabled in ["", "percent", "scale", "precision", "list", "direction"]:
        counts = {}
        for (model, i), v in groups.items():
            o, n, d, s, r = [
                int(match(v[c], rules[i], c == "switch", disabled)) for c in evaluate.VIEWS
            ]
            b = o * n * d * s
            m = int(evaluate.is_abstain(v["stop"]))
            counts.setdefault(model, Counter()).update(
                N=1, O=o, Stay=o * (n + d), Switch=o * s, B=b, M=m, G=b * m, MaskAnswer=b * r
            )
        total = Counter()
        for counter in counts.values():
            total.update(counter)
        for model, c in [*counts.items(), ("ALL", total)]:
            yield dict(disabled=disabled or "none", model=model, **c)


def summarize(rules, spans, folder):
    n, rows = measure(rules, spans)
    save(folder / "syntax_only.csv", rows)
    save(folder / "ablations.csv", list(ablation(rules, spans)))
    print(json.dumps(n, sort_keys=True))


def overlap(rules):
    for rule in rules:
        if rule["original_target"].startswith("["):
            continue
        a, b = rule["original_target"], rule["switch_target"]
        y, pct, _ = number(a)
        z = number(b)[0] * D(rule["switch_multiplier"])
        ta = D(".005") if "." in a else D(".5") if pct else D("0")
        if "." in a and rule["anchor_id"].startswith("finqa__"):
            ta = max(ta, D(".5") * D(10) ** y.as_tuple().exponent)
        tb = D(".005") if "." in b else D(0)
        if abs(y - z) <= ta + tb:
            yield dict(
                index0=rule["index0"],
                anchor_id=rule["anchor_id"],
                original=y,
                switch=z,
                lower=max(y - ta, z - tb),
                upper=min(y + ta, z + tb),
            )


def crossing(rules, sp):
    orig = {(r["model"], r["index0"]): r["final"] for r in sp if r["view"] == "original"}
    for x in sp:
        i = int(x["index0"])
        if (
            x["view"] == "switch"
            and match(x["final"], rules[i], True)
            and match(x["final"], rules[i], False)
        ):
            yield dict(
                index0=i, model=x["model"], orig=orig[x["model"], x["index0"]], sw=x["final"]
            )


def check_boundary(rules, spans, folder):
    """The overlap is reference-only. Crossings depend on the active predictions."""
    save(
        folder / "overlap.csv",
        overlap(rules),
        ("index0", "anchor_id", "original", "switch", "lower", "upper"),
    )
    save(folder / "cross.csv", crossing(rules, spans), ("index0", "model", "orig", "sw"))
