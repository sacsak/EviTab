"""Check printed equalities, residuals and the magnitude of cell edits."""

import csv
import json
import re
from decimal import Decimal as D
from statistics import median

KINDS = ("switch", "distractor")
TOTAL = re.compile(r"\b(?:sub)?total(?:s)?\b", re.I)


def position(name):
    return tuple(map(int, re.fullmatch(r"cell_r(\d+)_c(\d+)", name).groups()))


def label(p):
    return "r%dc%d" % p


def value(raw, allow_dash=False):
    token = re.sub(r"[\s,$%]", "", raw).replace("−", "-")
    if token in ("–", "—", "-", "―"):
        return D(0) if allow_dash else None
    if token.startswith("(") and token.endswith(")"):
        token = "-" + token[1:-1]
    token = re.sub(r"^(-[0-9.]+)\([0-9.]+\)$", r"\1", token)
    if re.fullmatch(r"-?(?:\d+(?:\.\d*)?|\.\d+)", token):
        return D(token)
    return None


def unit(x):
    return D(10) ** x.as_tuple().exponent


def magnitude(x, key):
    edit = x[key + "_edit"]
    i, j = p = position(edit["cell_id"])
    a = x["grid"][i][j]
    b = edit["new_text"]
    old = value(a)
    new = value(b)
    if old is None or new is None:
        raise ValueError((x["anchor_id"], a, b))
    delta = abs(old - new)
    return dict(
        cell=label(p),
        old=a,
        new=b,
        unit=unit(old),
        abs_delta=delta,
        steps=delta / unit(old),
        rel_delta=delta / abs(old) if old else None,
    )


def lines(grid):
    """Total/subtotal in a first-column stub or in the first three header rows."""
    for r, row in enumerate(grid):
        if TOTAL.search(row[0]):
            for c in range(1, len(row)):
                for sign in (-1, 1):
                    side = [(j, c) for j in range(r + sign, len(grid) if sign == 1 else -1, sign)]
                    yield (r, c), side, (r, 0), False
        if r < 3:
            for c, header in enumerate(row[1:], 1):
                if TOTAL.search(header):
                    for j in range(r + 1, len(grid)):
                        for sign in (-1, 1):
                            side = [
                                (j, k)
                                for k in range(c + sign, len(grid[j]) if sign == 1 else 0, sign)
                            ]
                            yield (j, c), side, (r, c), True


def identities(grid, allow_dash):
    """Vertical spans may abut either side. Horizontal spans reach a table edge."""
    vals = {
        (r, c): value(raw, allow_dash) for r, row in enumerate(grid) for c, raw in enumerate(row)
    }
    for total, side, title, horizontal in lines(grid):
        if vals[total] is None:
            continue
        parts = []
        for point in side:
            if vals[point] is None:
                break
            parts.append(point)
            if len(parts) < 2 or (horizontal and len(parts) != len(side)):
                continue
            if any(vals[j] for j in parts) and sum(vals[j] for j in parts) == vals[total]:
                yield total, tuple(sorted(parts)), title, vals


def group_audit(row, index, allow_dash):
    grid = row["grid"]
    edits = {key: position(row[key + "_edit"]["cell_id"]) for key in KINDS}
    mask = {position(c) for c in row["mask_cells"]}
    recovered = set()
    hits = set()
    wide = set()
    log = []
    for t, parts, title, vals in identities(grid, allow_dash):
        cells = {t, *parts}
        hidden = cells & mask
        affected = [k for k, point in edits.items() if point in cells]
        if not affected and not hidden:
            continue
        record = dict(
            index0=index,
            anchor_id=row["anchor_id"],
            policy="dash_zero" if allow_dash else "strict",
            label_cell=label(title),
            label_text=grid[title[0]][title[1]],
            total=label(t),
            total_value=str(vals[t]),
            terms=[label(c) for c in parts],
            term_values=[str(vals[c]) for c in parts],
            hidden=[label(c) for c in sorted(hidden)],
        )
        # Reconstruction uses only visible values from this one equation.
        # Discovery and verification use the corresponding unmasked table.
        if len(hidden) == 1:
            target = next(iter(hidden))
            if target == t:
                predicted = sum(vals[c] for c in parts)
            else:
                predicted = vals[t] - sum(vals[c] for c in parts if c != target)
            assert predicted == vals[target]
            recovered.add(target)
            record["direct_solution"] = {label(target): str(predicted)}
        for key in affected:
            delta = value(row[key + "_edit"]["new_text"])
            before = vals[edits[key]]
            residual = (delta - before) * (1 if edits[key] == t else -1)
            if not residual:
                continue
            hits.add(key)
            radius = sum(unit(delta if c == edits[key] else vals[c]) for c in cells) / 2
            if abs(residual) > radius:
                wide.add(key)
            record[key] = dict(
                total_less_parts=str(residual),
                rounding_radius=str(radius),
                exceeds_radius=abs(residual) > radius,
            )
        log.append(record)
    flags = {
        "switch_break": int("switch" in hits),
        "distractor_break": int("distractor" in hits),
        "either_break": int(bool(hits)),
        "both_break": int(len(hits) == 2),
        "switch_over_radius": int("switch" in wide),
        "distractor_over_radius": int("distractor" in wide),
        "direct_all": int(bool(mask) and mask == recovered),
    }
    return flags, log


def run(rows, dest):
    dest.mkdir(parents=True, exist_ok=True)
    groups = []
    with (dest / "total_witnesses.jsonl").open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            rec = dict(index0=i, anchor_id=row["anchor_id"])
            for key in KINDS:
                rec.update({key + "_" + k: v for k, v in magnitude(row, key).items()})
            for dash in (False, True):
                flags, log = group_audit(row, i, dash)
                for k, v in flags.items():
                    rec[("dash_zero_" if dash else "") + k] = v
                for item in log:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            groups.append(rec)
    with (dest / "edit_audit.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=groups[0].keys())
        writer.writeheader()
        writer.writerows(groups)
    summary = {"n": len(rows)}
    for metric in ("abs_delta", "steps", "rel_delta"):
        pairs = [(r["switch_" + metric], r["distractor_" + metric]) for r in groups]
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
        summary[metric] = dict(
            n=len(pairs),
            medians=[str(median(seq)) for seq in zip(*pairs)],
            switch_smaller=sum(a < b for a, b in pairs),
            equal=sum(a == b for a, b in pairs),
            switch_larger=sum(a > b for a, b in pairs),
        )
    for key in KINDS:
        summary[key + "_one_step"] = sum(r[key + "_steps"] == 1 for r in groups)
    for k in groups[0]:
        if k.endswith(("_break", "_radius", "_all")):
            summary[k] = sum(r[k] for r in groups)
    (dest / "edit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
