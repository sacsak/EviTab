"""Extract answers, normalize units and score the five Main296 views."""

import ast
import csv
import re
from decimal import Decimal as D
from functools import lru_cache

import evaluate

UNITS = {"thousand": 1000, "million": 10**6, "billion": 10**9, "unit": 1}
SCALE = {"k": "thousand", "mn": "million", "m": "million", "b": "billion", "bn": "billion"}
SUFFIX = re.compile(r"\s*(thousands?|millions?|billions?|mn|bn|k|m|b)\s*$", re.I)
PCT = re.compile(r"\s*(%|per\s*cent|percentage\s+points?|pp)$", re.I)
NUM = re.compile(r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)")
SEP = re.compile(r"\s*;\s*|,\s+(?:and\s+)?|\s+and\s+", re.I)
TAG = re.compile(r"FINAL\s*:[ \t]*(.*)$", re.I | re.M)


def span(text):
    """Only a marked answer or a standalone refusal."""
    matches = TAG.findall(text)
    if matches:
        s = (
            re.sub(r"</?answer>", "", matches[-1], flags=re.I)
            .strip()
            .strip(chr(96))
            .strip()
            .strip("\"'")
            .strip()
        )
        return s.rstrip(".").strip()
    return "ABSTAIN" if evaluate.is_abstain(text) else ""


@lru_cache(None)
def number(t, allow_direction=True):
    s = t.strip().replace("−", "-")
    direction = None
    if allow_direction:
        d = re.fullmatch(
            r"(?:(increase|decrease)d?\s+(?:of|by)\s+(.+)|(.+?)\s+(increase|decrease))",
            s,
            flags=re.I,
        )
        if d:
            direction = (d[1] or d[4]).lower()
            s = (d[2] or d[3]).strip()
    s = re.sub(r"\s+(?:USD|dollars?)$", "", s, flags=re.I)
    s = re.sub(r"^USD\s+", "", s, flags=re.I)
    pc = PCT.search(s)
    if pc:
        s = s[: pc.start()].strip()
    suffix = SUFFIX.search(s)
    unit = None
    if suffix:
        if pc:
            return None
        u = suffix[1].lower().rstrip("s")
        unit = SCALE.get(u, u)
        s = s[: suffix.start()].strip()
    if len(s) > 90:
        return None
    s = re.sub(r"^([+-]?)\s*(?:US\$|C\$|\$|£|€)\s*", r"\1", s, flags=re.I)
    if s[:1] == "(" and s[-1:] == ")":
        s = "-" + s[1:-1].strip().lstrip("$").strip()
    if not NUM.fullmatch(s):
        return None
    value = D(s.replace(",", ""))
    if direction == "increase" and value < 0:
        return None
    if direction == "decrease":
        if s.startswith("+"):
            return None
        value = -abs(value)
    return value, bool(pc), unit


def sequence(s):
    if s[:1] == "[" and s[-1:] == "]":
        if len(s) > 1000:
            return []
        try:
            a = ast.literal_eval(s)
        except (ValueError, SyntaxError, RecursionError):
            return []
        if not isinstance(a, list) or not all(type(x) in (str, int, float) for x in a):
            return []
        return list(map(str, a))
    return SEP.split(s.strip())


def scalar(pred, ref, rule, sw, disabled="", listed=False):
    gold = number(ref)
    p = number(pred, disabled != "direction")
    if not p or not gold:
        return False
    value, pct, unit = p
    y, gpct, _ = gold
    factor = D(rule["switch_multiplier"]) if sw else D(1)
    expected = rule["unit"]
    if expected == "percent":
        if unit:
            return False
        if disabled == "percent":
            if pct != gpct:
                return False
        else:
            y *= factor
    elif pct:
        if expected != "ratio" or disabled == "percent" or unit:
            return False
        value /= D(100)
    elif unit:
        if disabled == "scale" or expected not in UNITS:
            return False
        value *= D(UNITS[unit]) / UNITS[expected]
    if listed:
        return value == y
    tol = D(0)
    if "." in ref:
        tol = D(".005")
        if not sw and rule["anchor_id"].startswith("finqa__"):
            tol = max(tol, D(".5") * D(10) ** y.as_tuple().exponent)
    elif not sw and gpct:
        tol = D(".5")
    if disabled == "precision" and sw and re.fullmatch(r"[+-]?\d+\.\d{7,}", ref):
        tol = D(1).scaleb(gold[0].as_tuple().exponent) * factor
    return abs(y - value) <= tol


def match(ans, rule, sw=False, disabled=""):
    gold = rule["switch_target" if sw else "original_target"]
    if not ans or evaluate.is_abstain(ans):
        return False
    if gold.startswith("["):
        if disabled == "list":
            return evaluate.answers_match(ans, gold)
        a, b = sequence(re.sub(r",?\s+respectively$", "", ans, flags=re.I)), sequence(gold)
        return len(a) == len(b) > 0 and all(
            scalar(v, t, rule, sw, disabled, True) for v, t in zip(a, b)
        )
    return scalar(ans, gold, rule, sw, disabled)


def records(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(path, rows, fieldnames=None):
    """Write a complete CSV, including headers for an empty result set."""
    if fieldnames is None:
        fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def collect(raw, groups):
    for f in sorted(raw.glob("*/responses.jsonl")):
        m = f.parent.name
        p = evaluate.read_predictions(f, groups)
        for i, x in enumerate(groups):
            for k in evaluate.VIEWS:
                rawtext = p[evaluate.sample_id(x, k)]
                yield dict(
                    model=m,
                    index0=i,
                    view=k,
                    final=span(rawtext),
                    legacy=evaluate.extract_final(rawtext),
                )


def replay(rules, spans, folder):
    if not rules or not spans or any(r["index0"] != str(i) for i, r in enumerate(rules)):
        raise ValueError("missing records or invalid target order")
    if len({r["anchor_id"] for r in rules}) != len(rules):
        raise ValueError("duplicate targets")
    rows = {}
    effects = []
    for line in spans:
        m = line["model"]
        i = int(line["index0"])
        v = evaluate.VIEWS.index(line["view"])
        if not 0 <= i < len(rules):
            raise ValueError("index out of range")
        rule = rules[i]
        a = line["final"]
        sw = v == 3
        k = "ondsr"[v]
        gold = rule["switch_target" if sw else "original_target"]
        b = rows.setdefault((m, i), dict(model=m, index0=i))
        if k in b:
            raise ValueError("duplicate response")
        b[k] = int(match(a, rule, sw))
        if k == "r":
            b["m"] = int(evaluate.is_abstain(a))
        oldhit = int(evaluate.answers_match(line["legacy"], gold))
        z = dict(model=m, index0=i, view=line["view"], now=b[k], legacy_same_target=oldhit)
        for name in ("list", "precision", "percent", "scale", "direction"):
            z["needs_" + name] = int(b[k] and not match(a, rule, sw, name))
        effects.append(z)
    if any(not all(l in row for l in "ondsmr") for row in rows.values()):
        raise ValueError("missing views")
    if any(sum(m == model for m, i in rows) != len(rules) for model in {m for m, i in rows}):
        raise ValueError("missing items")
    folder.mkdir(parents=True, exist_ok=True)
    save(
        folder / "bits.csv",
        [{k: r[k] for k in "model index0 o n d s m r".split()} for r in rows.values()],
    )
    save(folder / "effects.csv", effects)
    return effects
