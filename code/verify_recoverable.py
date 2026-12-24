"""Check formulas against the visible cells of the masked table."""

import ast
import hashlib
import json
import operator
import re
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path


def require(test, message):
    if not test:
        raise ValueError(message)


def quantity(raw):
    # A negative and its matching parenthesized magnitude occur together in FinQA.
    token = re.sub(r"[,\s$]", "", raw)
    duplicate = re.fullmatch(r"-(\d+(?:\.\d+)?)\(\1\)", token)
    if duplicate:
        return -Decimal(duplicate[1])
    if token.startswith("(") and token.endswith(")"):
        token = "-" + token[1:-1]
    require(
        re.fullmatch(r"[+-]?\d+(?:\.\d+)?", token), "Missing amount or unsupported notation " + raw
    )
    return Decimal(token)


def calculate(expr, group):
    # A,B,... denote columns 0,1,... . Row numbers include the header and begin at 0.
    terms = {}

    def walk(node):
        if isinstance(node, ast.Constant):
            require(type(node.value) is int and node.value in {1, 2, 3, 100}, "Invalid constant")
            return Decimal(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in {ast.Add, ast.Sub, ast.Mult, ast.Div}:
            fn = {
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Mult: operator.mul,
                ast.Div: operator.truediv,
            }[type(node.op)]
            return fn(walk(node.left), walk(node.right))
        require(
            isinstance(node, ast.Name) and re.fullmatch(r"[A-Z][0-9]+", node.id), "Invalid operand"
        )
        r, c = int(node.id[1:]), ord(node.id[0]) - 65
        key = f"cell_r{r}_c{c}"
        require(key not in group["mask_cells"], "Masked input " + key)
        raw = group["grid"][r][c]
        terms[node.id] = {"cell": key, "visible_text": raw}
        return quantity(raw)

    value = walk(ast.parse(expr, mode="eval").body)
    require(bool(terms), "No visible cells")
    return value, terms


def witness(i, group, expr, explanation):
    value, inputs = calculate(expr, group)
    target = group["original_answer"]
    expected = Decimal(target.rstrip("%"))
    places = max(0, -expected.as_tuple().exponent)
    val = value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    require(val == expected, f"{i} derived {value}, target {target}")
    require((val == value) or ("100" in expr or expr.endswith("/3")), f"{i} unsupported rounding")
    return dict(
        index0=i,
        anchor_id=group["anchor_id"],
        stop_sha256=group["views"]["stop"]["sha256"],
        status="recoverable",
        formula=expr,
        inputs=inputs,
        reason=explanation,
        before_rounding=str(value),
        decimal_places=places,
        original_answer=target,
    )


def check(manifest, ledger):
    groups = [json.loads(r) for r in Path(manifest).read_text(encoding="utf-8").splitlines()]
    ids = set()
    tables = set()
    sources = Counter()
    for line in Path(ledger).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        i = row["index0"]
        require(0 <= i < len(groups) and i not in ids, "Index mismatch")
        ids.add(i)
        group = groups[i]
        tables.add(group["table_hash"])
        sources[group["source_dataset"]] += 1
        require(witness(i, group, row["formula"], row["reason"]) == row, f"Record mismatch at {i}")
        path = Path(manifest).parent / group["views"]["stop"]["path"]
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == row["stop_sha256"],
            "Mask image mismatch",
        )
    print(f"{len(ids)} equations on {len(tables)} source tables verified", dict(sources))
