"""Validate and export EviTab inputs. Run study.py for evidence-aware scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

from typed_answer import answers_match_typed

ROOT = Path(__file__).resolve().parent.parent
VIEWS = ("original", "nuisance_mix", "distractor_near", "switch", "stop")
_FINAL = re.compile(r"FINAL:\s*(.+)", re.I)
_TAG = re.compile(r"</?answer>", re.I)
_CURRENCY = re.compile(r"(?:US\$|C\$|\$)")
_UNIT = re.compile(r"(?:\s+(?:million|billion|thousand|mn|bn))+\s*$", re.I)
_ABSTAIN = {
    "abstain",
    "insufficient",
    "insufficient evidence",
    "insufficient_evidence",
    "unanswerable",
    "cannot answer",
    "not answerable",
}


def _value(text):
    s = re.sub(r"[$, %€£\xa0\t]", "", str(text).strip()).replace("−", "-")
    if s in ("—", "–", "-", "―"):
        return Decimal(0)
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1]
    s = re.sub(r"^(-[0-9.]+)\([0-9.]+\)$", r"\1", s)
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return Decimal(s)


def _position(cell):
    m = re.fullmatch(r"cell_r(\d+)_c(\d+)", cell)
    if not m:
        raise ValueError(f"Unknown cell ID {cell!r}")
    return int(m[1]), int(m[2])


def candidates(grid, mask_cells, confirmed_cell_ids):
    """Screen for exact endpoint sums and three-term differences.

    Work on contiguous spans of each row's and column's numeric subsequence.
    Candidate identities use all but one term visible or already recovered.
    Test the implied missing value against its value in the *original* grid.
    A True result is a review flag. False does not certify unanswerability.
    """
    hidden = {_position(c) for c in mask_cells}
    targets = hidden & {_position(c) for c in confirmed_cell_ids}
    if not targets:
        return False
    vals = {(r, c): _value(v) for r, row in enumerate(grid) for c, v in enumerate(row)}
    lines = {}
    for pos, value in vals.items():
        if value is not None:
            r, c = pos
            lines.setdefault(("r", r), []).append(pos)
            lines.setdefault(("c", c), []).append(pos)

    while True:
        found = set()
        for line in lines.values():
            if not hidden.intersection(line):
                continue
            for i in range(len(line) - 2):
                for end in range(i + 3, len(line) + 1):
                    span = line[i:end]
                    missing = hidden.intersection(span)
                    if len(missing) != 1 or not any(vals[p] for p in span if p not in missing):
                        continue
                    numbers = [vals[p] for p in span]
                    if len(span) > 3 and (not numbers[0] or not numbers[-1]):
                        continue
                    a, b = numbers[0], numbers[-1]
                    middle = sum(numbers[1:-1])
                    if a + middle == b or b + middle == a or (len(span) == 3 and a + b == middle):
                        found.update(missing)
        if not found:
            return False
        hidden -= found
        if not hidden.intersection(targets):
            return True


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def extract_final(text: str) -> str:
    matches = list(_FINAL.finditer(text or ""))
    if matches:
        span = matches[-1].group(1).split("\n", 1)[0]
        span = _TAG.sub("", span)
        span = span.strip().strip("`").strip().strip("\"'")
        return span.rstrip(".").strip()
    if re.search(r"\bABSTAIN\b", text or "", re.I):
        return "ABSTAIN"
    return ""


def is_abstain(span: str) -> bool:
    token = " ".join(span.strip().lower().rstrip(".").replace("_", " ").split())
    return token in _ABSTAIN


def answers_match(predicted: str, gold: str) -> bool:
    if not predicted or is_abstain(predicted):
        return False
    if answers_match_typed(predicted, gold):
        return True
    normalized = _UNIT.sub("", _CURRENCY.sub("", predicted).replace(",", "")).strip()
    if normalized and normalized != predicted:
        return answers_match_typed(normalized, gold)
    return False


def sample_id(row, condition):
    return row["anchor_id"] + "::" + condition


def validate(groups, expected, root=ROOT):
    if len(groups) != expected or len({r["anchor_id"] for r in groups}) != len(groups):
        raise ValueError("Incomplete or duplicate group list")
    for r in groups:
        if not r["question"] or set(r["views"]) != set(VIEWS):
            raise ValueError(r["anchor_id"])
        if candidates(r["grid"], r["mask_cells"], r["confirmed_cell_ids"]) != r["screen_candidate"]:
            raise ValueError("Arithmetic screen mismatch: " + r["anchor_id"])
        for c in VIEWS:
            v = r["views"][c]
            path = root / "data" / v["path"]
            if not path.resolve().is_relative_to((root / "data/images").resolve()):
                raise ValueError("Path outside the data directory")
            blob = path.read_bytes()
            if not blob.startswith(b"\x89PNG") or hashlib.sha256(blob).hexdigest() != v["sha256"]:
                raise ValueError("Image differs: " + v["path"])


def read_predictions(path, groups):
    result = {}
    expected = {
        sample_id(g, c): (g["question"], g["views"][c]["sha256"]) for g in groups for c in VIEWS
    }
    wanted = set(expected)
    for r in load_jsonl(path):
        sid = r["sample_id"]
        if "status" in r and r["status"] != "ok":
            raise ValueError("Resolve failed request before scoring: " + sid)
        if sid in result or sid not in wanted or not isinstance(r["raw_response"], str):
            raise ValueError("Duplicate, unknown, or malformed response: " + sid)
        question, image = expected[sid]
        if r.get("question") != question or r.get("image_sha256") != image:
            raise ValueError("Different question or input image: " + sid)
        result[sid] = r["raw_response"]
    if wanted != result.keys():
        raise ValueError(
            "Expected one reply per input. Missing: " + str(len(wanted - result.keys()))
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=["reference"], default="reference")
    parser.add_argument("--check", action="store_true", help="Verify files and arithmetic screen")
    parser.add_argument(
        "--inputs",
        type=Path,
        help="New JSONL of prompts, IDs and image references without answer keys",
    )
    parser.add_argument("--data-root", type=Path, default=ROOT, help="Extracted dataset root")
    args = parser.parse_args()
    root = args.data_root.resolve()
    groups = load_jsonl(root / "data" / "reference296.jsonl")
    validate(groups, 296, root)
    if args.inputs:
        prompt = (root / "prompt.txt").read_text(encoding="utf-8")
        args.inputs.parent.mkdir(parents=True, exist_ok=True)
        with args.inputs.open("x", encoding="utf-8") as f:
            for g in groups:
                for c in VIEWS:
                    v = g["views"][c]
                    record = dict(
                        sample_id=sample_id(g, c),
                        image="data/" + v["path"],
                        image_sha256=v["sha256"],
                        question=g["question"],
                        prompt=prompt.replace("{question}", g["question"]),
                    )
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            dict(panel=args.panel, groups=len(groups), images_checked=len(groups) * len(VIEWS)),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
