"""Typed comparison for the EviTab reference answers. Preserve numerical scale."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

_ACCOUNTING = re.compile(
    r"^\((?:US\$|C\$|\$)?\s*\d{1,3}(?:,\d{3})+(?:\.\d+)?\)$|^\((?:US\$|C\$|\$)?\s*\d+(?:\.\d+)?\)$"
)
_NUMBER = re.compile(
    r"^[+-]?(?:US\$|C\$|\$)\s*\d{1,3}(?:,\d{3})+(?:\.\d+)?%?$"
    r"|^[+-]?(?:US\$|C\$|\$)\s*\d+(?:\.\d+)?%?$"
    r"|^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?$"
    r"|^[+-]?\d+(?:\.\d+)?%?$"
)
_UNIT_SCALE = re.compile(r"^(?:US\$|C\$|\$)\s*0{3,}$", re.I)
_DATE = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4}$")
_RANGE = re.compile(r"^[+-]?\d[\d,]*(?:\.\d+)?\s+-\s+[+-]?\d[\d,]*(?:\.\d+)?%?$")
_YEAR = re.compile(r"^(?:19|20)\d{2}$")


@dataclass(frozen=True)
class TypedValue:
    kind: str
    number: Decimal | None
    text: str
    items: tuple[str, ...] = ()
    scale: str = "unit"

    @property
    def mutable_numeric(self) -> bool:
        return self.kind in {"number", "currency", "percentage"} and self.number is not None


def _decimal(token: str) -> Decimal:
    cleaned = (
        token.replace(",", "")
        .replace("US$", "")
        .replace("C$", "")
        .replace("$", "")
        .replace(" ", "")
        .strip()
    )
    try:
        return Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValueError(cleaned) from exc


def parse_typed_cell(text: str) -> TypedValue:
    raw = "" if text is None else str(text).strip()
    if raw == "":
        return TypedValue("insufficient", None, "", scale="empty")
    if _UNIT_SCALE.fullmatch(raw):
        return TypedValue("text", None, raw, items=(raw,), scale="unit_label")
    if _DATE.fullmatch(raw):
        return TypedValue("span", None, raw, scale="date")
    if _RANGE.fullmatch(raw):
        return TypedValue("span", None, raw, scale="range")
    if _YEAR.fullmatch(raw):
        return TypedValue("year", Decimal(raw), raw, scale="year")
    if _ACCOUNTING.fullmatch(raw):
        inner = raw[1:-1]
        kind = "currency" if "$" in inner else "number"
        try:
            return TypedValue(kind, -_decimal(inner), raw, scale="unit")
        except ValueError:
            return TypedValue("text", None, raw, items=(raw,), scale="label")
    if _NUMBER.fullmatch(raw):
        percent = raw.endswith("%")
        kind = "percentage" if percent else "currency" if "$" in raw else "number"
        token = raw[:-1] if percent else raw
        try:
            return TypedValue(
                kind, _decimal(token), raw, scale="percent_points" if percent else "unit"
            )
        except ValueError:
            return TypedValue("text", None, raw, items=(raw,), scale="label")
    return TypedValue("text", None, raw, items=(raw,), scale="label")


def parse_answer(text: str) -> TypedValue:
    raw = "" if text is None else str(text).strip()
    if raw.startswith("[") and raw.endswith("]"):
        try:
            loaded = ast.literal_eval(raw)
        except (SyntaxError, ValueError):
            loaded = None
        if isinstance(loaded, list):
            items = tuple("" if item is None else str(item) for item in loaded)
            return TypedValue("list", None, raw, items=items, scale="label")
    lowered = raw.lower()
    if lowered in {"yes", "no"}:
        return TypedValue("boolean", None, lowered, scale="boolean")
    if lowered in {"insufficient", "insufficient_evidence"}:
        return TypedValue("insufficient", None, lowered, scale="empty")
    return parse_typed_cell(raw)


def _quantum(text: str) -> Decimal:
    token = text.strip().strip("%").replace(",", "")
    token = (
        token.replace("US$", "")
        .replace("C$", "")
        .replace("$", "")
        .replace("(", "")
        .replace(")", "")
    )
    if token.startswith("+") or token.startswith("-"):
        token = token[1:]
    if "." not in token:
        return Decimal("0")
    places = len(token.split(".", 1)[1])
    return Decimal("1").scaleb(-places)


def typed_equal(predicted: TypedValue, gold: TypedValue) -> bool:
    """Return whether two typed values match without scale guessing."""
    if predicted.kind != gold.kind:
        return False
    if predicted.kind == "list":
        return predicted.items == gold.items
    if predicted.kind == "boolean":
        return predicted.text == gold.text
    if predicted.kind in {"text", "span"}:
        return " ".join(predicted.text.split()) == " ".join(gold.text.split())
    if predicted.kind == "insufficient":
        return True
    if predicted.number is None or gold.number is None:
        return False
    return abs(predicted.number - gold.number) <= _quantum(gold.text)


def answers_match_typed(predicted, gold) -> bool:
    if isinstance(predicted, TypedValue):
        pred = predicted
    else:
        pred = parse_answer("" if predicted is None else str(predicted))
    return typed_equal(pred, parse_answer("" if gold is None else str(gold)))
