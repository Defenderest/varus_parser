from __future__ import annotations

import math
import re

from .models import Unit

PACK_RE = re.compile(
    r"(?P<qty>\d+(?:[\.,]\d+)?)\s*(?P<unit>кг|kg|гр|г|g|gr|шт|штук|pcs|pc|л|l|мл|ml)\b",
    flags=re.IGNORECASE,
)

MULTIPACK_RE = re.compile(
    r"(?P<count>\d+)\s*(?:шт|штук|pcs|pc)\s*(?:по|x|×)\s*(?P<qty>\d+(?:[\.,]\d+)?)\s*(?P<unit>кг|kg|гр|г|g|gr|л|l|мл|ml)\b",
    flags=re.IGNORECASE,
)

MULTIPACK_SIMPLE_RE = re.compile(
    r"(?P<count>\d+)\s*[x×]\s*(?P<qty>\d+(?:[\.,]\d+)?)\s*(?P<unit>кг|kg|гр|г|g|gr|шт|штук|pcs|pc|л|l|мл|ml)\b",
    flags=re.IGNORECASE,
)

WEIGHTED_RE = re.compile(r"\bвагов(ий|а|е|і|ого|ої)?\b", flags=re.IGNORECASE)


def convert_to_base(quantity: float, unit: Unit) -> float:
    if unit == Unit.GRAM:
        return quantity
    if unit == Unit.PIECE:
        return quantity
    raise ValueError(f"Unsupported unit {unit}")


def normalize_pack_unit(raw_unit: str) -> Unit:
    value = raw_unit.lower().strip()
    if value in {"кг", "kg", "л", "l"}:
        return Unit.GRAM
    if value in {"гр", "г", "g", "gr", "мл", "ml"}:
        return Unit.GRAM
    if value in {"шт", "штук", "pcs", "pc"}:
        return Unit.PIECE
    raise ValueError(f"Unsupported package unit: {raw_unit}")


def parse_quantity_from_text(text: str) -> tuple[float, Unit] | None:
    normalized = text.replace("\u00a0", " ").replace("\u202f", " ")

    multipack = MULTIPACK_RE.search(normalized)
    if multipack:
        count = float(multipack.group("count"))
        quantity = float(multipack.group("qty").replace(",", "."))
        raw_unit = multipack.group("unit")
        unit = normalize_pack_unit(raw_unit)
        if raw_unit.lower() in {"кг", "kg", "л", "l"}:
            quantity *= 1000.0
        return count * quantity, unit

    multipack_simple = MULTIPACK_SIMPLE_RE.search(normalized)
    if multipack_simple:
        count = float(multipack_simple.group("count"))
        quantity = float(multipack_simple.group("qty").replace(",", "."))
        raw_unit = multipack_simple.group("unit")
        unit = normalize_pack_unit(raw_unit)
        if raw_unit.lower() in {"кг", "kg", "л", "l"}:
            quantity *= 1000.0
        return count * quantity, unit

    match = PACK_RE.search(normalized)
    if not match:
        if WEIGHTED_RE.search(normalized):
            return 1000.0, Unit.GRAM
        return None
    quantity = float(match.group("qty").replace(",", "."))
    raw_unit = match.group("unit")
    unit = normalize_pack_unit(raw_unit)
    if raw_unit.lower() in {"кг", "kg", "л", "l"}:
        quantity *= 1000.0
    return quantity, unit


def calc_units_to_cover(required: float, per_unit: float) -> tuple[int, float, float]:
    if required <= 0:
        return 0, 0.0, 0.0
    if per_unit <= 0:
        raise ValueError("per_unit must be positive")
    units = int(math.ceil(required / per_unit))
    covered = units * per_unit
    excess = covered - required
    return units, covered, excess
