from __future__ import annotations

import re
from pathlib import Path

from .models import ParsedProduct, Unit

LINE_RE = re.compile(
    r"^\s*(?P<name>.+?)\s*,\s*(?P<quantity>\d+(?:[\.,]\d+)?)\s*(?P<unit>шт\.?|кг\.?|гр\.?|г\.?|штук|л\.?|мл\.?)\s*$",
    flags=re.IGNORECASE,
)

QUALITY_WORDS = {
    "малий",
    "мала",
    "мале",
    "середній",
    "середня",
    "середнє",
    "великий",
    "велика",
    "велике",
}


def _normalize_unit(raw_unit: str) -> Unit:
    value = raw_unit.lower().strip().rstrip(".")
    if value in {"шт", "штук"}:
        return Unit.PIECE
    if value in {"кг", "л"}:
        return Unit.GRAM
    if value in {"гр", "г", "мл"}:
        return Unit.GRAM
    raise ValueError(f"Unsupported unit: {raw_unit}")


def _normalize_quantity(raw_quantity: str, raw_unit: str) -> float:
    quantity = float(raw_quantity.replace(",", "."))
    unit = raw_unit.lower().strip().rstrip(".")
    if unit in {"кг", "л"}:
        return quantity * 1000.0
    return quantity


def _extract_quality_and_name(name: str) -> tuple[str | None, str]:
    parts = name.strip().split(maxsplit=1)
    if not parts:
        raise ValueError("Empty product name")

    first = parts[0].lower()
    if first in QUALITY_WORDS and len(parts) > 1:
        return first, parts[1].strip()
    return None, name.strip()


def parse_line(line: str) -> ParsedProduct:
    match = LINE_RE.match(line)
    if not match:
        raise ValueError(f"Invalid line format: {line!r}")

    raw_name = match.group("name").strip()
    quality, normalized_name = _extract_quality_and_name(raw_name)
    raw_quantity = match.group("quantity")
    raw_unit = match.group("unit")
    unit = _normalize_unit(raw_unit)
    quantity = _normalize_quantity(raw_quantity, raw_unit)

    return ParsedProduct(
        original_line=line.strip(),
        raw_name=raw_name,
        normalized_name=normalized_name,
        quantity=quantity,
        unit=unit,
        quality=quality,
    )


def parse_products_file(file_path: Path) -> list[ParsedProduct]:
    parsed: list[ParsedProduct] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parsed.append(parse_line(line))
    return parsed
