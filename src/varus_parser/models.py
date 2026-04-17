from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Unit(str, Enum):
    PIECE = "piece"
    GRAM = "gram"


@dataclass(slots=True)
class ParsedProduct:
    original_line: str
    raw_name: str
    normalized_name: str
    quantity: float
    unit: Unit
    quality: str | None = None


@dataclass(slots=True)
class ProductCandidate:
    title: str
    url: str
    package_quantity: float | None
    package_unit: Unit | None
    pack_text: str | None = None
    relevance: float | None = None


@dataclass(slots=True)
class MatchResult:
    product: ParsedProduct
    candidate: ProductCandidate | None
    units_to_buy: int
    covered_quantity: float | None
    excess_quantity: float | None
    error: str | None = None
