from __future__ import annotations

import csv
from pathlib import Path

from .models import MatchResult, Unit


def _format_quantity(value: float | None, unit: Unit | None) -> str:
    if value is None or unit is None:
        return ""
    if unit == Unit.GRAM:
        return f"{value:.0f} гр"
    return f"{value:g} шт"


def write_csv(results: list[MatchResult], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=";", quoting=csv.QUOTE_ALL)
        writer.writerow(["Продукт", "Товар", "Кількість", "Посилання"])
        for result in results:
            if result.candidate is None:
                writer.writerow([_clean_cell(result.product.raw_name), f"NOT FOUND: {result.error or ''}", "", ""])
                continue

            quantity_str = str(result.units_to_buy)
            writer.writerow(
                [
                    _clean_cell(result.product.raw_name),
                    _clean_cell(result.candidate.title),
                    quantity_str,
                    _clean_cell(result.candidate.url),
                ]
            )


def _clean_cell(value: str) -> str:
    return " ".join(value.replace("\r", " ").replace("\n", " ").split())
