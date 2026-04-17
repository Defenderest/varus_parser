from __future__ import annotations

import argparse
import os
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .config import load_settings
from .matcher import ProductMatcher
from .models import MatchResult, ParsedProduct
from .openai_service import OpenAIConfig, OpenAIService
from .output import write_csv
from .parser import parse_products_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VARUS parser and product matcher")
    parser.add_argument("--input", default="products.txt", type=Path, help="Path to products txt file")
    parser.add_argument("--output", default="result.csv", type=Path, help="Path to output CSV")
    parser.add_argument("--search-limit", default=7, type=int, help="Max candidates per product")
    parser.add_argument(
        "--workers",
        default=max(2, min(8, (os.cpu_count() or 2) * 2)),
        type=int,
        help="Parallel workers for products processing",
    )
    parser.add_argument(
        "--ai-candidates",
        default=5,
        type=int,
        help="How many best package candidates send to AI relevance step",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = load_settings()

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    products = parse_products_file(args.input)
    ai = OpenAIService(
        OpenAIConfig(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            search_model=settings.openai_search_model,
        )
    )
    matcher = ProductMatcher(ai, max_candidates_for_ai=args.ai_candidates)

    results = _process_products(
        matcher=matcher,
        products=products,
        search_limit=args.search_limit,
        workers=max(1, args.workers),
    )
    write_csv(results, args.output)

    success_count = sum(1 for item in results if item.candidate is not None)
    logging.info("Done. Matched %d/%d products. Output: %s", success_count, len(results), args.output)


def _process_products(
    matcher: ProductMatcher,
    products: list[ParsedProduct],
    search_limit: int,
    workers: int,
) -> list[MatchResult]:
    if workers <= 1 or len(products) <= 1:
        return [matcher.match(product, search_limit=search_limit) for product in products]

    ordered_results: list[MatchResult | None] = [None] * len(products)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_index = {
            executor.submit(matcher.match, product, search_limit): index
            for index, product in enumerate(products)
        }
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            product = products[index]
            try:
                ordered_results[index] = future.result()
            except Exception as exc:
                logging.exception("Failed to process product '%s'", product.raw_name)
                ordered_results[index] = MatchResult(
                    product=product,
                    candidate=None,
                    units_to_buy=0,
                    covered_quantity=None,
                    excess_quantity=None,
                    error=f"Processing error: {exc}",
                )

    return [item for item in ordered_results if item is not None]


if __name__ == "__main__":
    main()
