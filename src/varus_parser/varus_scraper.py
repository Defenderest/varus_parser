from __future__ import annotations

import json
import logging
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup

from .models import ProductCandidate
from .units import parse_quantity_from_text

LOGGER = logging.getLogger(__name__)

BASE_URL = "https://varus.ua"
AI_SEARCH_URL = f"{BASE_URL}/ai-search/search"
SESSION = requests.Session()


def search_varus_site(query: str, limit: int = 5, timeout: int = 15) -> list[ProductCandidate]:
    ai_candidates = _search_varus_ai(query=query, limit=limit, timeout=timeout)
    if ai_candidates:
        LOGGER.info("search_varus_site query='%s' source=ai-search candidates=%d", query, len(ai_candidates))
        return ai_candidates

    url = f"{BASE_URL}/search?text={quote_plus(query)}"
    try:
        response = SESSION.get(url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        LOGGER.warning("VARUS scrape failed for '%s': %s", query, exc)
        return []

    soup = BeautifulSoup(response.text, "lxml")
    candidates: list[ProductCandidate] = []
    seen_urls: set[str] = set()

    for anchor in soup.select("a[href]"):
        href = (anchor.get("href") or "").strip()
        if not href:
            continue
        if "/product/" not in href and "/products/" not in href:
            continue
        full_url = href if href.startswith("http") else f"{BASE_URL}{href}"
        if full_url in seen_urls:
            continue
        title = " ".join(anchor.get_text(" ", strip=True).split())
        if not title:
            continue
        parsed = parse_quantity_from_text(title)
        quantity = parsed[0] if parsed else None
        unit = parsed[1] if parsed else None
        candidates.append(
            ProductCandidate(
                title=title,
                url=full_url,
                package_quantity=quantity,
                package_unit=unit,
                pack_text=None,
            )
        )
        seen_urls.add(full_url)
        if len(candidates) >= limit:
            break

    LOGGER.info("search_varus_site query='%s' candidates=%d", query, len(candidates))
    return candidates


def _search_varus_ai(query: str, limit: int, timeout: int) -> list[ProductCandidate]:
    try:
        response = SESSION.get(AI_SEARCH_URL, params={"query": query}, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, json.JSONDecodeError) as exc:
        LOGGER.warning("VARUS ai-search failed for '%s': %s", query, exc)
        return []

    raw_results = payload.get("results", {})
    if not isinstance(raw_results, dict):
        return []

    candidates: list[ProductCandidate] = []
    seen_urls: set[str] = set()
    for group in raw_results.values():
        if not isinstance(group, dict):
            continue
        items = group.get("items", [])
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue

            title = " ".join(str(item.get("name", "")).split())
            raw_url = str(item.get("url", "")).strip()
            if not title or not raw_url:
                continue

            normalized_url = _normalize_candidate_url(raw_url)
            if "varus.ua" not in normalized_url:
                continue
            if normalized_url in seen_urls:
                continue

            parsed = parse_quantity_from_text(title)
            quantity = parsed[0] if parsed else None
            unit = parsed[1] if parsed else None
            candidates.append(
                ProductCandidate(
                    title=title,
                    url=normalized_url,
                    package_quantity=quantity,
                    package_unit=unit,
                    pack_text=None,
                )
            )
            seen_urls.add(normalized_url)

            if len(candidates) >= limit:
                return candidates

    return candidates


def _normalize_candidate_url(raw_url: str) -> str:
    base = raw_url.split("?", 1)[0].strip()
    if base.startswith("http"):
        return base
    if base.startswith("/"):
        return f"{BASE_URL}{base}"
    return f"{BASE_URL}/{base}"
