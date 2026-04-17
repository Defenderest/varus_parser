from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass

from openai import OpenAI

from .models import ProductCandidate, Unit
from .units import parse_quantity_from_text

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class OpenAIConfig:
    api_key: str
    model: str = "gpt-4.1-mini"
    search_model: str = "gpt-4.1-mini"


@dataclass(slots=True)
class CandidateEvaluation:
    score: float
    is_match: bool


class OpenAIService:
    def __init__(self, config: OpenAIConfig) -> None:
        self._client = OpenAI(api_key=config.api_key)
        self._model = config.model
        self._search_model = config.search_model
        self._lock = threading.Lock()
        self._normalize_cache: dict[tuple[str, str], str] = {}
        self._relevance_cache: dict[tuple[str, str], float] = {}
        self._match_cache: dict[tuple[str, str], bool] = {}
        self._search_cache: dict[tuple[str, int], list[ProductCandidate]] = {}
        self._piece_weight_cache: dict[str, float] = {}

    def normalize_name(self, raw_name: str, quality: str | None) -> str:
        cache_key = (raw_name.strip().lower(), (quality or "").strip().lower())
        with self._lock:
            cached = self._normalize_cache.get(cache_key)
        if cached is not None:
            return cached

        prompt = (
            "Нормалізуй назву продукту українською до короткої пошукової форми для інтернет-магазину. "
            "Відповідь лише у вигляді JSON: {\"query\": \"...\"}."
        )
        user_content = f"Назва: {raw_name}\nЯкість: {quality or 'не вказано'}"

        response = self._client.responses.create(
            model=self._model,
            input=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_content},
            ],
        )
        payload = _extract_json_object(response.output_text)
        query = payload.get("query", "").strip()
        result = query or raw_name
        with self._lock:
            self._normalize_cache[cache_key] = result
        return result

    def score_relevance(self, requested_name: str, candidate_title: str) -> float:
        cache_key = (requested_name.strip().lower(), candidate_title.strip().lower())
        with self._lock:
            cached = self._relevance_cache.get(cache_key)
        if cached is not None:
            return cached

        prompt = (
            "Оціни релевантність товару запиту. "
            "Поверни лише JSON: {\"score\": <0..1>}"
        )
        response = self._client.responses.create(
            model=self._model,
            input=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": f"Запит: {requested_name}\nТовар: {candidate_title}",
                },
            ],
        )
        payload = _extract_json_object(response.output_text)
        score = payload.get("score", 0.0)
        try:
            numeric = float(score)
        except (TypeError, ValueError):
            numeric = 0.0
        result = max(0.0, min(1.0, numeric))
        with self._lock:
            self._relevance_cache[cache_key] = result
        return result

    def score_relevance_batch(self, requested_name: str, candidate_titles: list[str]) -> dict[str, float]:
        evaluations = self.evaluate_candidates_batch(requested_name, candidate_titles)
        return {title: item.score for title, item in evaluations.items()}

    def evaluate_candidates_batch(
        self,
        requested_name: str,
        candidate_titles: list[str],
    ) -> dict[str, CandidateEvaluation]:
        if not candidate_titles:
            return {}

        normalized_request = requested_name.strip().lower()
        result: dict[str, CandidateEvaluation] = {}
        missing: list[str] = []

        for title in candidate_titles:
            key = (normalized_request, title.strip().lower())
            with self._lock:
                cached_score = self._relevance_cache.get(key)
                cached_match = self._match_cache.get(key)
            if cached_score is None or cached_match is None:
                missing.append(title)
                continue
            result[title] = CandidateEvaluation(score=cached_score, is_match=cached_match)

        if missing:
            evaluated = self._evaluate_candidates_batch_via_model(requested_name, missing)
            for title in missing:
                current = evaluated.get(title, CandidateEvaluation(score=0.5, is_match=True))
                key = (normalized_request, title.strip().lower())
                with self._lock:
                    self._relevance_cache[key] = current.score
                    self._match_cache[key] = current.is_match
                result[title] = current

        return {title: result.get(title, CandidateEvaluation(score=0.5, is_match=True)) for title in candidate_titles}

    def estimate_piece_weight_grams(self, requested_name: str) -> float:
        cache_key = requested_name.strip().lower()
        with self._lock:
            cached = self._piece_weight_cache.get(cache_key)
        if cached is not None:
            return cached

        prompt = (
            "Оціни середню вагу 1 штуки продукту в грамах для покупки в супермаркеті. "
            "Поверни лише JSON: {\"piece_weight_grams\": <number>}. "
            "Діапазон 20..3000."
        )
        response = self._client.responses.create(
            model=self._model,
            input=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": requested_name},
            ],
        )
        payload = _extract_json_object(response.output_text)
        value = payload.get("piece_weight_grams", 250)
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            numeric = 250.0
        result = max(20.0, min(3000.0, numeric))
        with self._lock:
            self._piece_weight_cache[cache_key] = result
        return result

    def web_search_varus(self, query: str, limit: int = 5) -> list[ProductCandidate]:
        cache_key = (query.strip().lower(), limit)
        with self._lock:
            cached = self._search_cache.get(cache_key)
        if cached is not None:
            return _clone_candidates(cached)

        prompt = (
            "Знайди товари на varus.ua для продуктового запиту. "
            "Потрібні лише товари з varus.ua. "
            "Поверни лише JSON-масив об'єктів виду "
            "[{\"title\":\"...\",\"url\":\"https://varus.ua/...\",\"pack_text\":\"...\"}]. "
            f"Максимум {limit} позицій."
        )

        response = self._client.responses.create(
            model=self._search_model,
            input=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": query},
            ],
            tools=[{"type": "web_search_preview"}],
        )

        payload = _extract_json_array(response.output_text)
        candidates: list[ProductCandidate] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            url = str(item.get("url", "")).strip()
            if not title or not url or "varus.ua" not in url:
                continue
            pack_text = str(item.get("pack_text", "")).strip() or None
            package_quantity = None
            package_unit: Unit | None = None
            if pack_text:
                parsed = parse_quantity_from_text(pack_text)
                if parsed:
                    package_quantity, package_unit = parsed
            if package_quantity is None:
                parsed_from_title = parse_quantity_from_text(title)
                if parsed_from_title:
                    package_quantity, package_unit = parsed_from_title

            candidates.append(
                ProductCandidate(
                    title=title,
                    url=url,
                    package_quantity=package_quantity,
                    package_unit=package_unit,
                    pack_text=pack_text,
                )
            )
        LOGGER.info("web_search_varus query='%s' candidates=%d", query, len(candidates))
        with self._lock:
            self._search_cache[cache_key] = _clone_candidates(candidates)
        return candidates

    def _evaluate_candidates_batch_via_model(
        self,
        requested_name: str,
        candidate_titles: list[str],
    ) -> dict[str, CandidateEvaluation]:
        prompt = (
            "Оціни відповідність кожного товару продуктовому запиту. "
            "Поверни лише JSON: "
            "{\"items\": [{\"title\": \"...\", \"score\": <0..1>, \"is_match\": true|false}]}. "
            "`is_match=false`, якщо товар не є прямою заміною продукту або має додаткову обробку, "
            "якої немає в запиті (копчений, сирокопчений, в'ялений, маринований, солоний, гриль). "
            "Якщо не впевнений, став `is_match=false`."
        )
        lines = "\n".join(f"- {title}" for title in candidate_titles)
        response = self._client.responses.create(
            model=self._model,
            input=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": f"Запит: {requested_name}\nТовари:\n{lines}",
                },
            ],
        )
        payload = _extract_json_object(response.output_text)
        raw_items = payload.get("items", [])
        if not isinstance(raw_items, list):
            return {}

        evaluations: dict[str, CandidateEvaluation] = {}
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            if not title:
                continue
            try:
                numeric = float(item.get("score", 0.5))
            except (TypeError, ValueError):
                numeric = 0.5
            score = max(0.0, min(1.0, numeric))

            raw_match = item.get("is_match", False)
            if isinstance(raw_match, bool):
                is_match = raw_match
            elif isinstance(raw_match, str):
                is_match = raw_match.strip().lower() in {"true", "1", "yes", "так"}
            else:
                is_match = bool(raw_match)

            evaluations[title] = CandidateEvaluation(score=score, is_match=is_match)

        return _map_evaluations_by_original_titles(candidate_titles, evaluations)


def _extract_json_object(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = _strip_fence(text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Model did not return JSON object: {text}")
    return json.loads(text[start : end + 1])


def _extract_json_array(text: str) -> list:
    text = text.strip()
    if text.startswith("```"):
        text = _strip_fence(text)
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Model did not return JSON array: {text}")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, list):
        raise ValueError("Expected JSON array")
    return parsed


def _strip_fence(text: str) -> str:
    lines = text.splitlines()
    if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].startswith("```"):
        return "\n".join(lines[1:-1])
    return text


def _clone_candidates(candidates: list[ProductCandidate]) -> list[ProductCandidate]:
    return [
        ProductCandidate(
            title=item.title,
            url=item.url,
            package_quantity=item.package_quantity,
            package_unit=item.package_unit,
            pack_text=item.pack_text,
            relevance=item.relevance,
        )
        for item in candidates
    ]


def _map_evaluations_by_original_titles(
    requested_titles: list[str],
    evaluated: dict[str, CandidateEvaluation],
) -> dict[str, CandidateEvaluation]:
    direct = {title.lower(): value for title, value in evaluated.items()}
    mapped: dict[str, CandidateEvaluation] = {}
    for original in requested_titles:
        mapped[original] = direct.get(original.lower(), CandidateEvaluation(score=0.5, is_match=True))
    return mapped
