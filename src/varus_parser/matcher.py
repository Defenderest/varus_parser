from __future__ import annotations

import logging
import re

from .models import MatchResult, ParsedProduct, ProductCandidate, Unit
from .openai_service import OpenAIService
from .units import calc_units_to_cover
from .varus_scraper import search_varus_site

LOGGER = logging.getLogger(__name__)

PROCESSING_MARKERS = (
    "копч",
    "сирокопч",
    "в'ялен",
    "вялен",
    "марин",
    "солон",
    "солен",
    "гриль",
    "фрі",
    "чіпс",
    "чипс",
    "напій",
    "йогурт",
    "шейк",
    "каша",
    "желе",
    "батончик",
    "десерт",
    "сік",
    "сок",
    "суш",
    "морозив",
)

STOPWORDS = {
    "ваговий",
    "вагова",
    "вагове",
    "фасований",
    "фасована",
    "фасоване",
    "свіжий",
    "свіжа",
    "свіже",
    "охолоджений",
    "охолоджена",
    "охолоджене",
    "заморожений",
    "заморожена",
    "заморожене",
    "преміум",
    "premium",
    "категорія",
    "категорії",
    "категории",
    "продукт",
}

WORD_RE = re.compile(r"[a-zA-Zа-яА-ЯіїєґІЇЄҐ']+", flags=re.UNICODE)
WORD_BOUNDARY_MAP: tuple[tuple[str, str], ...] = (
    (r"\bсок\b", "сік"),
    (r"\bсоки\b", "сік"),
    (r"\bсоковий\b", "сік"),
    (r"\bсоковый\b", "сік"),
    (r"\bмороженое\b", "морозиво"),
    (r"\bморожен(ий|ое|ые|ого|ой|ое)\b", "морозиво"),
    (r"\bфиле\b", "філе"),
)
MIN_RELEVANCE_SCORE = 0.25
UNITS_PENALTY = 0.25
DEFAULT_PIECE_WEIGHT_GRAMS = 250.0


class ProductMatcher:
    def __init__(self, ai: OpenAIService, max_candidates_for_ai: int = 5) -> None:
        self.ai = ai
        self.max_candidates_for_ai = max(1, max_candidates_for_ai)

    def match(self, product: ParsedProduct, search_limit: int = 7) -> MatchResult:
        try:
            normalized_query = self.ai.normalize_name(product.normalized_name, product.quality)
        except Exception as exc:
            LOGGER.warning("Normalization failed for '%s': %s", product.raw_name, exc)
            normalized_query = product.normalized_name

        if not _is_query_close_to_original(product.normalized_name, normalized_query):
            LOGGER.warning(
                "Normalized query '%s' diverged from '%s'. Using original name.",
                normalized_query,
                product.normalized_name,
            )
            normalized_query = product.normalized_name

        candidates = self._search(normalized_query, search_limit)
        if not candidates:
            return MatchResult(
                product=product,
                candidate=None,
                units_to_buy=0,
                covered_quantity=None,
                excess_quantity=None,
                error="No candidates found",
            )

        prepared = self._prepare_candidates(product, candidates)
        if not prepared:
            return MatchResult(
                product=product,
                candidate=None,
                units_to_buy=0,
                covered_quantity=None,
                excess_quantity=None,
                error="No candidates with measurable package",
            )

        results = self._score_and_build_results(product, prepared)
        if not results:
            return MatchResult(
                product=product,
                candidate=None,
                units_to_buy=0,
                covered_quantity=None,
                excess_quantity=None,
                error="No strictly relevant candidates",
            )
        best = results[0]
        for result in results[1:]:
            if _is_better(result, best):
                best = result
        return best

    def _search(self, query: str, limit: int) -> list[ProductCandidate]:
        expanded_limit = max(limit, self.max_candidates_for_ai * 2)
        site_candidates = search_varus_site(query, limit=expanded_limit)

        try:
            ai_candidates = self.ai.web_search_varus(query, limit=expanded_limit)
        except Exception as exc:
            LOGGER.warning("OpenAI web search failed for '%s': %s", query, exc)
            ai_candidates = []

        deduped: list[ProductCandidate] = []
        seen: set[str] = set()
        # Prefer AI web-search candidates first, then enrich with VARUS endpoint/scraping.
        for item in [*ai_candidates, *site_candidates]:
            if item.url in seen:
                continue
            deduped.append(item)
            seen.add(item.url)
            if len(deduped) >= expanded_limit:
                break
        return deduped

    def _prepare_candidates(
        self,
        product: ParsedProduct,
        candidates: list[ProductCandidate],
    ) -> list[tuple[ProductCandidate, int, float, float, float]]:
        strict_exact: list[tuple[ProductCandidate, int, float, float, float]] = []
        strict_piece_to_gram: list[ProductCandidate] = []
        relaxed_exact: list[tuple[ProductCandidate, int, float, float, float]] = []
        relaxed_piece_to_gram: list[ProductCandidate] = []

        for candidate in candidates:
            if candidate.package_quantity is None or candidate.package_unit is None:
                continue
            if not _passes_marker_constraints(product.normalized_name, candidate.title):
                continue

            strict_match = _passes_lexical_token_constraints(product.normalized_name, candidate.title)

            def _append_exact(target: list[tuple[ProductCandidate, int, float, float, float]]) -> None:
                units, covered, excess = calc_units_to_cover(product.quantity, candidate.package_quantity)
                target.append((candidate, units, covered, excess, 1.0))

            def _append_piece(target: list[ProductCandidate]) -> None:
                target.append(candidate)

            if candidate.package_unit == product.unit:
                if strict_match:
                    _append_exact(strict_exact)
                else:
                    _append_exact(relaxed_exact)
                continue

            if product.unit == Unit.PIECE and candidate.package_unit == Unit.GRAM:
                if strict_match:
                    _append_piece(strict_piece_to_gram)
                else:
                    _append_piece(relaxed_piece_to_gram)

        exact = strict_exact if strict_exact else relaxed_exact
        piece_to_gram = strict_piece_to_gram if strict_piece_to_gram else relaxed_piece_to_gram

        if exact:
            exact.sort(key=lambda item: _pre_ai_rank(item[1], item[3], product.quantity))
            return exact[: self.max_candidates_for_ai]

        if piece_to_gram:
            try:
                piece_weight_grams = self.ai.estimate_piece_weight_grams(product.normalized_name)
            except Exception as exc:
                LOGGER.warning(
                    "Piece weight estimation failed for '%s': %s. Using default %.0f g",
                    product.raw_name,
                    exc,
                    DEFAULT_PIECE_WEIGHT_GRAMS,
                )
                piece_weight_grams = DEFAULT_PIECE_WEIGHT_GRAMS
            required_grams = max(product.quantity * piece_weight_grams, 1.0)
            LOGGER.info(
                "Using piece-to-gram fallback for '%s': %.0f g per piece",
                product.raw_name,
                piece_weight_grams,
            )
            fallback: list[tuple[ProductCandidate, int, float, float, float]] = []
            for candidate in piece_to_gram:
                units, covered, excess = calc_units_to_cover(required_grams, candidate.package_quantity)
                fallback.append((candidate, units, covered, excess, piece_weight_grams))

            fallback.sort(key=lambda item: _pre_ai_rank(item[1], item[3], required_grams))
            return fallback[: self.max_candidates_for_ai]

        return []

    def _score_and_build_results(
        self,
        product: ParsedProduct,
        prepared: list[tuple[ProductCandidate, int, float, float, float]],
    ) -> list[MatchResult]:
        titles = [item[0].title for item in prepared]
        try:
            evaluation_by_title = self.ai.evaluate_candidates_batch(product.normalized_name, titles)
        except Exception as exc:
            LOGGER.warning("Batch relevance scoring failed for '%s': %s", product.raw_name, exc)
            evaluation_by_title = {}

        filtered: list[MatchResult] = []
        fallback_results: list[MatchResult] = []
        for candidate, units, covered, excess, piece_weight_grams in prepared:
            evaluation = evaluation_by_title.get(candidate.title)
            relevance = 0.5
            if evaluation is None:
                relevance = 0.5
            else:
                relevance = max(0.0, min(1.0, evaluation.score))
                if not evaluation.is_match:
                    relevance *= 0.35
                    LOGGER.info(
                        "AI marked candidate '%s' as weak match for '%s'",
                        candidate.title,
                        product.raw_name,
                    )

            candidate.relevance = relevance
            normalized_covered, normalized_excess = _normalize_coverage_for_output(
                product,
                covered,
                excess,
                piece_weight_grams,
            )
            result = MatchResult(
                product=product,
                candidate=candidate,
                units_to_buy=units,
                covered_quantity=normalized_covered,
                excess_quantity=normalized_excess,
                error=None,
            )

            if relevance < MIN_RELEVANCE_SCORE:
                LOGGER.info(
                    "Low relevance %.2f for candidate '%s' and request '%s'",
                    relevance,
                    candidate.title,
                    product.raw_name,
                )
                fallback_results.append(result)
                continue
            filtered.append(result)

        if filtered:
            return filtered
        return fallback_results[:1]


def _is_better(left: MatchResult, right: MatchResult) -> bool:
    left_rel = left.candidate.relevance if left.candidate and left.candidate.relevance is not None else 0.0
    right_rel = right.candidate.relevance if right.candidate and right.candidate.relevance is not None else 0.0
    left_excess = left.excess_quantity if left.excess_quantity is not None else float("inf")
    right_excess = right.excess_quantity if right.excess_quantity is not None else float("inf")

    left_objective = _objective_score(left.units_to_buy, left_excess, left.product.quantity)
    right_objective = _objective_score(right.units_to_buy, right_excess, right.product.quantity)

    left_key = (left_objective, -left_rel, left_excess, left.units_to_buy)
    right_key = (right_objective, -right_rel, right_excess, right.units_to_buy)
    return left_key < right_key


def _passes_lexical_constraints(requested_name: str, candidate_title: str) -> bool:
    return _passes_marker_constraints(requested_name, candidate_title) and _passes_lexical_token_constraints(
        requested_name,
        candidate_title,
    )


def _passes_marker_constraints(requested_name: str, candidate_title: str) -> bool:
    request = _canonicalize_text(requested_name)
    candidate = _canonicalize_text(candidate_title)

    for marker in PROCESSING_MARKERS:
        if marker == "напій" and "сік" in request:
            continue
        if marker in candidate and marker not in request:
            return False
    return True


def _passes_lexical_token_constraints(requested_name: str, candidate_title: str) -> bool:
    request = _canonicalize_text(requested_name)
    candidate = _canonicalize_text(candidate_title)

    request_tokens = _extract_core_tokens(request)
    candidate_tokens = _extract_core_tokens(candidate)
    if not request_tokens or not candidate_tokens:
        return True

    request_stems = {_token_stem(token) for token in request_tokens}
    candidate_stems = {_token_stem(token) for token in candidate_tokens}

    missing = request_stems - candidate_stems
    return not missing


def _extract_core_tokens(text: str) -> list[str]:
    tokens = [token.strip("'") for token in WORD_RE.findall(text.lower())]
    filtered: list[str] = []
    for token in tokens:
        if len(token) < 3:
            continue
        if token in STOPWORDS:
            continue
        filtered.append(token)
    return filtered


def _token_stem(token: str) -> str:
    return token[:3]


def _canonicalize_text(value: str) -> str:
    normalized = value.lower()
    for pattern, replacement in WORD_BOUNDARY_MAP:
        normalized = re.sub(pattern, replacement, normalized)
    return normalized


def _is_query_close_to_original(original_name: str, normalized_query: str) -> bool:
    original_tokens = _extract_core_tokens(_canonicalize_text(original_name))
    normalized_tokens = _extract_core_tokens(_canonicalize_text(normalized_query))
    if not original_tokens or not normalized_tokens:
        return True

    original_stems = {_token_stem(token) for token in original_tokens}
    normalized_stems = {_token_stem(token) for token in normalized_tokens}
    overlap = len(original_stems & normalized_stems)

    if len(original_stems) == 1:
        return overlap >= 1
    return (overlap / len(original_stems)) >= 0.5


def _objective_score(units: int, excess: float, required: float) -> float:
    safe_required = max(required, 1.0)
    normalized_excess = max(0.0, excess) / safe_required
    return normalized_excess + (units * UNITS_PENALTY)


def _pre_ai_rank(units: int, excess: float, required: float) -> tuple[float, float, int]:
    return (_objective_score(units, excess, required), excess, units)


def _normalize_coverage_for_output(
    product: ParsedProduct,
    covered: float,
    excess: float,
    piece_weight_grams: float,
) -> tuple[float, float]:
    if product.unit != Unit.PIECE or piece_weight_grams <= 1.0:
        return covered, excess
    return covered / piece_weight_grams, excess / piece_weight_grams
