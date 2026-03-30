"""
搜索奖励模型
用四个维度给候选 query 的实际搜索结果打分
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .policy import (
    SearchPolicyModel,
    clip_score,
    jaccard_similarity,
    overlap_ratio,
    unique_tokens,
)
from .types import QueryCandidate, RewardBreakdown, SearchPolicyWeights


class SearchRewardModel:
    """轻量 reward model。更像工程里的 reward scorer，而不是独立神经网络。"""

    def __init__(self, weights: Optional[SearchPolicyWeights] = None):
        self.weights = weights or SearchPolicyWeights()
        self.policy = SearchPolicyModel(weights=self.weights)

    def score_candidate(
        self,
        candidate: QueryCandidate,
        title: str,
        content: str,
        latest_summary: str = "",
        previous_queries: Optional[List[str]] = None,
        search_results: Optional[List[Dict[str, Any]]] = None,
    ) -> RewardBreakdown:
        context = self.policy.build_context(
            title=title,
            content=content,
            latest_summary=latest_summary,
            previous_queries=previous_queries or [],
        )

        features = candidate.features or self.policy.extract_features(candidate.query, context)
        query_tokens = unique_tokens(candidate.query)
        result_text = " ".join(
            f"{result.get('title', '')} {result.get('content', '')}"
            for result in (search_results or [])
        )
        result_tokens = unique_tokens(result_text)

        result_relevance = overlap_ratio(result_tokens, context.get("target_tokens", []))
        missing_coverage = overlap_ratio(result_tokens, context.get("missing_tokens", []))

        repeated_query_penalty = 0.0
        for previous_query in context.get("previous_queries", []):
            repeated_query_penalty = max(
                repeated_query_penalty,
                jaccard_similarity(query_tokens, unique_tokens(previous_query)),
            )

        relevance = clip_score(0.55 * features.get("relevance", 0.0) + 0.45 * result_relevance)
        novelty = clip_score(0.7 * features.get("novelty", 0.0) + 0.3 * (1.0 - repeated_query_penalty))
        coverage = clip_score(0.35 * features.get("coverage", 0.0) + 0.65 * missing_coverage)

        result_count = len(search_results or [])
        token_count = len(query_tokens)
        cost = clip_score(1.0 - max(0.0, token_count - 8) / 14.0 - max(0.0, result_count - 3) * 0.08)

        total = (
            self.weights.relevance * relevance
            + self.weights.novelty * novelty
            + self.weights.coverage * coverage
            + self.weights.cost * cost
        )

        reward = RewardBreakdown(
            relevance=relevance,
            novelty=novelty,
            coverage=coverage,
            cost=cost,
            total=total,
            details={
                "result_count": result_count,
                "query_token_count": token_count,
                "result_relevance": result_relevance,
                "missing_coverage": missing_coverage,
            },
        )
        candidate.reward = reward
        candidate.search_results = search_results or []
        return reward
