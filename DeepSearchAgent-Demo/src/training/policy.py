"""
搜索策略模型
使用轻量线性打分在候选 query 中做选择
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .types import QueryCandidate, SearchPolicyWeights


def clip_score(value: float) -> float:
    """将分数裁剪到 0~1。"""
    return max(0.0, min(1.0, value))


def tokenize_text(text: str) -> List[str]:
    """
    轻量分词。
    英文按单词切，中文退化成单字，够用来做查询特征。
    """
    if not text:
        return []
    return re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text.lower())


def unique_tokens(text: str) -> List[str]:
    seen = []
    for token in tokenize_text(text):
        if token not in seen:
            seen.append(token)
    return seen


def overlap_ratio(left_tokens: List[str], right_tokens: List[str]) -> float:
    if not left_tokens or not right_tokens:
        return 0.0
    left_set = set(left_tokens)
    right_set = set(right_tokens)
    return clip_score(len(left_set & right_set) / max(1, len(left_set)))


def jaccard_similarity(left_tokens: List[str], right_tokens: List[str]) -> float:
    if not left_tokens or not right_tokens:
        return 0.0
    left_set = set(left_tokens)
    right_set = set(right_tokens)
    union = left_set | right_set
    if not union:
        return 0.0
    return clip_score(len(left_set & right_set) / len(union))


class SearchPolicyModel:
    """基于四维特征打分的搜索 query 选择器。"""

    def __init__(self, weights: Optional[SearchPolicyWeights] = None):
        self.weights = weights or SearchPolicyWeights()

    @staticmethod
    def build_context(
        title: str,
        content: str,
        latest_summary: str = "",
        previous_queries: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        target_tokens = unique_tokens(f"{title} {content}")
        title_tokens = unique_tokens(title)
        summary_tokens = unique_tokens(latest_summary)
        missing_tokens = [token for token in target_tokens if token not in summary_tokens]
        return {
            "title": title,
            "content": content,
            "latest_summary": latest_summary,
            "previous_queries": previous_queries or [],
            "target_tokens": target_tokens,
            "title_tokens": title_tokens,
            "summary_tokens": summary_tokens,
            "missing_tokens": missing_tokens or target_tokens,
        }

    def extract_features(self, query: str, context: Dict[str, Any]) -> Dict[str, float]:
        query_tokens = unique_tokens(query)
        previous_queries = context.get("previous_queries", [])

        title_overlap = overlap_ratio(query_tokens, context.get("title_tokens", []))
        target_overlap = overlap_ratio(query_tokens, context.get("target_tokens", []))
        missing_overlap = overlap_ratio(query_tokens, context.get("missing_tokens", []))

        novelty_penalty = 0.0
        for previous_query in previous_queries:
            novelty_penalty = max(
                novelty_penalty,
                jaccard_similarity(query_tokens, unique_tokens(previous_query)),
            )

        token_count = len(query_tokens)
        cost_score = 1.0 - max(0.0, token_count - 8) / 12.0

        relevance = clip_score(0.55 * title_overlap + 0.45 * target_overlap)
        coverage = clip_score(missing_overlap)
        novelty = clip_score(1.0 - novelty_penalty)
        cost = clip_score(cost_score)

        return {
            "relevance": relevance,
            "novelty": novelty,
            "coverage": coverage,
            "cost": cost,
        }

    def score_features(self, features: Dict[str, float]) -> float:
        return (
            self.weights.relevance * features.get("relevance", 0.0)
            + self.weights.novelty * features.get("novelty", 0.0)
            + self.weights.coverage * features.get("coverage", 0.0)
            + self.weights.cost * features.get("cost", 0.0)
        )

    def score_candidate(
        self,
        candidate: QueryCandidate,
        context: Dict[str, Any],
    ) -> QueryCandidate:
        candidate.features = self.extract_features(candidate.query, context)
        candidate.predicted_score = self.score_features(candidate.features)
        return candidate

    def rank_candidates(
        self,
        candidates: List[QueryCandidate],
        context: Dict[str, Any],
    ) -> List[QueryCandidate]:
        scored_candidates = [self.score_candidate(candidate, context) for candidate in candidates]
        return sorted(
            scored_candidates,
            key=lambda candidate: candidate.predicted_score or 0.0,
            reverse=True,
        )

    def normalize_weights(self, floor: float = 0.05) -> None:
        weight_dict = self.weights.to_dict()
        clipped = {key: max(floor, value) for key, value in weight_dict.items()}
        total = sum(clipped.values()) or 1.0
        normalized = {key: value / total for key, value in clipped.items()}
        self.weights = SearchPolicyWeights.from_dict(normalized)

    def save(self, filepath: str) -> str:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "weights": self.weights.to_dict(),
            "model_type": "linear_search_policy",
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(path)

    @classmethod
    def load(cls, filepath: str) -> "SearchPolicyModel":
        path = Path(filepath)
        payload = json.loads(path.read_text(encoding="utf-8"))
        weights = SearchPolicyWeights.from_dict(payload.get("weights", {}))
        return cls(weights=weights)
