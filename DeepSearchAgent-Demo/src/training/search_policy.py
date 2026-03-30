"""
搜索策略模型
用于在多个候选搜索查询中选择更适合当前段落状态的查询
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def normalize_text(text: str) -> str:
    return text.lower().strip()


def tokenize_text(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(normalize_text(text))


def unique_tokens(text: str) -> set[str]:
    return set(tokenize_text(text))


def overlap_ratio(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


@dataclass
class SearchPolicyWeights:
    relevance: float = 0.35
    novelty: float = 0.20
    coverage: float = 0.30
    cost: float = 0.15

    def to_dict(self) -> Dict[str, float]:
        return {
            "relevance": self.relevance,
            "novelty": self.novelty,
            "coverage": self.coverage,
            "cost": self.cost,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SearchPolicyWeights":
        return cls(
            relevance=float(data.get("relevance", 0.35)),
            novelty=float(data.get("novelty", 0.20)),
            coverage=float(data.get("coverage", 0.30)),
            cost=float(data.get("cost", 0.15)),
        )


class SearchQueryPolicy:
    """轻量搜索策略模型，用可解释特征对候选 query 排序。"""

    def __init__(self, weights: Optional[SearchPolicyWeights] = None):
        self.weights = weights or SearchPolicyWeights()

    def build_features(
        self,
        *,
        query: str,
        title: str,
        content: str,
        latest_summary: str = "",
        previous_queries: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        query_tokens = unique_tokens(query)
        target_tokens = unique_tokens(f"{title} {content}")
        summary_tokens = unique_tokens(latest_summary)
        missing_tokens = target_tokens - summary_tokens

        relevance = overlap_ratio(query_tokens, target_tokens)
        coverage = overlap_ratio(query_tokens, missing_tokens or target_tokens)

        previous_queries = previous_queries or []
        if previous_queries:
            max_overlap = max(
                overlap_ratio(query_tokens, unique_tokens(history_query))
                for history_query in previous_queries
            )
            novelty = max(0.0, 1.0 - max_overlap)
        else:
            novelty = 1.0

        query_length = max(len(tokenize_text(query)), 1)
        cost = max(0.0, 1.0 - min(query_length / 12.0, 1.0))

        return {
            "relevance": round(relevance, 4),
            "novelty": round(novelty, 4),
            "coverage": round(coverage, 4),
            "cost": round(cost, 4),
        }

    def score_features(self, features: Dict[str, float]) -> float:
        score = (
            self.weights.relevance * features.get("relevance", 0.0)
            + self.weights.novelty * features.get("novelty", 0.0)
            + self.weights.coverage * features.get("coverage", 0.0)
            + self.weights.cost * features.get("cost", 0.0)
        )
        return round(score, 6)

    def rank_candidates(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        ranked: List[Dict[str, Any]] = []
        for candidate in candidates:
            updated = dict(candidate)
            updated["policy_score"] = self.score_features(updated.get("features", {}))
            ranked.append(updated)
        return sorted(ranked, key=lambda item: item.get("policy_score", 0.0), reverse=True)

    def choose_candidate(self, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        ranked = self.rank_candidates(candidates)
        if not ranked:
            raise ValueError("候选查询列表不能为空")
        return ranked[0]

    def normalize_weights(self, min_weight: float = 0.05) -> None:
        values = {
            key: max(min_weight, value)
            for key, value in self.weights.to_dict().items()
        }
        total = sum(values.values()) or 1.0
        self.weights = SearchPolicyWeights(
            relevance=values["relevance"] / total,
            novelty=values["novelty"] / total,
            coverage=values["coverage"] / total,
            cost=values["cost"] / total,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"weights": self.weights.to_dict()}

    def save(self, path: str) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str) -> "SearchQueryPolicy":
        target = Path(path)
        if not target.exists():
            return cls()
        data = json.loads(target.read_text(encoding="utf-8"))
        return cls(SearchPolicyWeights.from_dict(data.get("weights", {})))
