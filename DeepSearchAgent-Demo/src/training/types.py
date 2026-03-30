"""
搜索策略训练相关的数据结构
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class RewardBreakdown:
    """搜索动作的奖励拆解。四个分量越高越好。"""

    relevance: float = 0.0
    novelty: float = 0.0
    coverage: float = 0.0
    cost: float = 0.0
    total: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "relevance": self.relevance,
            "novelty": self.novelty,
            "coverage": self.coverage,
            "cost": self.cost,
            "total": self.total,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RewardBreakdown":
        return cls(
            relevance=float(data.get("relevance", 0.0)),
            novelty=float(data.get("novelty", 0.0)),
            coverage=float(data.get("coverage", 0.0)),
            cost=float(data.get("cost", 0.0)),
            total=float(data.get("total", 0.0)),
            details=dict(data.get("details", {})),
        )


@dataclass
class SearchPolicyWeights:
    """线性搜索策略的四维权重。"""

    relevance: float = 0.34
    novelty: float = 0.18
    coverage: float = 0.34
    cost: float = 0.14

    def component_names(self) -> List[str]:
        return ["relevance", "novelty", "coverage", "cost"]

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
            relevance=float(data.get("relevance", 0.34)),
            novelty=float(data.get("novelty", 0.18)),
            coverage=float(data.get("coverage", 0.34)),
            cost=float(data.get("cost", 0.14)),
        )


@dataclass
class QueryCandidate:
    """一次搜索状态下的候选 query。"""

    query: str
    reasoning: str = ""
    source: str = "initial"
    temperature: float = 0.7
    rank: int = 0
    features: Dict[str, float] = field(default_factory=dict)
    predicted_score: Optional[float] = None
    reward: Optional[RewardBreakdown] = None
    search_results: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "reasoning": self.reasoning,
            "source": self.source,
            "temperature": self.temperature,
            "rank": self.rank,
            "features": self.features,
            "predicted_score": self.predicted_score,
            "reward": self.reward.to_dict() if self.reward else None,
            "search_results": self.search_results,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QueryCandidate":
        reward = data.get("reward")
        return cls(
            query=data.get("query", ""),
            reasoning=data.get("reasoning", ""),
            source=data.get("source", "initial"),
            temperature=float(data.get("temperature", 0.7)),
            rank=int(data.get("rank", 0)),
            features={k: float(v) for k, v in dict(data.get("features", {})).items()},
            predicted_score=(
                float(data["predicted_score"])
                if data.get("predicted_score") is not None
                else None
            ),
            reward=RewardBreakdown.from_dict(reward) if reward else None,
            search_results=list(data.get("search_results", [])),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class SearchPolicyExample:
    """一条可用于训练的组样本。"""

    stage: str
    paragraph_index: int
    paragraph_title: str
    paragraph_content: str
    latest_summary: str
    previous_queries: List[str] = field(default_factory=list)
    candidates: List[QueryCandidate] = field(default_factory=list)
    selected_query: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "paragraph_index": self.paragraph_index,
            "paragraph_title": self.paragraph_title,
            "paragraph_content": self.paragraph_content,
            "latest_summary": self.latest_summary,
            "previous_queries": self.previous_queries,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "selected_query": self.selected_query,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SearchPolicyExample":
        return cls(
            stage=data.get("stage", "initial"),
            paragraph_index=int(data.get("paragraph_index", 0)),
            paragraph_title=data.get("paragraph_title", ""),
            paragraph_content=data.get("paragraph_content", ""),
            latest_summary=data.get("latest_summary", ""),
            previous_queries=list(data.get("previous_queries", [])),
            candidates=[
                QueryCandidate.from_dict(item)
                for item in list(data.get("candidates", []))
            ],
            selected_query=data.get("selected_query", ""),
            created_at=data.get("created_at", datetime.now().isoformat()),
        )
