"""
GRPO 风格搜索策略训练器
使用组内相对奖励更新线性搜索策略权重
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

from .policy import SearchPolicyModel
from .types import QueryCandidate, SearchPolicyExample


class GRPOSearchTrainer:
    """
    轻量 GRPO-style trainer。
    不是深度 RL 的全参版本，而是把“组内相对优势”落到 query policy 权重更新上。
    """

    def __init__(
        self,
        policy: Optional[SearchPolicyModel] = None,
        learning_rate: float = 0.15,
    ):
        self.policy = policy or SearchPolicyModel()
        self.learning_rate = learning_rate

    @staticmethod
    def _candidate_reward(candidate: QueryCandidate) -> float:
        if candidate.reward is None:
            return 0.0
        return candidate.reward.total

    def train_group(self, example: SearchPolicyExample) -> Dict[str, float]:
        if not example.candidates:
            return {"group_mean_reward": 0.0, "best_reward": 0.0}

        rewards = [self._candidate_reward(candidate) for candidate in example.candidates]
        baseline = mean(rewards)

        for candidate in example.candidates:
            advantage = self._candidate_reward(candidate) - baseline
            features = candidate.features or {}
            for component_name in self.policy.weights.component_names():
                current_value = getattr(self.policy.weights, component_name)
                feature_value = features.get(component_name, 0.0)
                updated_value = current_value + self.learning_rate * advantage * feature_value
                setattr(self.policy.weights, component_name, updated_value)

        self.policy.normalize_weights()

        return {
            "group_mean_reward": baseline,
            "best_reward": max(rewards) if rewards else 0.0,
        }

    def train(
        self,
        examples: List[SearchPolicyExample],
        epochs: int = 4,
        shuffle: bool = True,
    ) -> Dict[str, List[float]]:
        history = {
            "mean_reward": [],
            "best_reward": [],
        }

        working_examples = list(examples)
        if not working_examples:
            return history

        for _ in range(epochs):
            if shuffle:
                random.shuffle(working_examples)

            epoch_means = []
            epoch_bests = []
            for example in working_examples:
                metrics = self.train_group(example)
                epoch_means.append(metrics["group_mean_reward"])
                epoch_bests.append(metrics["best_reward"])

            history["mean_reward"].append(mean(epoch_means) if epoch_means else 0.0)
            history["best_reward"].append(mean(epoch_bests) if epoch_bests else 0.0)

        return history

    def save_policy(self, filepath: str) -> str:
        return self.policy.save(filepath)

    @staticmethod
    def save_examples(examples: List[SearchPolicyExample], filepath: str) -> str:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file_obj:
            for example in examples:
                file_obj.write(json.dumps(example.to_dict(), ensure_ascii=False) + "\n")
        return str(path)

    @staticmethod
    def load_examples(filepath: str) -> List[SearchPolicyExample]:
        path = Path(filepath)
        examples: List[SearchPolicyExample] = []
        with path.open("r", encoding="utf-8") as file_obj:
            for line in file_obj:
                line = line.strip()
                if not line:
                    continue
                examples.append(SearchPolicyExample.from_dict(json.loads(line)))
        return examples
