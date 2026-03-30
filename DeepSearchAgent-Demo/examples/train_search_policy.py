"""
搜索策略训练示例

运行方式：
python examples/train_search_policy.py --query "2025年人工智能发展趋势"
"""

import argparse
from pathlib import Path

from src import create_agent


def parse_args():
    parser = argparse.ArgumentParser(description="训练 DeepSearchAgent 的搜索策略")
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="用于采集训练样本的研究主题",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="训练样本输出路径，默认使用配置里的 TRAINING_DATASET_PATH",
    )
    parser.add_argument(
        "--policy-path",
        type=str,
        default=None,
        help="策略文件输出路径，默认使用配置里的 SEARCH_POLICY_PATH",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    agent = create_agent()

    result = agent.optimize_search_policy(
        query=args.query,
        dataset_path=args.dataset_path,
        output_path=args.policy_path,
    )

    print("\n=== 搜索策略训练完成 ===")
    print(f"样本数量: {result['example_count']}")
    print(f"策略文件: {result['policy_path']}")
    print(f"最终权重: {result['weights']}")
    print(f"训练曲线: {result['history']}")


if __name__ == "__main__":
    main()
