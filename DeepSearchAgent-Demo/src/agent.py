"""
Deep Search Agent主类
整合所有模块，实现完整的深度搜索流程
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

from .llms import DeepSeekLLM, OpenAILLM, BaseLLM
from .nodes import (
    ReportStructureNode,
    FirstSearchNode, 
    ReflectionNode,
    FirstSummaryNode,
    ReflectionSummaryNode,
    ReportFormattingNode
)
from .state import State, SearchCandidateRecord, SearchDecision
from .training import (
    GRPOSearchTrainer,
    QueryCandidate,
    SearchPolicyExample,
    SearchPolicyModel,
    SearchRewardModel,
)
from .tools import tavily_search
from .utils import Config, load_config, format_search_results_for_prompt


class DeepSearchAgent:
    """Deep Search Agent主类"""
    
    def __init__(self, config: Optional[Config] = None):
        """
        初始化Deep Search Agent
        
        Args:
            config: 配置对象，如果不提供则自动加载
        """
        # 加载配置
        self.config = config or load_config()
        
        # 初始化LLM客户端
        self.llm_client = self._initialize_llm()
        
        # 初始化节点
        self._initialize_nodes()

        # 初始化搜索策略优化模块
        self._initialize_search_policy()
        
        # 状态
        self.state = State()

        # 训练样本缓存
        self.training_examples: List[SearchPolicyExample] = []
        
        # 确保输出目录存在
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        print(f"Deep Search Agent 已初始化")
        print(f"使用LLM: {self.llm_client.get_model_info()}")
    
    def _initialize_llm(self) -> BaseLLM:
        """初始化LLM客户端"""
        if self.config.default_llm_provider == "deepseek":
            return DeepSeekLLM(
                api_key=self.config.deepseek_api_key,
                model_name=self.config.deepseek_model
            )
        elif self.config.default_llm_provider == "openai":
            return OpenAILLM(
                api_key=self.config.openai_api_key,
                model_name=self.config.openai_model
            )
        else:
            raise ValueError(f"不支持的LLM提供商: {self.config.default_llm_provider}")
    
    def _initialize_nodes(self):
        """初始化处理节点"""
        self.first_search_node = FirstSearchNode(self.llm_client)
        self.reflection_node = ReflectionNode(self.llm_client)
        self.first_summary_node = FirstSummaryNode(self.llm_client)
        self.reflection_summary_node = ReflectionSummaryNode(self.llm_client)
        self.report_formatting_node = ReportFormattingNode(self.llm_client)

    def _initialize_search_policy(self):
        """初始化搜索策略选择器和 reward model。"""
        policy_path = Path(self.config.search_policy_path)
        policy_path.parent.mkdir(parents=True, exist_ok=True)
        Path(self.config.training_dataset_path).parent.mkdir(parents=True, exist_ok=True)

        if policy_path.exists():
            self.search_policy = SearchPolicyModel.load(str(policy_path))
        else:
            self.search_policy = SearchPolicyModel()

        self.reward_model = SearchRewardModel()

    def _candidate_temperatures(self, count: Optional[int] = None) -> List[float]:
        """根据配置生成候选查询的采样温度。"""
        target_count = count or self.config.search_candidate_count
        temperatures = list(self.config.search_candidate_temperatures or (0.7,))
        if not temperatures:
            temperatures = [0.7]
        while len(temperatures) < target_count:
            temperatures.append(temperatures[-1])
        return temperatures[:target_count]

    def _build_policy_context(self, paragraph_index: int, latest_summary: str = "") -> Dict[str, Any]:
        """构建搜索策略打分所需的上下文。"""
        paragraph = self.state.paragraphs[paragraph_index]
        return self.search_policy.build_context(
            title=paragraph.title,
            content=paragraph.content,
            latest_summary=latest_summary,
            previous_queries=paragraph.research.get_previous_queries(),
        )

    def _generate_query_candidates(
        self,
        node,
        input_data: Dict[str, Any],
        stage: str,
        paragraph_index: int,
    ) -> List[QueryCandidate]:
        """为当前搜索状态采样多个候选 query。"""
        candidate_count = self.config.search_candidate_count if self.config.enable_search_policy else 1
        context = self._build_policy_context(
            paragraph_index,
            input_data.get("paragraph_latest_state", ""),
        )

        candidates: List[QueryCandidate] = []
        seen_queries = set()
        for rank, temperature in enumerate(self._candidate_temperatures(candidate_count), start=1):
            output = node.run(input_data, temperature=temperature)
            query = output.get("search_query", "").strip()
            if not query or query in seen_queries:
                continue
            seen_queries.add(query)

            candidate = QueryCandidate(
                query=query,
                reasoning=output.get("reasoning", ""),
                source=stage,
                temperature=temperature,
                rank=rank,
            )
            self.search_policy.score_candidate(candidate, context)
            candidates.append(candidate)

        if not candidates:
            fallback_output = node.run(input_data)
            candidate = QueryCandidate(
                query=fallback_output.get("search_query", "").strip() or "补充研究信息",
                reasoning=fallback_output.get("reasoning", ""),
                source=stage,
                temperature=0.7,
                rank=1,
            )
            self.search_policy.score_candidate(candidate, context)
            candidates.append(candidate)

        return self.search_policy.rank_candidates(candidates, context)

    def _select_search_candidate(
        self,
        node,
        input_data: Dict[str, Any],
        stage: str,
        paragraph_index: int,
    ) -> QueryCandidate:
        """在候选 query 中选择一个用于真实执行。"""
        candidates = self._generate_query_candidates(node, input_data, stage, paragraph_index)
        selected_candidate = candidates[0]

        print(f"  - 候选查询数: {len(candidates)}")
        for candidate in candidates:
            print(
                f"    · score={candidate.predicted_score:.3f} "
                f"temp={candidate.temperature:.1f} query={candidate.query}"
            )

        # 先缓存到 metadata，后续执行完搜索再补 reward 并落状态
        selected_candidate.metadata["candidate_pool"] = [candidate.to_dict() for candidate in candidates]
        return selected_candidate

    def _score_selected_candidate(
        self,
        paragraph_index: int,
        latest_summary: str,
        candidate: QueryCandidate,
        search_results: List[Dict[str, Any]],
    ):
        """基于真实搜索结果给选中的 query 打 reward。"""
        paragraph = self.state.paragraphs[paragraph_index]
        self.reward_model.score_candidate(
            candidate,
            title=paragraph.title,
            content=paragraph.content,
            latest_summary=latest_summary,
            previous_queries=paragraph.research.get_previous_queries(),
            search_results=search_results,
        )

    def _record_search_decision(self, paragraph_index: int, stage: str, selected_candidate: QueryCandidate):
        """把候选查询、policy 分数和 reward 拆解写进状态。"""
        candidate_pool = selected_candidate.metadata.get("candidate_pool", [])
        candidates = []
        for item in candidate_pool:
            reward_breakdown = {}
            if item.get("reward"):
                reward_breakdown = {
                    key: value
                    for key, value in item["reward"].items()
                    if isinstance(value, (int, float))
                }
            candidates.append(
                SearchCandidateRecord(
                    query=item.get("query", ""),
                    reasoning=item.get("reasoning", ""),
                    temperature=float(item.get("temperature", 0.7)),
                    predicted_score=item.get("predicted_score"),
                    features=dict(item.get("features", {})),
                    reward_breakdown=reward_breakdown,
                )
            )

        selected_reward = selected_candidate.reward.to_dict() if selected_candidate.reward else {}
        self.state.paragraphs[paragraph_index].research.add_search_decision(
            SearchDecision(
                stage=stage,
                selected_query=selected_candidate.query,
                selected_reasoning=selected_candidate.reasoning,
                selected_score=selected_candidate.predicted_score,
                selected_reward={
                    key: value
                    for key, value in selected_reward.items()
                    if isinstance(value, (int, float))
                },
                candidates=candidates,
            )
        )
    
    def research(self, query: str, save_report: bool = True) -> str:
        """
        执行深度研究
        
        Args:
            query: 研究查询
            save_report: 是否保存报告到文件
            
        Returns:
            最终报告内容
        """
        print(f"\n{'='*60}")
        print(f"开始深度研究: {query}")
        print(f"{'='*60}")
        
        try:
            self.state = State()
            # Step 1: 生成报告结构
            self._generate_report_structure(query)
            
            # Step 2: 处理每个段落
            self._process_paragraphs()
            
            # Step 3: 生成最终报告
            final_report = self._generate_final_report()
            
            # Step 4: 保存报告
            if save_report:
                self._save_report(final_report)
            
            print(f"\n{'='*60}")
            print("深度研究完成！")
            print(f"{'='*60}")
            
            return final_report
            
        except Exception as e:
            print(f"研究过程中发生错误: {str(e)}")
            raise e
    
    def _generate_report_structure(self, query: str):
        """生成报告结构"""
        print(f"\n[步骤 1] 生成报告结构...")
        
        # 创建报告结构节点
        report_structure_node = ReportStructureNode(self.llm_client, query)
        
        # 生成结构并更新状态
        self.state = report_structure_node.mutate_state(state=self.state)
        
        print(f"报告结构已生成，共 {len(self.state.paragraphs)} 个段落:")
        for i, paragraph in enumerate(self.state.paragraphs, 1):
            print(f"  {i}. {paragraph.title}")
    
    def _process_paragraphs(self):
        """处理所有段落"""
        total_paragraphs = len(self.state.paragraphs)
        
        for i in range(total_paragraphs):
            print(f"\n[步骤 2.{i+1}] 处理段落: {self.state.paragraphs[i].title}")
            print("-" * 50)
            
            # 初始搜索和总结
            self._initial_search_and_summary(i)
            
            # 反思循环
            self._reflection_loop(i)
            
            # 标记段落完成
            self.state.paragraphs[i].research.mark_completed()
            
            progress = (i + 1) / total_paragraphs * 100
            print(f"段落处理完成 ({progress:.1f}%)")
    
    def _initial_search_and_summary(self, paragraph_index: int):
        """执行初始搜索和总结"""
        paragraph = self.state.paragraphs[paragraph_index]
        
        # 准备搜索输入
        search_input = {
            "title": paragraph.title,
            "content": paragraph.content
        }
        
        # 生成候选搜索查询，并用策略打分选择
        print("  - 生成搜索查询...")
        selected_candidate = self._select_search_candidate(
            self.first_search_node,
            search_input,
            stage="initial",
            paragraph_index=paragraph_index,
        )
        search_query = selected_candidate.query
        reasoning = selected_candidate.reasoning
        
        print(f"  - 搜索查询: {search_query}")
        print(f"  - 推理: {reasoning}")
        
        # 执行搜索
        print("  - 执行网络搜索...")
        search_results = tavily_search(
            search_query,
            max_results=self.config.max_search_results,
            timeout=self.config.search_timeout,
            api_key=self.config.tavily_api_key
        )
        
        if search_results:
            print(f"  - 找到 {len(search_results)} 个搜索结果")
            for j, result in enumerate(search_results, 1):
                print(f"    {j}. {result['title'][:50]}...")
        else:
            print("  - 未找到搜索结果")

        # 记录 reward 和决策轨迹
        self._score_selected_candidate(
            paragraph_index=paragraph_index,
            latest_summary="",
            candidate=selected_candidate,
            search_results=search_results,
        )
        candidate_pool = []
        for item in selected_candidate.metadata.get("candidate_pool", []):
            if item.get("query") == selected_candidate.query:
                item["reward"] = selected_candidate.reward.to_dict() if selected_candidate.reward else None
            candidate_pool.append(item)
        selected_candidate.metadata["candidate_pool"] = candidate_pool
        self._record_search_decision(paragraph_index, "initial", selected_candidate)
        
        # 更新状态中的搜索历史
        paragraph.research.add_search_results(search_query, search_results)
        
        # 生成初始总结
        print("  - 生成初始总结...")
        summary_input = {
            "title": paragraph.title,
            "content": paragraph.content,
            "search_query": search_query,
            "search_results": format_search_results_for_prompt(
                search_results, self.config.max_content_length
            )
        }
        
        # 更新状态
        self.state = self.first_summary_node.mutate_state(
            summary_input, self.state, paragraph_index
        )
        
        print("  - 初始总结完成")
    
    def _reflection_loop(self, paragraph_index: int):
        """执行反思循环"""
        for reflection_i in range(self.config.max_reflections):
            paragraph = self.state.paragraphs[paragraph_index]
            print(f"  - 反思 {reflection_i + 1}/{self.config.max_reflections}...")
            
            # 准备反思输入
            reflection_input = {
                "title": paragraph.title,
                "content": paragraph.content,
                "paragraph_latest_state": paragraph.research.latest_summary
            }
            
            # 生成候选反思查询，并用策略选择
            selected_candidate = self._select_search_candidate(
                self.reflection_node,
                reflection_input,
                stage="reflection",
                paragraph_index=paragraph_index,
            )
            search_query = selected_candidate.query
            reasoning = selected_candidate.reasoning
            
            print(f"    反思查询: {search_query}")
            print(f"    反思推理: {reasoning}")
            
            # 执行反思搜索
            search_results = tavily_search(
                search_query,
                max_results=self.config.max_search_results,
                timeout=self.config.search_timeout,
                api_key=self.config.tavily_api_key
            )
            
            if search_results:
                print(f"    找到 {len(search_results)} 个反思搜索结果")

            self._score_selected_candidate(
                paragraph_index=paragraph_index,
                latest_summary=paragraph.research.latest_summary,
                candidate=selected_candidate,
                search_results=search_results,
            )
            candidate_pool = []
            for item in selected_candidate.metadata.get("candidate_pool", []):
                if item.get("query") == selected_candidate.query:
                    item["reward"] = selected_candidate.reward.to_dict() if selected_candidate.reward else None
                candidate_pool.append(item)
            selected_candidate.metadata["candidate_pool"] = candidate_pool
            self._record_search_decision(paragraph_index, "reflection", selected_candidate)
            
            # 更新搜索历史
            paragraph.research.add_search_results(search_query, search_results)
            
            # 生成反思总结
            reflection_summary_input = {
                "title": paragraph.title,
                "content": paragraph.content,
                "search_query": search_query,
                "search_results": format_search_results_for_prompt(
                    search_results, self.config.max_content_length
                ),
                "paragraph_latest_state": paragraph.research.latest_summary
            }
            
            # 更新状态
            self.state = self.reflection_summary_node.mutate_state(
                reflection_summary_input, self.state, paragraph_index
            )
            
            print(f"    反思 {reflection_i + 1} 完成")
    
    def _generate_final_report(self) -> str:
        """生成最终报告"""
        print(f"\n[步骤 3] 生成最终报告...")
        
        # 准备报告数据
        report_data = []
        for paragraph in self.state.paragraphs:
            report_data.append({
                "title": paragraph.title,
                "paragraph_latest_state": paragraph.research.latest_summary
            })
        
        # 格式化报告
        try:
            final_report = self.report_formatting_node.run(report_data)
        except Exception as e:
            print(f"LLM格式化失败，使用备用方法: {str(e)}")
            final_report = self.report_formatting_node.format_report_manually(
                report_data, self.state.report_title
            )
        
        # 更新状态
        self.state.final_report = final_report
        self.state.mark_completed()
        
        print("最终报告生成完成")
        return final_report
    
    def _save_report(self, report_content: str):
        """保存报告到文件"""
        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        query_safe = "".join(c for c in self.state.query if c.isalnum() or c in (' ', '-', '_')).rstrip()
        query_safe = query_safe.replace(' ', '_')[:30]
        
        filename = f"deep_search_report_{query_safe}_{timestamp}.md"
        filepath = os.path.join(self.config.output_dir, filename)
        
        # 保存报告
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"报告已保存到: {filepath}")
        
        # 保存状态（如果配置允许）
        if self.config.save_intermediate_states:
            state_filename = f"state_{query_safe}_{timestamp}.json"
            state_filepath = os.path.join(self.config.output_dir, state_filename)
            self.state.save_to_file(state_filepath)
            print(f"状态已保存到: {state_filepath}")

    def _build_training_example(
        self,
        paragraph_index: int,
        stage: str,
        latest_summary: str,
        candidates: List[QueryCandidate],
        selected_query: str,
    ) -> SearchPolicyExample:
        paragraph = self.state.paragraphs[paragraph_index]
        return SearchPolicyExample(
            stage=stage,
            paragraph_index=paragraph_index,
            paragraph_title=paragraph.title,
            paragraph_content=paragraph.content,
            latest_summary=latest_summary,
            previous_queries=paragraph.research.get_previous_queries(),
            candidates=candidates,
            selected_query=selected_query,
        )

    def _collect_training_step(
        self,
        node,
        input_data: Dict[str, Any],
        paragraph_index: int,
        stage: str,
    ) -> QueryCandidate:
        """
        采集一组候选 query，执行搜索并打 reward。
        训练时使用 reward 最高的 candidate 继续往下推进。
        """
        latest_summary = input_data.get("paragraph_latest_state", "")
        candidates = self._generate_query_candidates(node, input_data, stage, paragraph_index)

        print(f"  - 训练采样候选数: {len(candidates)}")
        for candidate in candidates:
            candidate.search_results = tavily_search(
                candidate.query,
                max_results=self.config.max_search_results,
                timeout=self.config.search_timeout,
                api_key=self.config.tavily_api_key,
            )
            self._score_selected_candidate(
                paragraph_index=paragraph_index,
                latest_summary=latest_summary,
                candidate=candidate,
                search_results=candidate.search_results,
            )
            print(
                f"    · reward={candidate.reward.total:.3f} "
                f"score={candidate.predicted_score:.3f} query={candidate.query}"
            )

        selected_candidate = max(
            candidates,
            key=lambda candidate: candidate.reward.total if candidate.reward else 0.0,
        )
        selected_candidate.metadata["candidate_pool"] = [candidate.to_dict() for candidate in candidates]
        self._record_search_decision(paragraph_index, stage, selected_candidate)
        self.training_examples.append(
            self._build_training_example(
                paragraph_index=paragraph_index,
                stage=stage,
                latest_summary=latest_summary,
                candidates=candidates,
                selected_query=selected_candidate.query,
            )
        )
        return selected_candidate

    def collect_policy_training_data(
        self,
        query: str,
        output_path: Optional[str] = None,
    ) -> List[SearchPolicyExample]:
        """
        按当前工作流回放一遍搜索过程，但在每个搜索状态下收集完整候选组与 reward。
        """
        print(f"\n{'='*60}")
        print(f"开始采集搜索策略训练数据: {query}")
        print(f"{'='*60}")

        self.state = State()
        self.training_examples = []

        self._generate_report_structure(query)
        for paragraph_index in range(len(self.state.paragraphs)):
            paragraph = self.state.paragraphs[paragraph_index]
            print(f"\n[训练采集 {paragraph_index + 1}] {paragraph.title}")

            initial_input = {
                "title": paragraph.title,
                "content": paragraph.content,
            }
            selected_initial = self._collect_training_step(
                self.first_search_node,
                initial_input,
                paragraph_index,
                stage="initial",
            )
            paragraph.research.add_search_results(
                selected_initial.query,
                selected_initial.search_results,
            )
            initial_summary_input = {
                "title": paragraph.title,
                "content": paragraph.content,
                "search_query": selected_initial.query,
                "search_results": format_search_results_for_prompt(
                    selected_initial.search_results,
                    self.config.max_content_length,
                ),
            }
            self.state = self.first_summary_node.mutate_state(
                initial_summary_input,
                self.state,
                paragraph_index,
            )

            for _ in range(self.config.max_reflections):
                paragraph = self.state.paragraphs[paragraph_index]
                reflection_input = {
                    "title": paragraph.title,
                    "content": paragraph.content,
                    "paragraph_latest_state": paragraph.research.latest_summary,
                }
                selected_reflection = self._collect_training_step(
                    self.reflection_node,
                    reflection_input,
                    paragraph_index,
                    stage="reflection",
                )
                paragraph.research.add_search_results(
                    selected_reflection.query,
                    selected_reflection.search_results,
                )
                reflection_summary_input = {
                    "title": paragraph.title,
                    "content": paragraph.content,
                    "search_query": selected_reflection.query,
                    "search_results": format_search_results_for_prompt(
                        selected_reflection.search_results,
                        self.config.max_content_length,
                    ),
                    "paragraph_latest_state": paragraph.research.latest_summary,
                }
                self.state = self.reflection_summary_node.mutate_state(
                    reflection_summary_input,
                    self.state,
                    paragraph_index,
                )

            self.state.paragraphs[paragraph_index].research.mark_completed()

        save_path = output_path or self.config.training_dataset_path
        GRPOSearchTrainer.save_examples(self.training_examples, save_path)
        print(f"训练样本已保存到: {save_path}")
        return self.training_examples

    def train_search_policy(
        self,
        dataset_path: Optional[str] = None,
        output_path: Optional[str] = None,
        epochs: Optional[int] = None,
        learning_rate: Optional[float] = None,
    ) -> Dict[str, Any]:
        """根据采集好的训练样本更新搜索策略。"""
        dataset_file = dataset_path or self.config.training_dataset_path
        policy_output = output_path or self.config.search_policy_path

        examples = GRPOSearchTrainer.load_examples(dataset_file)
        trainer = GRPOSearchTrainer(
            policy=self.search_policy,
            learning_rate=learning_rate or self.config.policy_learning_rate,
        )
        history = trainer.train(examples, epochs=epochs or self.config.policy_epochs)
        policy_path = trainer.save_policy(policy_output)

        self.search_policy = trainer.policy

        return {
            "dataset_path": dataset_file,
            "policy_path": policy_path,
            "example_count": len(examples),
            "history": history,
            "weights": self.search_policy.weights.to_dict(),
        }

    def optimize_search_policy(
        self,
        query: str,
        dataset_path: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """一键完成训练样本采集和搜索策略训练。"""
        self.collect_policy_training_data(query, output_path=dataset_path)
        return self.train_search_policy(
            dataset_path=dataset_path,
            output_path=output_path,
        )
    
    def get_progress_summary(self) -> Dict[str, Any]:
        """获取进度摘要"""
        return self.state.get_progress_summary()
    
    def load_state(self, filepath: str):
        """从文件加载状态"""
        self.state = State.load_from_file(filepath)
        print(f"状态已从 {filepath} 加载")
    
    def save_state(self, filepath: str):
        """保存状态到文件"""
        self.state.save_to_file(filepath)
        print(f"状态已保存到 {filepath}")


def create_agent(config_file: Optional[str] = None) -> DeepSearchAgent:
    """
    创建Deep Search Agent实例的便捷函数
    
    Args:
        config_file: 配置文件路径
        
    Returns:
        DeepSearchAgent实例
    """
    config = load_config(config_file)
    return DeepSearchAgent(config)
