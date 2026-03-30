from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parent
REPO = ROOT / "DeepSearchAgent-Demo"
OUTPUT = ROOT / "DeepSearchAgent_Demo_Codex.html"
SHELL_PATH = Path("/Users/mijiatong/Code/nanobot/generate_project_report_shell.py")
FONT_SRC = Path("/Users/mijiatong/Code/nanobot/assets/fonts")
FONT_DEST = ROOT / "assets" / "fonts"


def load_shell_module():
    spec = importlib.util.spec_from_file_location("project_report_shell", SHELL_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载页面壳脚本: {SHELL_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_local_fonts() -> None:
    FONT_DEST.mkdir(parents=True, exist_ok=True)
    for font_file in FONT_SRC.iterdir():
        if font_file.is_file():
            shutil.copy2(font_file, FONT_DEST / font_file.name)


def read_snippet(relative_path: str, start: int, end: int) -> str:
    target = REPO / relative_path
    lines = target.read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[start - 1:end])


def make_card(
    label: str,
    relative_path: str,
    start: int,
    end: int,
    *,
    language: str = "python",
    line_notes: list[str] | None = None,
) -> dict[str, object]:
    return {
        "label": label,
        "file": relative_path,
        "line_range": f"L{start}-L{end}",
        "language": language,
        "code": read_snippet(relative_path, start, end),
        "line_notes": line_notes,
    }


def local_image(relative_path: str) -> str:
    return f"./DeepSearchAgent-Demo/{relative_path}"


def build_sections() -> list[dict[str, object]]:
    overview_html = dedent(
        f"""
        <p>这个仓库最适合拿来做源码学习，不是因为它功能最全，而是因为它把 Deep Search 的关键链路写得非常直白：
        一个 <code>DeepSearchAgent</code> 主控类串起结构生成、段落搜索、反思补搜、总结更新和最终格式化；
        每一步都能从文件名直接找到责任边界。</p>
        <p>如果你正在做面试准备，这个项目也有一个特别好的优点：它几乎没有框架噪音。你可以围绕
        “为什么先生成研究大纲、为什么每段都要反思、为什么需要状态对象、为什么要抽象 provider”
        这几条主线来讲，而不用陷入大型框架的隐式调度。</p>
        <h3>先按这个顺序读</h3>
        <ul>
          <li><code>src/agent.py</code>：先看主流程，搞清楚 pipeline 真实长什么样。</li>
          <li><code>src/nodes/</code>：再看每个节点到底产出什么 JSON、修改什么状态。</li>
          <li><code>src/prompts/prompts.py</code>：理解为什么这个 demo 不靠框架也能稳定串起来。</li>
          <li><code>src/state/state.py</code> 与 <code>examples/streamlit_app.py</code>：最后看进度、恢复和 UI。</li>
        </ul>
        <h3>读仓库时最需要分清的三件事</h3>
        <ul>
          <li>README 和面试叙事会讲“深度研究能力”，但真实代码里最核心的是一个显式串行 workflow。</li>
          <li>reflection loop 已经实现了，但停止条件是固定次数，不是“信息充分就提前停”。</li>
          <li>state 持久化和 resume 的基础设施已经有了，但自动 checkpoint 仍然比较轻量。</li>
        </ul>
        <div style="display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:14px; margin-top:20px;">
          <img alt="Deep Search Agent 截图 1" src="{local_image('img/1.png')}" style="width:100%; border-radius:18px; border:1px solid #d0d7de; box-shadow:0 8px 20px rgba(31,35,40,0.06);" />
          <img alt="Deep Search Agent 截图 2" src="{local_image('img/2.png')}" style="width:100%; border-radius:18px; border:1px solid #d0d7de; box-shadow:0 8px 20px rgba(31,35,40,0.06);" />
          <img alt="Deep Search Agent 截图 3" src="{local_image('img/3.png')}" style="width:100%; border-radius:18px; border:1px solid #d0d7de; box-shadow:0 8px 20px rgba(31,35,40,0.06);" />
        </div>
        """
    ).strip()

    workflow_html = dedent(
        """
        <p><code>DeepSearchAgent.research()</code> 不是一个“神秘 agent loop”，而是非常明确的三段式主控：
        先生成报告结构，再逐段做搜索与反思，最后统一格式化输出。这个设计让你一眼就能把项目讲成
        “研究计划 → 证据采集 → 结果整合”的链条。</p>
        <h3>1. 结构先行，而不是直接搜</h3>
        <p>项目先把用户 query 变成最多五个段落的研究大纲，然后再逐段处理。这样做的价值是把“大问题”拆成了
        多个可搜索、可反思、可汇总的小问题，避免一上来就把所有搜索结果混成一锅。</p>
        <h3>2. 每个段落都走同一套固定工序</h3>
        <p>单段落的顺序是：先生成搜索 query，调用 Tavily 拿结果，再生成首次 summary；接着进入固定轮数的
        reflection loop，让模型根据当前段落最新状态继续补搜和改写。这种“先起草、再补全”的结构很像人类做研究时的草稿迭代。</p>
        <h3>3. 这里的 reflection 是固定轮，不是自适应停机</h3>
        <p>代码里反思循环直接写成 <code>for reflection_i in range(self.config.max_reflections)</code>。这说明当前 demo
        已经具备反思机制，但还没有实现“证据足够则提前停止”的判断器。面试时把这一点讲清楚，反而更显得你是基于代码在说话。</p>
        """
    ).strip()

    nodes_html = dedent(
        """
        <p>这个项目最值得学的地方之一，是把“搜什么”“怎么写”“怎么整合”拆成了不同节点，而不是让一个大 prompt
        从头包到尾。这样的好处是每一层输入输出都能单独校验，也更方便你在工程上替换实现。</p>
        <h3>Search node 负责决定下一步搜什么</h3>
        <p><code>FirstSearchNode</code> 和 <code>ReflectionNode</code> 都只返回两个字段：
        <code>search_query</code> 和 <code>reasoning</code>。也就是说，search node 的职责是规划检索，而不是直接生成段落。</p>
        <h3>Summary node 负责把证据写回状态</h3>
        <p><code>FirstSummaryNode</code> 负责基于初次搜索结果生成段落草稿，
        <code>ReflectionSummaryNode</code> 则在补充证据后覆盖 <code>latest_summary</code>，并把
        <code>reflection_iteration</code> 加一。这里的“状态写回”是整条 workflow 能持续推进的关键。</p>
        <h3>Formatting node 负责最终 Markdown 报告</h3>
        <p>格式化节点只关心所有段落的最终版本。如果 LLM 格式化失败，还会回退到手动拼接 Markdown 的备用路径。
        这使得“研究流程成功但最终排版失败”不会直接导致全盘失败。</p>
        """
    ).strip()

    prompts_html = dedent(
        """
        <p>如果说这个项目的“框架替代品”是什么，那答案就是这些 prompt contract。
        它没有引入 LangGraph 或 LangChain，但它用 JSON Schema、节点职责和清洗函数，把每一步都约束得足够明确。</p>
        <h3>Prompt 里最重要的是结构化输出</h3>
        <p>无论是报告结构、首次搜索、反思搜索还是最终格式化，prompt 都显式给出了输入和输出 schema。
        这让节点不必依赖模糊文本约定，而是可以围绕固定字段做解析。</p>
        <h3>真实工程价值在于“解析失败也能继续”</h3>
        <p><code>report_structure_node.py</code> 在 JSON 解析失败时会尝试二次提取，
        再不行就回退到默认两段结构；summary 节点如果拿到的不是 JSON，也会直接返回清理后的文本。
        这种容错虽然简单，但非常适合 demo 向工程实现靠近。</p>
        """
    ).strip()

    state_model_html = dedent(
        """
        <p><code>State</code> 这一层解决的不是“存一份最终结果”这么简单，而是把研究过程拆成可记录、可恢复、可可视化的对象：
        搜过什么、每段当前写到哪、反思进行了几轮、整份报告有没有完成，都有对应字段。</p>
        <h3>状态粒度是按段落和搜索结果组织的</h3>
        <p><code>Search</code> 记录单条搜索结果，<code>Research</code> 记录某一段的搜索历史、最新总结和反思次数，
        <code>Paragraph</code> 把规划内容和研究进度绑在一起，<code>State</code> 再把整份报告串起来。</p>
        <h3>这层最适合面试时怎么讲</h3>
        <p>你可以把它概括成“用嵌套 dataclass 保存研究过程”，然后按 <code>Search → Research → Paragraph → State</code>
        的顺序往上讲。这样既能说明状态层次，也能自然过渡到进度统计、下载 JSON 和恢复执行这些工程问题。</p>
        """
    ).strip()

    resume_html = dedent(
        """
        <p>当前仓库的 resume 能力更像“基础设施已就位”，而不是完整的事务式恢复系统。它已经能把状态序列化成 JSON，
        也能手动加载回 Agent，但自动 checkpoint 仍然比较轻量。</p>
        <h3>已经实现的部分</h3>
        <p>代码已经提供了 <code>to_json()</code>、<code>save_to_file()</code>、<code>load_from_file()</code>，
        主 Agent 也暴露了 <code>save_state()</code> 和 <code>load_state()</code>。这意味着你已经可以在调试、展示或中断后手动恢复时复用这套状态结构。</p>
        <h3>还没完全打通的部分</h3>
        <p>自动保存主要发生在最终保存报告时，并没有在“结构生成后、首次总结后、每轮反思后”都落盘，
        也没有记录当前执行到第几个段落、第几轮 reflection。所以它已经有 resume 的地基，但还没到“断了就能无缝接着跑”的程度。</p>
        """
    ).strip()

    provider_html = dedent(
        """
        <p>这里的 provider abstraction 做得很“薄”，但正因为薄，所以非常清晰。
        <code>BaseLLM</code> 只定义 <code>invoke()</code> 和 <code>get_default_model()</code>；
        上层节点并不关心你底下接的是 DeepSeek 还是 OpenAI。</p>
        <h3>LLM 层的价值：让节点逻辑与供应商 SDK 解耦</h3>
        <p>一旦换模型，只需要换配置和底层 wrapper，节点、prompt、状态流都不用改。
        这也是“无框架实现”里一个很重要的工程化意识：抽象要少，但抽在真正变化频繁的地方。</p>
        """
    ).strip()

    search_layer_html = dedent(
        """
        <p>搜索层目前就是一个很直接的 Tavily 单后端封装：给定 query，返回标题、链接、正文摘要和相关度分数，
        然后上层再决定怎么把这些结果压缩进 summary prompt。</p>
        <h3>Tavily 在这条链路里扮演什么角色</h3>
        <p>search node 只负责“下一步搜什么”，真正把 query 变成外部证据的是 <code>tavily_search()</code>。
        这层存在的意义，就是给整个研究流程提供 grounding，让结果不只依赖模型内部记忆。</p>
        <h3>目前的 trade-off</h3>
        <p><code>src/tools/search.py</code> 的 docstring 写了“支持多种搜索引擎”，但真实实现只接了 Tavily。
        另外，summary prompt 里最终只传了裁剪后的内容文本，标题和链接没有直接参与段落写作，所以 citation 和可追溯性仍有提升空间。</p>
        """
    ).strip()

    streamlit_html = dedent(
        """
        <p>这个 demo 的 Streamlit 页面不是简单包一层输入输出，而是把“研究参数可控、进度可见、过程可下载”都做出来了。
        对学习源码的人来说，这恰好能帮助你把后端状态对象和前端展示联系起来。</p>
        <h3>侧边栏就是运行时控制台</h3>
        <p>API Key、provider、反思次数、搜索结果数、最大内容长度都在 UI 里直接暴露，说明这个项目已经把几个关键成本开关想清楚了。</p>
        <h3>为什么没有直接调用 <code>agent.research()</code></h3>
        <p>因为页面需要逐步更新进度条，所以它选择手动调用
        <code>_generate_report_structure()</code>、<code>_initial_search_and_summary()</code>、<code>_reflection_loop()</code>
        和 <code>_generate_final_report()</code>。这在封装上不够优雅，但在 demo 体验上非常直接。</p>
        <h3>UI 把 state 的价值展示出来了</h3>
        <p>“详细信息”标签页会展开每个段落的最终内容、搜索次数、反思次数；“下载”标签页同时提供 Markdown 报告和 JSON 状态文件。
        换句话说，state 不只是后端数据结构，也是产品层面的可解释性出口。</p>
        """
    ).strip()

    engineering_html = dedent(
        """
        <p>如果把这个项目继续工程化，我会优先做下面五件事，而且每一件都能直接从现有代码推出来，而不是空泛地喊“做优化”。</p>
        <h3>1. 把固定轮反思升级成“证据充分则提前停”</h3>
        <p>现在的停止条件只由 <code>max_reflections</code> 控制。可以补一个 adequacy scorer，基于当前 summary、覆盖度和新信息增量决定是否继续。</p>
        <h3>2. 真正做按步骤 checkpoint 的恢复</h3>
        <p>目前 JSON save/load 已有，但自动持久化还偏弱。可以在“结构生成后、每轮搜索后、每轮 summary 后”落盘，并记录当前 paragraph index 和 reflection index。</p>
        <h3>3. 增加搜索去重、缓存和引用保真</h3>
        <p>当前没有查询去重，也没有把 title/url 明确带进段落写作 prompt。工程化版本应该把 citation 和 evidence trace 一起补上。</p>
        <h3>4. 让配置真正影响执行</h3>
        <p><code>Config</code> 里有 <code>max_paragraphs</code>，但当前代码并没有把它用在结构截断或 prompt 控制上。这类“配置已定义但未落地”的点很适合继续收紧。</p>
        <h3>5. 给主流程提供公开回调，而不是让 UI 调私有方法</h3>
        <p>Streamlit 现在为了显示进度，直接调了多个私有方法。更稳妥的做法是对外暴露事件回调或 generator 式接口，让前端订阅状态更新。</p>
        <p>如果面试官继续问“怎么评估研究报告质量”，你可以顺着这部分回答：
        当前仓库没有正式评测器，所以更适合从覆盖度、证据可追溯性、段落完整性、重复度和成本控制这五个维度提出评估框架。</p>
        """
    ).strip()

    return [
        {
            "id": "project-scope",
            "eyebrow": "Overview",
            "title_html": "这到底是一个什么样的 Deep Search Agent Demo",
            "lead_html": "它不是一个“框架能力秀场”，而是一份很适合拿来做源码学习和面试表达的最小实现。",
            "body_html": overview_html,
        },
        {
            "id": "workflow",
            "layout": "source_pair",
            "eyebrow": "Workflow",
            "title_html": "deep search workflow 是怎么工作的",
            "lead_html": "主控逻辑集中在 <code>src/agent.py</code>，而且写法非常线性：先规划，再逐段研究，再统一格式化。",
            "body_html": workflow_html,
            "note_html": "最重要的源码事实：当前 reflection loop 是固定次数循环，不是动态停机。",
            "source_cards": [
                make_card("主控 research() 流程", "src/agent.py", 76, 103),
                make_card("初始搜索与首次总结", "src/agent.py", 149, 203),
                make_card("固定轮数的 reflection loop", "src/agent.py", 205, 257),
            ],
        },
        {
            "id": "node-collaboration",
            "layout": "source_pair",
            "eyebrow": "Nodes",
            "title_html": "search node、summary node、formatting node 如何协作",
            "lead_html": "这里的节点不是装饰性命名，而是真的把检索规划、证据写作和最终排版拆成了不同责任边界。",
            "body_html": nodes_html,
            "note_html": "面试回答时可以用一句话概括：search 决定“搜什么”，summary 决定“写成什么”，formatting 决定“最后怎么交付”。",
            "source_cards": [
                make_card("FirstSearchNode 生成首次搜索 query", "src/nodes/search_node.py", 43, 73),
                make_card("FirstSummaryNode 生成段落草稿", "src/nodes/summary_node.py", 47, 77),
                make_card("ReflectionSummaryNode 写回状态并累加反思次数", "src/nodes/summary_node.py", 247, 273),
                make_card("FormattingNode 负责最终报告与手动兜底", "src/nodes/formatting_node.py", 112, 160),
            ],
        },
        {
            "id": "prompt-contracts",
            "layout": "source_pair",
            "eyebrow": "Prompts",
            "title_html": "Prompt 设计的重点，是 JSON contract 而不是大而全的提示词",
            "lead_html": "真正支撑这条 pipeline 稳定运行的，是结构化 schema、清洗函数和节点级容错。",
            "body_html": prompts_html,
            "note_html": "这个项目强调“无框架实现”，但它其实把 prompt contract 当成了轻量框架。",
            "source_cards": [
                make_card("报告结构、首次搜索与首次总结 schema", "src/prompts/prompts.py", 118, 171),
                make_card("reflection 与最终格式化 prompt", "src/prompts/prompts.py", 173, 229),
                make_card("结构节点的 JSON 解析与默认回退", "src/nodes/report_structure_node.py", 65, 121),
            ],
        },
        {
            "id": "state-model",
            "layout": "source_pair",
            "eyebrow": "State",
            "title_html": "state 数据模型：研究过程是怎么被结构化保存的",
            "lead_html": "状态层是这个 demo 真正的“研究记忆体”，同时也是 Streamlit 进度展示和下载功能的底座。",
            "body_html": state_model_html,
            "note_html": "先把状态层次讲清，再去谈 resume，逻辑会更顺。",
            "source_cards": [
                make_card("Research 记录搜索历史、最新总结与反思次数", "src/state/state.py", 46, 100),
                make_card("State 负责进度统计与时间戳", "src/state/state.py", 142, 209),
            ],
        },
        {
            "id": "resume-and-persistence",
            "layout": "source_pair",
            "eyebrow": "Resume",
            "title_html": "状态持久化与恢复：当前代码做到哪一步",
            "lead_html": "这里最值得讲的不是“能恢复”，而是“已经有 JSON save/load 地基，但自动 checkpoint 还没完全补齐”。",
            "body_html": resume_html,
            "note_html": "要讲准确：当前代码已经有 JSON save/load 能力，但自动断点恢复还没有完全跑通到每一步。",
            "source_cards": [
                make_card("State 的 JSON 序列化与文件持久化", "src/state/state.py", 223, 258),
                make_card("Agent 侧的 save_report / save_state / load_state", "src/agent.py", 287, 322),
            ],
        },
        {
            "id": "llm-providers",
            "layout": "source_pair",
            "eyebrow": "Providers",
            "title_html": "provider abstraction：为什么这个 demo 值得单独看 LLM 抽象层",
            "lead_html": "这个仓库没有做复杂多路路由，但已经把模型供应商和运行时配置拆到了独立层。",
            "body_html": provider_html,
            "note_html": "这个抽象层的价值不在于花哨，而在于让 workflow 对模型供应商保持稳定。",
            "source_cards": [
                make_card("BaseLLM 抽象定义统一接口", "src/llms/base.py", 10, 47),
                make_card("DeepSeek provider：沿用 OpenAI SDK 但切换 base_url", "src/llms/deepseek.py", 12, 95),
                make_card("OpenAI provider：保持同一 invoke 约定", "src/llms/openai_llm.py", 12, 90),
            ],
        },
        {
            "id": "search-layer",
            "layout": "source_pair",
            "eyebrow": "Search",
            "title_html": "Tavily 搜索层与成本控制开关",
            "lead_html": "搜索工具和运行时预算控制被放在单独一层，这让 deep search 的外部证据来源和成本旋钮都很清楚。",
            "body_html": search_layer_html,
            "note_html": "代码里的成本控制主要依赖三个配置旋钮：反思次数、单次搜索结果数、带入 prompt 的最大内容长度。",
            "source_cards": [
                make_card("Tavily 搜索封装与结果解析", "src/tools/search.py", 30, 82),
                make_card("Config 里的反思、搜索和输出开关", "src/utils/config.py", 11, 35),
            ],
        },
        {
            "id": "streamlit-demo",
            "layout": "source_pair",
            "eyebrow": "Streamlit",
            "title_html": "Streamlit 演示界面如何把研究过程暴露给用户",
            "lead_html": "UI 层的价值不只是“能跑起来”，而是把参数、进度、段落详情和状态下载都直接展示出来。",
            "body_html": streamlit_html,
            "note_html": "这个 demo 为了逐步刷新进度条，选择在 UI 层手动调多个私有方法；这是产品体验优先的取舍。",
            "source_cards": [
                make_card("侧边栏配置：API Key、provider 和研究参数", "examples/streamlit_app.py", 29, 54),
                make_card("execute_research()：按阶段驱动并更新进度条", "examples/streamlit_app.py", 132, 181),
                make_card("display_results()：展示段落详情、搜索历史和下载", "examples/streamlit_app.py", 187, 243),
            ],
        },
        {
            "id": "engineering-next",
            "eyebrow": "Engineering",
            "title_html": "如果继续工程化，这个项目最值得补的五件事",
            "lead_html": "这里不是泛泛而谈的“加缓存、加监控”，而是直接从当前源码能看出来的下一步。",
            "body_html": engineering_html,
        },
    ]


def build_faq() -> list[dict[str, object]]:
    return [
        {
            "question": "这个项目的 deep search workflow 是怎么工作的？",
            "difficulty": "core",
            "difficulty_label": "高频基础",
            "theme": "主流程",
            "tags": ["agent.py", "workflow", "research()", "pipeline"],
            "intent": "面试官想确认你能不能把整条链路讲成一个清晰、可执行的流程，而不是只会说“用了 Agent”。",
            "follow_ups": [
                "为什么要先生成结构，再逐段搜索？",
                "它和一次性大 prompt 搜索有什么不同？",
            ],
            "answer_html": "<p>真实代码里，这个 workflow 是一条显式串行 pipeline。<code>research()</code> 先调用报告结构节点生成段落规划，然后对每个段落依次执行“首次搜索 → 首次总结 → 多轮反思搜索 → 反思总结”，最后把所有段落交给格式化节点生成 Markdown 报告。</p><p>它的关键不在于用了多复杂的框架，而在于先把大问题拆成段落级研究单元，再逐段补全证据。这样每段都能有自己的搜索历史、最新总结和反思次数，也更容易控制成本和追踪进度。</p>",
            "tip_html": "<p>最稳的答法是先给出 3 句主线，再补一句代码事实：当前实现的 reflection stop condition 是固定次数，不是动态充分性判断。</p>",
        },
        {
            "question": "reflection loop 为什么重要？这个仓库里是怎么实现的？",
            "difficulty": "core",
            "difficulty_label": "高频基础",
            "theme": "Reflection",
            "tags": ["reflection", "agent.py", "search_node", "summary_node"],
            "intent": "面试官想看你是否理解“反思”不是口号，而是对搜索策略和内容覆盖的迭代机制。",
            "follow_ups": [
                "它什么时候停止？",
                "如果要更聪明地停下来，你会怎么改？",
            ],
            "answer_html": "<p>reflection loop 的价值是避免一次搜索就草率定稿。项目先生成某段的初始 summary，然后把这个 summary 连同段落标题和规划内容交给 <code>ReflectionNode</code>，让模型思考当前段落还缺什么，并给出新的搜索 query。补搜之后，再由 <code>ReflectionSummaryNode</code> 把新证据合并进最新段落状态。</p><p>当前代码里的停止条件很直接：<code>for reflection_i in range(self.config.max_reflections)</code>。也就是说它已经实现了“反思式研究”，但还没有实现“如果当前证据已经足够，就提前停止”的自适应逻辑。</p>",
            "tip_html": "<p>回答时要主动点出“它已经有 reflection，但仍是 fixed-count loop”，这会让你的表述更像源码 review，而不是背模板。</p>",
        },
        {
            "question": "search node、summary node、formatting node 如何协作？",
            "difficulty": "core",
            "difficulty_label": "高频基础",
            "theme": "节点协作",
            "tags": ["nodes", "JSON contract", "summary", "formatting"],
            "intent": "面试官想看你是否理解节点拆分带来的职责清晰和可替换性。",
            "follow_ups": [
                "为什么不让一个节点从搜索到写作全做完？",
                "哪个节点最适合做 A/B 实验？",
            ],
            "answer_html": "<p><code>FirstSearchNode</code> 和 <code>ReflectionNode</code> 只负责生成搜索 query，不直接写段落；<code>FirstSummaryNode</code> 和 <code>ReflectionSummaryNode</code> 负责把搜索结果变成段落内容，并写回 <code>latest_summary</code>；<code>ReportFormattingNode</code> 则在所有段落都完成后统一生成最终 Markdown 报告。</p><p>这种拆分让数据流很清楚：search 负责“找证据”，summary 负责“写内容”，formatting 负责“交付形态”。如果以后想替换搜索策略、补 citation、增加 evaluator，改动边界也更清晰。</p>",
        },
        {
            "question": "为什么这里强调无框架实现？",
            "difficulty": "advanced",
            "difficulty_label": "进阶追问",
            "theme": "架构取舍",
            "tags": ["no-framework", "architecture", "agent.py", "prompts"],
            "intent": "面试官在看你是否能说明“不用框架”带来的收益与代价，而不是把它当 slogan。",
            "follow_ups": [
                "无框架的好处是什么？代价又是什么？",
                "什么时候你反而会引入 LangGraph？",
            ],
            "answer_html": "<p>这个项目强调无框架，真实含义不是“什么都不用”，而是把复杂度压回到看得见的 Python 代码和 prompt contract 上。主控流程集中在 <code>src/agent.py</code>，节点责任集中在 <code>src/nodes/</code>，结构化约束集中在 <code>src/prompts/prompts.py</code>。对于学习和面试来说，这种写法特别清楚。</p><p>代价也很明显：很多工程能力要自己补，比如更细粒度的 checkpoint、动态分支、并行、回调式状态更新。如果任务越来越复杂，或者需要图式调度和更多条件分支，LangGraph 这类框架就会开始有价值。</p>",
        },
        {
            "question": "provider abstraction 在这个项目里有什么价值？",
            "difficulty": "advanced",
            "difficulty_label": "进阶追问",
            "theme": "LLM 抽象",
            "tags": ["BaseLLM", "DeepSeek", "OpenAI", "provider abstraction"],
            "intent": "面试官想确认你知道什么地方值得抽象，什么地方不需要过度设计。",
            "follow_ups": [
                "如果再加一个 Anthropic provider，你会怎么接？",
                "这个抽象层还缺什么？",
            ],
            "answer_html": "<p>这里的 provider abstraction 很薄，但很有效。<code>BaseLLM</code> 只规定统一的 <code>invoke()</code> 接口和默认模型获取方式；上层节点永远只和这个接口打交道，所以从 DeepSeek 切到 OpenAI，不需要改搜索节点、总结节点和状态管理。</p><p>这种设计的价值在于把变化频繁的“供应商 SDK 差异”隔离到底层，而把稳定的“研究 workflow”保留在上层。对 demo 来说这已经足够了。如果继续工程化，可以再补统一重试、限流、日志和 token 统计。</p>",
        },
        {
            "question": "state 管理解决了什么问题？当前恢复能力到什么程度？",
            "difficulty": "core",
            "difficulty_label": "高频基础",
            "theme": "状态管理",
            "tags": ["State", "JSON", "resume", "progress"],
            "intent": "面试官想看你是否能准确地区分“有状态对象”和“完整断点恢复系统”。",
            "follow_ups": [
                "它现在会在每一步自动保存吗？",
                "如果要支持长任务中断恢复，要补什么字段？",
            ],
            "answer_html": "<p><code>State</code> 把 query、报告标题、段落列表、最终报告、时间戳都串起来；每个段落下还有搜索历史、最新总结和反思次数。这样一来，系统既能做进度统计，也能把研究过程导出成 JSON 供下载或恢复。</p><p>但要讲准确：当前仓库的恢复能力更像基础设施而不是完整自动化方案。代码已经有 <code>save_to_file()</code>、<code>load_from_file()</code>、<code>save_state()</code> 和 <code>load_state()</code>，最终保存报告时也会一起落状态；不过它没有在每个 node 后自动 checkpoint，也没有记录“当前执行到第几个段落第几轮反思”。</p>",
        },
        {
            "question": "如何评估研究报告质量？这个仓库里有正式 evaluator 吗？",
            "difficulty": "deep",
            "difficulty_label": "深挖工程",
            "theme": "评估",
            "tags": ["evaluation", "report quality", "coverage", "citations"],
            "intent": "面试官想知道你能否把“报告写得好”拆成可观测维度，而不是只说用户感觉不错。",
            "follow_ups": [
                "哪些指标是离线评估，哪些适合在线监控？",
                "如何衡量反思轮数是否过多？",
            ],
            "answer_html": "<p>当前这个 demo 仓库没有正式的 evaluator 模块，所以不能说它已经把质量评测闭环写完了。更准确的回答是：它已经具备了构建 evaluator 所需的状态和中间结果，但评估逻辑仍需要补。</p><p>如果要基于现有结构做评估，我会看五个维度：段落覆盖是否匹配大纲、最终报告是否有重复和空泛内容、搜索结果能否追溯到具体证据、反思新增信息是否真的带来增量、以及单位成本下的报告质量。面试时可以再顺手补一句：这正好呼应你面试指南里提到的覆盖度、重复度和成本控制三个维度。</p>",
        },
        {
            "question": "如何控制搜索成本和反思轮数？",
            "difficulty": "advanced",
            "difficulty_label": "进阶追问",
            "theme": "成本控制",
            "tags": ["Config", "max_reflections", "max_search_results", "max_content_length"],
            "intent": "面试官想看你是否能把架构设计和成本开关对应起来。",
            "follow_ups": [
                "哪几个参数最直接影响成本？",
                "如果效果下降，你会优先调哪个？",
            ],
            "answer_html": "<p>当前代码里最直接的三个成本旋钮都在 <code>Config</code>：<code>max_reflections</code> 控制每段最多反思几轮，<code>max_search_results</code> 控制每次 Tavily 返回多少结果，<code>max_content_length</code> 控制带入 summary prompt 的内容长度。它们分别影响搜索调用次数、单次搜索规模和 prompt token 体积。</p><p>不过这还只是静态预算控制。工程化版本还可以补搜索去重、重复 query 惩罚、基于增量信息的 early stop，甚至为不同段落设不同预算。当前 demo 的优点是已经把关键开关暴露出来了，缺点是还没有自适应策略。</p>",
        },
        {
            "question": "为什么这里选择 Tavily？Tavily 在整条链路里扮演什么角色？",
            "difficulty": "core",
            "difficulty_label": "高频基础",
            "theme": "搜索工具",
            "tags": ["Tavily", "search", "evidence", "grounding"],
            "intent": "面试官想确认你理解这个项目的“外部事实来源”到底来自哪里。",
            "follow_ups": [
                "如果 Tavily 不可用怎么办？",
                "为什么 summary prompt 里只传 content，不传 URL？",
            ],
            "answer_html": "<p>Tavily 是这个 demo 的外部检索层，也就是 deep search 能接触真实世界信息的入口。搜索节点只负责产生 query，真正把 query 变成证据的是 <code>tavily_search()</code>：它返回标题、链接、正文摘要和相关度分数，再由上层把内容整理进 summary prompt。</p><p>从源码看，当前实现只接了 Tavily 一个后端，所以它的优点是简单直接，缺点是可用性和后备策略比较单一。另一个细节是：summary prompt 最终只拿到裁剪后的内容文本，URL 和标题没有被明确带进去，因此 grounding 的可追溯性还可以继续加强。</p>",
        },
        {
            "question": "Streamlit demo 为什么不直接调用 public research()，而要手动拆步骤？",
            "difficulty": "deep",
            "difficulty_label": "深挖工程",
            "theme": "前后端接口",
            "tags": ["Streamlit", "private methods", "progress", "UX"],
            "intent": "面试官想看你是否能从产品体验反推接口设计问题。",
            "follow_ups": [
                "这种做法有什么风险？",
                "如果要保持封装性，你会怎么改？",
            ],
            "answer_html": "<p>因为页面要逐步刷新进度条和状态文本，而当前 <code>research()</code> 是一个一次性跑到底的方法，不会在每个阶段把中间进展暴露给 UI。于是 Streamlit 选择直接调 <code>_generate_report_structure()</code>、<code>_initial_search_and_summary()</code>、<code>_reflection_loop()</code> 和 <code>_generate_final_report()</code>，这样用户能看到更细的进度反馈。</p><p>这能换来更好的 demo 体验，但代价是 UI 依赖了私有方法，封装边界被打破。更理想的工程化方案是让 Agent 对外暴露回调、事件流或者 generator 接口，让前端既能拿到阶段性进度，又不用知道内部私有方法名。</p>",
        },
        {
            "question": "如果要继续工程化，你会怎么优化这个项目？",
            "difficulty": "deep",
            "difficulty_label": "深挖工程",
            "theme": "演进方向",
            "tags": ["optimization", "resume", "cache", "evaluation", "citations"],
            "intent": "面试官想看你能不能从现有代码出发给出有优先级的改造路线。",
            "follow_ups": [
                "你会先做哪一项？为什么？",
                "哪些优化最容易带来可感知收益？",
            ],
            "answer_html": "<p>我会先做四个高优先级改造：第一，补按节点 checkpoint 的自动持久化和 resume；第二，给 reflection loop 增加 adequacy 判断，支持提前停止；第三，引入搜索去重、缓存和 citation 追踪；第四，给最终报告增加 evaluator 或至少离线评测脚本。这样一来，这个 demo 就能从“可展示”走向“可运行更久、更稳、更可解释”。</p><p>之后再考虑更偏架构层的升级，比如公开事件接口替代 UI 调私有方法、让 <code>max_paragraphs</code> 真正参与结构生成控制、把 prompt 和模型调用统一做日志与 token 统计。优先级的核心原则是：先补可靠性和可解释性，再补抽象层的优雅度。</p>",
        },
    ]


def build_glossary() -> list[dict[str, object]]:
    return [
        {
            "term": "Deep Search",
            "aliases": ["deep search workflow", "深度搜索"],
            "category": "workflow",
            "category_label": "Workflow",
            "brief": "先规划结构，再分段搜索、反思和整合报告的研究式流程。",
            "definition": "Deep Search 不是一次性搜索，而是把问题拆成多个研究段落，通过多轮检索和内容迭代，逐步构建更完整的回答。",
            "project_meaning": "在这个项目里，它具体落成了 report structure、first search、summary、reflection 和 final formatting 的串行 pipeline。",
            "related": ["Reflection", "Research outline", "Section summary"],
        },
        {
            "term": "Reflection",
            "aliases": ["reflection loop", "反思循环"],
            "category": "workflow",
            "category_label": "Workflow",
            "brief": "根据当前段落已有内容，判断还缺什么并补搜的新一轮研究。",
            "definition": "Reflection 是让模型回看当前草稿，发现信息缺口，再生成新的搜索 query 的过程。",
            "project_meaning": "这里的 reflection 已经实现，但停止条件是固定轮数，不是自适应充分性判断。",
            "related": ["Deep Search", "Search query generation", "State persistence"],
        },
        {
            "term": "Search Query Generation",
            "aliases": ["search_query", "查询生成"],
            "category": "workflow",
            "category_label": "Workflow",
            "brief": "把段落目标转成可执行的网络搜索 query。",
            "definition": "Search query generation 是让 LLM 根据段落标题、规划内容或当前 summary 生成最合适的检索语句。",
            "project_meaning": "FirstSearchNode 和 ReflectionNode 都只负责产出 query 与 reasoning，不直接产出段落正文。",
            "related": ["Tavily", "Reflection", "Search grounding"],
        },
        {
            "term": "Section Summary",
            "aliases": ["latest_summary", "段落总结"],
            "category": "workflow",
            "category_label": "Workflow",
            "brief": "某个段落在当前研究阶段的最新写作结果。",
            "definition": "Section summary 是基于搜索结果写出的段落内容，会随着反思补搜不断更新。",
            "project_meaning": "Research.latest_summary 是每个段落最关键的可变状态，最终报告就是由这些 summary 汇总而成。",
            "related": ["Reflection", "Markdown report", "State persistence"],
        },
        {
            "term": "Research Outline",
            "aliases": ["report structure", "研究大纲"],
            "category": "workflow",
            "category_label": "Workflow",
            "brief": "在真正搜索之前先规划报告包含哪些段落。",
            "definition": "Research outline 是对用户问题的结构化拆解，用来决定后续要分别研究哪些维度。",
            "project_meaning": "ReportStructureNode 会把 query 转成最多五个段落，并写入 State.paragraphs。",
            "related": ["Deep Search", "State persistence", "Prompt contract"],
        },
        {
            "term": "Search Grounding",
            "aliases": ["grounding", "证据落地"],
            "category": "evidence",
            "category_label": "Evidence",
            "brief": "让最终内容建立在真实外部检索结果上，而不是只靠模型记忆。",
            "definition": "Grounding 的核心是引入外部证据，让模型回答有可追踪的信息来源。",
            "project_meaning": "这个项目通过 Tavily 搜索把网页内容带入 summary prompt，但目前 citation 和链接追踪还可以继续加强。",
            "related": ["Tavily", "Section summary", "Markdown report"],
        },
        {
            "term": "State Persistence",
            "aliases": ["JSON persistence", "状态持久化"],
            "category": "state",
            "category_label": "State",
            "brief": "把研究过程保存成可序列化 JSON，便于查看、下载和恢复。",
            "definition": "State persistence 指的是把运行过程中的结构化状态对象写入文件或数据库，以便后续恢复或调试。",
            "project_meaning": "这里已经支持 to_json、save_to_file 和 load_from_file，但自动 checkpoint 仍然偏轻量。",
            "related": ["Recovery / Resume", "State", "Streamlit"],
        },
        {
            "term": "Recovery / Resume",
            "aliases": ["resume", "断点恢复"],
            "category": "state",
            "category_label": "State",
            "brief": "从已经保存的研究状态继续执行，而不是从头开始。",
            "definition": "Resume 指的是程序中断后重新加载先前保存的状态，并从中间位置继续执行。",
            "project_meaning": "当前仓库已经提供 load_state/save_state 接口，但还没有把“当前运行到哪一步”做成完整自动恢复流程。",
            "related": ["State persistence", "Deep Search", "Progress"],
        },
        {
            "term": "Provider Abstraction",
            "aliases": ["BaseLLM", "provider layer"],
            "category": "architecture",
            "category_label": "Architecture",
            "brief": "用统一接口屏蔽不同模型供应商的调用细节。",
            "definition": "Provider abstraction 指把不同 LLM SDK 的差异藏到底层，让上层节点只依赖统一接口。",
            "project_meaning": "BaseLLM、DeepSeekLLM 和 OpenAILLM 让节点逻辑与具体供应商解耦。",
            "related": ["DeepSeek", "OpenAI", "Config"],
        },
        {
            "term": "Tavily",
            "aliases": ["Tavily search", "搜索后端"],
            "category": "evidence",
            "category_label": "Evidence",
            "brief": "这个项目当前唯一接入的网络搜索服务。",
            "definition": "Tavily 是面向 AI 应用的搜索 API，可以返回标题、链接、正文摘要和相关度分数。",
            "project_meaning": "search.py 里的 TavilySearch 封装为整条研究链路提供真实世界证据来源。",
            "related": ["Search grounding", "Search Query Generation", "Config"],
        },
        {
            "term": "Streamlit",
            "aliases": ["streamlit_app", "Web demo"],
            "category": "interface",
            "category_label": "Interface",
            "brief": "项目提供的交互式 Web 演示界面。",
            "definition": "Streamlit 是一个快速构建 Python 数据应用和 AI demo 的 Web 框架。",
            "project_meaning": "这个仓库用 Streamlit 暴露参数配置、进度条、段落详情和报告/状态下载能力。",
            "related": ["State persistence", "Markdown report", "Progress"],
        },
        {
            "term": "Markdown Report",
            "aliases": ["final_report", "研究报告"],
            "category": "output",
            "category_label": "Output",
            "brief": "整个研究流程的最终交付形态。",
            "definition": "Markdown report 是将多个段落研究结果组织成结构化文档的一种轻量交付格式。",
            "project_meaning": "ReportFormattingNode 负责把每个段落的 latest_summary 整合成最终 Markdown，并在失败时手动兜底。",
            "related": ["Section summary", "ReportFormattingNode", "State"],
        },
        {
            "term": "Prompt Contract",
            "aliases": ["JSON Schema", "提示词契约"],
            "category": "architecture",
            "category_label": "Architecture",
            "brief": "把每个节点的输入输出写成结构化约束的做法。",
            "definition": "Prompt contract 强调提示词不仅描述任务，还显式定义可解析的输入输出结构。",
            "project_meaning": "prompts.py 中的 schema 和系统提示词，实际上承担了这套无框架 pipeline 的“轻量协议层”角色。",
            "related": ["Provider abstraction", "Research outline", "Section summary"],
        },
    ]


def build_spec() -> dict[str, object]:
    return {
        "title": "DeepSearchAgent-Demo 技术报告",
        "page_title": "DeepSearchAgent-Demo 技术报告：源码学习、面试准备与术语解释",
        "asset_prefix": "./assets/fonts",
        "toc_note": "本页所有正文解读、FAQ 和右侧代码卡片都基于当前目录下的 DeepSearchAgent-Demo 真源码整理。",
        "sidebar_title": "目录导航",
        "footer": "Offline HTML report generated from the local DeepSearchAgent-Demo clone. Fonts and screenshots are served from local files.",
        "hero": {
            "kicker": "Deep Search Agent Report",
            "title_html": "DeepSearchAgent-Demo<br/>源码学习、面试准备与术语解释",
            "summary_html": (
                "基于本地克隆的 "
                '<a href="https://github.com/666ghj/DeepSearchAgent-Demo" target="_blank" rel="noopener noreferrer">DeepSearchAgent-Demo</a> '
                "源码生成。这份单页报告重点解释它的 deep search workflow、多轮反思、Tavily 检索、多 LLM provider、JSON state 持久化，以及 Streamlit 演示界面是如何协同工作的。"
            ),
            "pills": [
                "无框架实现",
                "Deep Search",
                "Reflection Loop",
                "Tavily 检索",
                "Multi-LLM Provider",
                "State JSON / Resume Foundation",
            ],
            "actions": [
                {"label": "查看 Workflow", "href": "#workflow", "variant": "primary"},
                {"label": "跳转 FAQ", "href": "#faq", "variant": "secondary"},
                {"label": "打开 Glossary", "href": "#glossary", "variant": "secondary"},
            ],
            "stats": [
                {"label": "核心节点", "value": "结构 / 搜索 / 总结 / 反思 / 格式化"},
                {"label": "LLM Provider", "value": "DeepSeek + OpenAI"},
                {"label": "搜索后端", "value": "Tavily 单后端"},
            ],
        },
        "summary_cards": [
            {
                "title": "源码入口",
                "body_html": "最推荐的阅读顺序是 <code>src/agent.py</code> → <code>src/nodes/</code> → <code>src/prompts/prompts.py</code> → <code>src/state/state.py</code> → <code>examples/streamlit_app.py</code>。"
            },
            {
                "title": "最强面试主线",
                "body_html": "把它讲成“结构先行、逐段研究、固定轮反思、统一格式化、JSON 状态可导出”的最小 Deep Search 实现，会比泛讲 Agent 更稳。"
            },
            {
                "title": "读仓库时别混淆",
                "body_html": "README 和面试题会讲目标能力，但真正要以源码为准。这个版本已经实现 reflection、provider 抽象和 state 底座，但自适应停机、自动 checkpoint、citation 仍待补强。"
            },
        ],
        "sections": build_sections(),
        "faq": build_faq(),
        "glossary": build_glossary(),
        "sidebar_links": [
            {"href": "#workflow", "label": "Workflow"},
            {"href": "#faq", "label": "FAQ"},
            {"href": "#glossary", "label": "Glossary"},
        ],
    }


def customize_html(html: str) -> str:
    replacements = {
        "这一块是通用的 FAQ 页面壳。你以后换项目时，只要替换题目和答案，交互和风格不需要重做。":
            "这些问题专门围绕 DeepSearchAgent-Demo 的源码、架构取舍和面试表达整理，重点区分“当前已实现能力”和“下一步可工程化能力”。",
        "这是项目无关的 glossary 页面壳。项目不同，只替换词条数据；搜索、筛选、点击解释和选中文本工具条保持不变。":
            "这里收录的是这份 DeepSearchAgent-Demo 报告最常见的核心术语，便于你在读源码、准备面试和解释架构时快速对照。",
    }
    for old, new in replacements.items():
        html = html.replace(old, new)
    return html


def main() -> None:
    if not REPO.exists():
        raise FileNotFoundError(f"目标仓库不存在: {REPO}")

    ensure_local_fonts()
    shell = load_shell_module()
    spec = build_spec()
    html = shell.build_html(spec)
    html = customize_html(html)
    OUTPUT.write_text(html, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
