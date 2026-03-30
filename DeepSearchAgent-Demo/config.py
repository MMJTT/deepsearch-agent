# Deep Search Agent 配置文件
# 请在这里填入您的API密钥

# DeepSeek API Key
DEEPSEEK_API_KEY = "your_deepseek_api_key_here"

# OpenAI API Key (可选)
OPENAI_API_KEY = "your_openai_api_key_here"

# Tavily搜索API Key
TAVILY_API_KEY = "your_tavily_api_key_here"

# 配置参数
DEFAULT_LLM_PROVIDER = "deepseek"
DEEPSEEK_MODEL = "deepseek-chat"
OPENAI_MODEL = "gpt-4o-mini"

MAX_REFLECTIONS = 2
SEARCH_RESULTS_PER_QUERY = 3
SEARCH_CONTENT_MAX_LENGTH = 20000
MAX_PARAGRAPHS = 5

# 搜索策略优化配置
ENABLE_SEARCH_POLICY = True
SEARCH_CANDIDATE_COUNT = 3
SEARCH_CANDIDATE_TEMPERATURES = (0.2, 0.5, 0.8)
SEARCH_POLICY_PATH = "training_artifacts/search_policy.json"
TRAINING_DATASET_PATH = "training_artifacts/search_policy_dataset.jsonl"
POLICY_LEARNING_RATE = 0.15
POLICY_EPOCHS = 4

OUTPUT_DIR = "reports"
SAVE_INTERMEDIATE_STATES = True
