"""测试仅从明确注入的设置读取配置，阻止第三方 SDK 导入时把 .env 注入全局环境。"""

import os

# pymilvus 在导入时调用 load_dotenv()，会污染后续用 _env_file=None 隔离的测试。
os.environ["PYTHON_DOTENV_DISABLED"] = "1"

# 避免本机 .env 的真实工作区参与测试。租户用例直接在 Settings 中传入测试清单。
os.environ["TENANTS"] = "[]"
os.environ["APP_ENV"] = "prod"

# 旧版离线单测使用 tmp_path，严禁自动连到本机或生产库。MySQL 集成测试显式注入配置。
os.environ["DATABASE_BACKEND"] = "sqlite"
os.environ["MEMORY_MILVUS_URI"] = "./data/mem0_milvus.db"
