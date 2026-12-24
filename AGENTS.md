# AGENTS.md — 本项目安装与运行指南（供 AI 助手阅读执行）

面向在此项目目录中工作的 AI 编程助手（TRAE / Cursor / Claude Code 等）。
你的任务：帮用户在本机（macOS）把 mercuryAgent 服务装好、配好密钥并跑起来。

## 项目一句话

FastAPI + LangChain/DeepAgents 的学习型 Agent 服务：单进程 Web 服务，
SQLite 做对话持久化，Milvus Lite（Mem0）做长期记忆，可选火山引擎搜索 MCP。

## 项目迭代约定

用户明确要求练手项目默认不做历史数据迁移或回填。直接实现新功能，保留已有数据，未经要求不要清库。

## 标准安装流程（macOS）

1. 前置只有两条：macOS + 能联网。**不需要**预装 Python（uv 会自动装 3.12）。
2. 推荐直接执行：

   ```bash
   bash deploy/bootstrap.sh
   ```

   脚本行为：安装 uv → 清华镜像 `uv sync --python 3.12` 装依赖 → 生成 .env 并打开编辑器。
3. .env 打开后，向用户要密钥并填入（密钥永远只在 .env，用户私下提供）。
   必填字段见下表。全部填好后保存退出。
4. 再次运行 `bash deploy/bootstrap.sh` 即会启动服务；
   或手动启动：

   ```bash
   uv run fastapi run --host 127.0.0.1 --port 8000 src/mercury_agent/main.py
   ```

5. 验证成功标准（两条都过才算装好）：

   ```bash
   curl -s http://127.0.0.1:8000/health/ready        # → {"status":"ready"}
   # 浏览器打开 http://127.0.0.1:8000/docs 能看到 Swagger 接口列表
   ```

## .env 字段说明

| 变量 | 必填 | 说明 |
|---|---|---|
| OPENAI_API_KEY | 是 | 模型网关密钥（OpenAI 兼容）。找用户要，禁止写入任何进 git 的文件 |
| OPENAI_BASE_URL | 是 | OpenAI 兼容端点，随密钥一起由用户提供 |
| OPENAI_MODEL | 是 | 模型名，随密钥一起由用户提供 |
| ARK_API_KEY | 记忆功能需要 | 火山方舟 key，长期记忆的 embedding 用。没有就让用户设 `MEMORY_ENABLED=false` |
| VOLCENGINE_SEARCH_API_KEY | 否 | 不填只是少了搜索工具，服务照常起 |
| 其余字段 | 否 | 留空走默认值（data/ 路径、MCP workspace 等都已预置） |

## 硬性注意事项（违反会出问题）

- `fastapi run` 的参数必须是**文件路径** `src/mercury_agent/main.py`。
  写成 `mercury_agent.main:app` 会报 "Path does not exist"——那是 uvicorn 的语法。
- **禁止多进程**：不要加 `--workers 2` 之类。SQLite 与 Milvus Lite 是嵌入式文件库，
  多进程会写坏数据。
- PyPI 直连超时（国内网络常见）：装依赖时带
  `UV_DEFAULT_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"`。
- 首次启动较慢（重依赖导入 + 初始化数据目录），等 `/health/ready` 通了再下结论，
  不要中途 kill。
- `data/`、`mcp_workspace/` 等目录启动时自动创建，无需手动建。
- 仓库可能公开：密钥只能存在于 .env（已被 .gitignore 排除），不得出现在任何
  git 追踪文件、日志或你生成的新文件里。

## 故障速查

| 症状 | 处理 |
|---|---|
| `command not found: uv` | 重新跑 bootstrap.sh，或 `~/.local/bin/uv` 用绝对路径 |
| 下载依赖超时 | 确认走了清华镜像（见上） |
| `Path does not exist ...:app` | 启动参数改用文件路径（见上） |
| lifespan 阶段报 Milvus 连接失败 | 偶发：确认没有残留进程（`pkill -f milvus` 后）重启即可 |
| 启动即崩、无 ARK key | 在 .env 设 `MEMORY_ENABLED=false` 先跑起来 |
