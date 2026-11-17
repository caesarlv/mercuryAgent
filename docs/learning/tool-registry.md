# 学习说明：ToolRegistry 如何连接 MCP、工具与 Agent

本章对应迭代计划第 4 阶段。目标是让工具经历“发现、登记、授权、执行”四个明确步骤。MCP server 上线或公布一个工具，不会自动把该能力开放给每个 Agent。

## 先看整体关系

```mermaid
flowchart LR
    C[MCP 服务可信配置] --> M[MCPAdapter 连接并发现]
    P[Python @tool 函数] --> R[ToolRegistry]
    M --> R
    R -->|登记 name/source/description/JSON Schema| K[服务级工具目录]
    A[Agent TOML tool_names] -->|精确查询| R
    R -->|只返回获准 BaseTool| F[RuntimeFactory]
    F --> G[Agent graph]
    U[模型根据问题选择工具调用] --> G
    K --> I[GET /api/v1/tools 检查目录]
```

这几类对象的职责不同：

| 对象 | 负责什么 | 例子 |
| --- | --- | --- |
| MCP server 配置 | 用什么可信命令连接哪个服务 | `infra/mcp.py` 里的 `weather` 或 `volcengine_search` 配置 |
| MCP 发现结果 | 该服务本次公布了什么工具 | `weather` 服务公布 `get_forecast` |
| ToolRegistry | 为 Python/MCP 工具登记公开名、来源、说明和参数 schema | `weather_get_forecast` → `weather` + `get_forecast` |
| Agent 工具清单 | 哪些已登记工具允许传给某个 Agent | `learning-agent.toml` 的 `tool_names` |
| Runtime 图 | 模型如何决定是否调用已授权工具 | DeepAgents 或 ReAct graph |

## 工具名如何稳定

MCPAdapter 会把多个服务提供的工具整合成 LangChain `BaseTool`。本项目用配置中的 MCP 服务名作为命名空间，公开名为：

```text
MCP 服务名_服务原始工具名
```

例如：

```text
weather_get_forecast
mind_map_generate_mindmap
local_filesystem_read_text_file
```

这样两个 MCP server 即使都公布了 `search`，也会分别得到 `weather_search` 和 `mind_map_search` 这样的公开名。`ToolRegistry` 还保存 `source_type`、`source_name` 和 `upstream_name`，因此可追溯名称来自 Python 模块，还是某个 MCP server 的某个原始工具。

服务名来自受信任的 `infra/mcp.py` 配置；Agent TOML 只能选择 Registry 已经登记的工具名，不能提供命令、包名或目录来启动任意 MCP 子进程。

## 参数说明从哪里来

每个 LangChain `BaseTool` 都有输入模型。Registry 调用 `tool.get_input_schema().model_json_schema()`，把它转换为 JSON Schema 并保存到 `ToolMetadata.parameters`。MCP 工具的输入模型来自 MCP server 的 `inputSchema`；Python `@tool` 的输入模型来自 Python 函数签名和类型注解。

例如 `count_words(text: str)` 会生成类似这样的参数 schema：

```json
{
  "type": "object",
  "properties": {
    "text": {"type": "string", "title": "Text"}
  },
  "required": ["text"]
}
```

运行服务后访问 <http://127.0.0.1:8000/docs>，或请求：

```bash
curl http://127.0.0.1:8000/api/v1/tools
```

响应项包含：`name`、`source_type`、`source_name`、`upstream_name`、`description` 和 `parameters`。这个接口展示全局已登记目录，**不是**当前请求 Agent 的授权列表；授权仍以对应 TOML 的 `tool_names` 为准。

## Agent 如何获得工具

`learning-agent.toml` 显式列出了它可以使用的工具：

```toml
tool_names = [
    "count_words",
    "local_filesystem_list_directory",
    "local_filesystem_read_text_file",
    "local_filesystem_read_multiple_files",
    "local_filesystem_write_file",
    "local_filesystem_create_directory",
    "local_filesystem_search_files",
    "mind_map_generate_mindmap",
    "weather_get_weather_summary",
    "weather_get_forecast",
    "weather_get_current_conditions",
    "weather_get_alerts",
    "weather_search_location",
    "volcengine_search_web_search",
]
```

启动时 `infra/runtime.py` 对每个名字调用 `ToolRegistry.resolve()`。成功时按配置顺序返回 `BaseTool` 对象，工厂只接收这个已筛选列表。`writing-coach.toml` 只写了 `count_words`，因此它不会得到 filesystem、mind-map 或 weather 工具。

需要分清两层“能不能调用”：Registry 目录代表服务已发现并登记这个工具；Agent 清单代表它被授权使用；之后模型还会根据用户问题决定是否调用它。授权不等于每次都调用。

## 错误如何显现

- **引用了不存在的名字**：启动失败，错误会带 Agent 名称、缺失的工具名和当前已登记清单。
- **Python 工具和 MCP 工具同名**：Registry 拒绝重复登记，并指出两个来源。
- **MCP 工具没法关联到服务名**：启动时报来源识别错误，而不是丢失来源信息继续运行。
- **工具重复写在同一个 Agent 清单中**：启动时明确报重复配置。
- **写了 `mcp:*`**：它会像普通工具名一样解析，因未登记而失败；Registry 不提供通配符授权。

如果某个 MCP server 更新后改了工具名，启动会指出旧名称缺失。开发者可以先打开 `/api/v1/tools` 查看新工具名、来源和 schema，再有意识地更新 Agent TOML。

## 代码阅读顺序

1. `src/mercury_agent/infra/mcp.py`：查看 MCP 子进程来自可信配置。火山引擎搜索服务只有在设置 `VOLCENGINE_SEARCH_API_KEY` 时加入。
2. `src/mercury_agent/main.py`：查看 lifespan 如何连接 server、调用 `list_tools()` 并把工具交给应用服务构建。
3. `src/mercury_agent/tools/registry.py`：查看 `register_python`、`register_discovered_mcp`、`resolve` 和 `describe`。
4. `agent_definitions/learning-agent.toml` 与 `writing-coach.toml`：比较两个 Agent 的工具授权范围。
5. `src/mercury_agent/infra/runtime.py`：查看 Agent 定义如何从 Registry 取到精确工具列表。
6. `src/mercury_agent/api/v1/routes/tools.py`：查看目录如何通过 FastAPI 和 Swagger 供人检查。
7. `src/mercury_agent/infra/runtime_factories.py`：确认具体 Runtime 只收到已解析工具，不负责发现或授权。

## 本阶段的边界

Registry 是进程内目录，服务启动时从本地 Python 代码和已连接的 MCP server 重建；它不写数据库，也不热更新。MCP 命令和允许访问目录只来自维护者控制的 `infra/mcp.py` 和环境配置。不要把上传的 TOML 字段拼成子进程命令，也不要让 Agent 定义选择尚未登记的服务器。

## 火山引擎豆包搜索 MCP 示例

搜索服务由火山引擎维护并发布到 PyPI，项目使用 `uvx` 在独立环境中启动，不会把 MCP 的依赖装进 mercuryAgent 的 `.venv`。官方 MCP 项目要求 Python 3.12，因此配置明确使用 `uvx --python 3.12`。主项目的 `pyproject.toml` 也声明 `requires-python = ">=3.12"`，`.python-version` 选择 Python 3.12 系列。启动命令从 PyPI 获取 `mcp-server-askecho-search-infinity>=0.2.0` 包，并运行其中的 `mcp-server-askecho-search-infinity` 命令。

在火山引擎联网搜索控制台创建豆包搜索 API Key，并在本机 `.env` 设置 `VOLCENGINE_SEARCH_API_KEY`。配置通过 `SecretStr` 读取密钥，只将 `ASK_ECHO_SEARCH_INFINITY_API_KEY` 放入 MCP 子进程环境。不要把密钥写到 TOML、代码、README 或聊天记录。`.env` 被 Git 忽略，示例配置只提供空值。

火山引擎官方 MCP 提供 `web_search` 搜索工具。项目将服务命名为 `volcengine_search`，所以工具目录中公开名称为 `volcengine_search_web_search`。`learning-agent.toml` 精确授权这个名称；如果 MCP 没启动或上游没有公布该工具，启动配置校验会明确指出缺失，不会静默给 Agent 其他搜索能力。

首次启动时 `uvx` 需要连接 PyPI 下载包和依赖，可能需要等待；MCP 单独使用 Python 3.12，不会改变 API 服务的 `.python-version` / `.venv`。这种 stdio 方式会在本机启动 MCP 子进程，不要求远程 MCP URL；如果网络无法访问 PyPI，需要配置可用的 PyPI 镜像或代理。

阅读顺序是：`core/config.py` 读取 API Key → `infra/mcp.py` 构造可信子进程配置 → `main.py` 的 FastAPI lifespan 启动并发现工具 → `ToolRegistry` 记录来源与 schema → `learning-agent.toml` 精确授权 → RuntimeFactory 将已授权工具传给 DeepAgents → 模型根据问题决定是否调用搜索工具。搜索工具适合最新消息和需要来源的事实问题，普通稳定知识问题不需要默认联网。
