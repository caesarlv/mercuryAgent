# ToolRegistry 如何把 Python、MCP 和飞书 CLI 工具交给 Agent

本章讲解原迭代计划第 4 阶段的注册表。当前项目在这个基础上增加了[连接器四阶段演进](connectors.md)，包括延迟连接、持久化、授权与工具检索。目标是让工具经历“发现、登记、授权、执行”四个明确步骤。MCP server 上线或公布一个工具，不会自动把该能力开放给每个 Agent。

## 先看整体关系

```mermaid
flowchart LR
    C[MCP 服务可信配置] --> M[本地目录与按需调用代理]
    L[飞书 CLI 固定只读动作] --> M
    P[Python @tool 函数] --> R[ToolRegistry]
    M --> R
    R -->|登记 name/source/description/JSON Schema| K[服务级工具目录]
    A[Agent TOML tool_names] -->|精确查询| R
    R -->|只返回获准 BaseTool| F[RuntimeFactory]
    F --> H[核对用户授权和工具范围]
    H --> G[Agent graph]
    U[模型根据问题选择工具调用] --> G
    K --> I[GET /api/v1/tools 检查目录]
```

这几类对象的职责不同：

| 对象 | 负责什么 | 例子 |
| --- | --- | --- |
| MCP server 配置 | 用什么可信命令连接哪个服务 | `infra/mcp.py` 里的 `weather` 或 `volcengine_search` 配置 |
| MCP 发现结果 | 该服务本次公布了什么工具 | `weather` 服务公布 `get_forecast` |
| CLI 动作清单 | 允许模型请求哪些固定操作 | `feishu_tools.py` 中有读取指定范围的 `spreadsheet_read` |
| ToolRegistry | 为 Python、MCP、CLI 工具登记公开名、来源、说明和参数 schema | `weather_get_forecast` → `weather` + `get_forecast` |
| Agent 工具清单 | 哪些已登记工具允许传给某个 Agent | `connector-demo.toml` 的 `tool_names` |
| Runtime 图 | 模型如何决定是否调用已授权工具 | DeepAgents 或 ReAct graph |

## 工具名如何稳定

MCP 服务通过发现接口提供元数据，飞书 CLI 使用代码里的固定白名单。`ConnectorService.proxy` 将二者包装成 LangChain `BaseTool`。连接器工具的公开名遵循同一规则。

```text
连接器名称_原始工具名
```

例如：

```text
weather_get_forecast
feishu_spreadsheet_read
mind_map_generate_mindmap
local_filesystem_read_text_file
```

即使两个 MCP 服务都公布了 `search`，也能得到不同的公开名。对照下面三项，可以看出登记方式和执行入口的差异。

| 公开名 | `source_type` | 注册方法 | 执行入口 |
| --- | --- | --- | --- |
| `count_words` | `python` | `register_python` | 直接运行 Python 函数 |
| `weather_get_forecast` | `mcp` | `register_mcp` | 通过连接池调用天气服务的 `get_forecast` |
| `feishu_spreadsheet_read` | `cli` | `register_cli` | 核对本机账号和权限后生成固定的 `sheets +cells-get` 参数 |

Agent TOML 只能选择已登记的工具名。服务地址、命令、可执行文件和允许目录由部署方控制。

## 参数说明从哪里来

每个 LangChain `BaseTool` 都有输入模型。Registry 读取 `tool.tool_call_schema`，保留字典或将模型转为 JSON Schema，保存到 `ToolMetadata.parameters`。MCP 工具的输入模型来自 MCP server 的 `inputSchema`；Python `@tool` 的输入模型来自 Python 函数签名和类型注解。飞书使用 [feishu_tools.py](../../src/mercury_agent/connectors/feishu_tools.py) 中 `TOOLS` 的 JSON Schema，并在 `build_args` 中再次校验链接、范围、时段等约束。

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

响应项包含 `name`、`source_type`、`source_name`、`upstream_name`、`description` 和 `parameters`。管理员可查看完整目录，普通用户只看到 Python 工具及自己可用的连接器工具。目录中能看到某个工具，并不能证明本轮会调用它。

## Agent 如何获得工具

看 [feishu-assistant.toml](../../agent_definitions/feishu-assistant.toml) 的部分配置。

```toml
owner_id = "local-user"
tool_names = [
    "feishu_spreadsheet_info",
    "feishu_spreadsheet_read",
    "feishu_document_meta",
    "feishu_document_search",
    "feishu_document_read",
    "feishu_calendar_agenda",
]
```

1. 启动时 `ToolRegistry.resolve()` 按 Agent 定义的精确名称取回六个代理。这个过程无需登录飞书，也不会启动 MCP。
2. 用户打开助手时，`owner_id` 决定谁能使用此 Agent。同一个账号还要单独取得本站使用权和对应的飞书权限。若只有表格和元数据的三项权限，模型只能看到前三个工具。
3. 模型发起调用后，代理再次检查权限并校验参数。比如 `feishu_spreadsheet_read` 只能读取一个子表的指定范围，不能让模型传入命令或输出路径。
4. 再看共享的 [connector-demo.toml](../../agent_definitions/connector-demo.toml)。它只声明天气查询和只读文件操作。即使管理员给当前用户开了完整天气权限，这个 Agent 也没有收藏地点工具。对声明了这些工具的 Agent，可以在授权页按账号进一步限制为「仅查询」。

[飞书授权步骤与六项权限](connectors.md#绑定本机飞书-cli)中可查每个工具对应的权限名。

## 错误如何显现

- **引用了不存在的名字** 会导致装配失败。后台管理的 Agent 可单独停用并修复，其余仍能使用。
- **Python 工具和 MCP 工具同名**：Registry 拒绝重复登记，并指出两个来源。
- **来源冲突** 会导致目录更新被拒绝。每个服务独立发现，直接保存原始工具名。
- **工具重复写在同一个 Agent 清单中**：启动时明确报重复配置。
- **写了 `mcp:*`**：它会像普通工具名一样解析，因未登记而失败；Registry 不提供通配符授权。

同步目录时，已绑定工具消失会导致装配失败并保留旧目录。开发者可以先打开 `/api/v1/tools` 查看新工具名、来源和 schema，再有意识地更新 Agent TOML。

## 代码阅读顺序

1. `src/mercury_agent/infra/mcp.py`：查看 MCP 子进程来自可信配置。火山引擎搜索服务只有在设置 `VOLCENGINE_SEARCH_API_KEY` 时加入。
2. `src/mercury_agent/main.py`：查看 lifespan 如何读取目录并把代理交给应用服务构建。
3. `src/mercury_agent/tools/registry.py`：查看 `register_python`、`register_mcp`、`register_cli`、`resolve` 和 `describe`。
4. `agent_definitions/connector-demo.toml` 与 `writing-coach.toml`：比较两个 Agent 的工具授权范围。
5. `src/mercury_agent/infra/runtime.py`：查看 Agent 定义如何从 Registry 取到精确工具列表。
6. `src/mercury_agent/api/v1/routes/tools.py`：查看目录如何通过 FastAPI 和 Swagger 供人检查。
7. `src/mercury_agent/infra/runtime_factories.py`：确认工厂收到已解析工具，并加入按当前用户过滤的中间件。

## 本阶段的边界

Registry 是进程内目录，启动时从 Python 代码和连接器目录装配。连接器同步后会持久化元数据并更新相关运行时。MCP 命令和允许访问目录只来自维护者控制的 `infra/mcp.py` 和环境配置。不要把上传的 TOML 字段拼成子进程命令，也不要让 Agent 定义选择尚未登记的服务器。

## 火山引擎豆包搜索 MCP 示例

搜索服务由火山引擎维护并发布到 PyPI，项目使用 `uvx` 在独立环境中启动，不会把 MCP 的依赖装进 mercuryAgent 的 `.venv`。官方 MCP 项目要求 Python 3.12，因此配置明确使用 `uvx --python 3.12`。主项目的 `pyproject.toml` 也声明 `requires-python = ">=3.12"`，`.python-version` 选择 Python 3.12 系列。启动命令从 PyPI 获取 `mcp-server-askecho-search-infinity>=0.2.0` 包，并运行其中的 `mcp-server-askecho-search-infinity` 命令。

在火山引擎联网搜索控制台创建豆包搜索 API Key，并在本机 `.env` 设置 `VOLCENGINE_SEARCH_API_KEY`。配置通过 `SecretStr` 读取密钥，只将 `ASK_ECHO_SEARCH_INFINITY_API_KEY` 放入 MCP 子进程环境。不要把密钥写到 TOML、代码、README 或聊天记录。`.env` 被 Git 忽略，示例配置只提供空值。

火山引擎 MCP 提供 `web_search`，项目公开名为 `volcengine_search_web_search`。缺少搜索密钥时，通用 Agent 跳过这一个可选工具，依赖它的联网搜索 Agent 暂不可用。`web-search-agent` 声明的两个 Python 工具分别用 `search_web` 发起查询、用 `read_source` 核对来源。配置后首次使用时由 `uvx` 拉取独立依赖。详见 [README 的 MCP 章节](../../README.md#接入-mcp-服务)。
