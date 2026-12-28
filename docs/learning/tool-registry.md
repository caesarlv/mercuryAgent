# ToolRegistry 如何把 Python 和 MCP 工具交给 Agent

本章讲解原迭代计划第 4 阶段的注册表。当前项目在这个基础上增加了[连接器四阶段演进](connectors.md)，包括延迟连接、持久化、授权与工具检索。目标是让工具经历“发现、登记、授权、执行”四个明确步骤。MCP server 上线或公布一个工具，不会自动把该能力开放给每个 Agent。

## 先看整体关系

```mermaid
flowchart LR
    C[MCP 服务可信配置] --> M[本地目录与按需调用代理]
    P[Python @tool 函数] --> R[ToolRegistry]
    M --> R
    R -->|登记 name/source/description/JSON Schema| K[服务级工具目录]
    A[Agent TOML tool_names] -->|精确查询| R
    R -->|只返回获准 BaseTool| F[RuntimeFactory]
    F --> H[核对工具清单和个人凭据]
    H --> G[Agent graph]
    U[模型根据问题选择工具调用] --> G
    K --> I[GET /api/v1/tools 检查目录]
```

这几类对象的职责不同：

| 对象 | 负责什么 | 例子 |
| --- | --- | --- |
| MCP server 配置 | 用什么可信命令连接哪个服务 | `infra/mcp.py` 里的 `weather` 或 `volcengine_search` 配置 |
| MCP 发现结果 | 该服务本次公布了什么工具 | `weather` 服务公布 `get_forecast` |
| ToolRegistry | 为 Python、MCP 工具登记公开名、来源、说明和参数 schema | `weather_get_forecast` → `weather` + `get_forecast` |
| Agent 工具清单 | 哪些已登记工具允许传给某个 Agent | `connector-demo.toml` 的 `tool_names` |
| Runtime 图 | 模型如何决定是否调用已授权工具 | DeepAgents 或 ReAct graph |

## 工具名如何稳定

MCP 服务通过发现接口提供元数据。`ConnectorService.proxy` 将工具包装成 LangChain `BaseTool`。连接器工具的公开名遵循同一规则。

```text
连接器名称_原始工具名
```

例如：

```text
weather_get_forecast
local_filesystem_read_text_file
```

即使两个 MCP 服务都公布了 `search`，也能得到不同的公开名。对照下面两项，可以看出登记方式和执行入口的差异。

| 公开名 | `source_type` | 注册方法 | 执行入口 |
| --- | --- | --- | --- |
| `count_words` | `python` | `register_python` | 直接运行 Python 函数 |
| `weather_get_forecast` | `mcp` | `register_mcp` | 通过连接池调用天气服务的 `get_forecast` |

Agent TOML 只能选择已登记的工具名。服务地址、命令、可执行文件和允许目录由部署方控制。

## 参数说明从哪里来

Registry 读取工具的 `tool_call_schema`，将 JSON Schema 保存到 `ToolMetadata.parameters`。MCP 工具的参数来自服务端 `inputSchema`，Python 工具的参数来自函数签名和类型注解。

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

以 [connector-demo.toml](../../agent_definitions/connector-demo.toml) 为例。启动时 `ToolRegistry.resolve()` 按精确名称取回代理。模型请求天气预报时，代理复查当前用户的权限，校验参数，再通过连接池调用 `get_forecast`。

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

搜索服务由 [Mercury MCP](../../deploy/mcp/server.mjs) 提供，独立运行。客户端通过 Streamable HTTP 发现工具、调用搜索。服务端访问火山引擎联网搜索 API。

在 .env 设置 `VOLCENGINE_SEARCH_API_KEY`，运行 `bash deploy/install-mcp.sh` 生成独立的服务令牌。密钥不写入 TOML 或工具目录。

火山引擎 MCP 提供 `web_search`，项目公开名为 `volcengine_search_web_search`。缺少搜索密钥时，通用 Agent 跳过这一个可选工具，依赖它的联网搜索 Agent 暂不可用。`web-search-agent` 声明的两个 Python 工具分别用 `search_web` 发起查询、用 `read_source` 核对来源。详见 [README 的 MCP 章节](../../README.md#接入-mcp-服务)。
