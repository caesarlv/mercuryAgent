# TOS Skill 管理：从上传到 Agent 生效

这份说明沿着一次 Skill 上传和绑定请求，解释 TOS、SQLite、Skill Registry 与 DeepAgents Runtime 各自负责什么。整体链路是：

```mermaid
flowchart LR
    C[Swagger / HTTP 客户端] --> R[FastAPI skills 路由]
    R --> U[SkillManagementService]
    U --> V[校验 SKILL.md frontmatter]
    U --> T[TOS: skills/name/SKILL.md]
    U --> D[SQLite: managed_skills 元数据]
    U --> F[本地 skill-cache/name/SKILL.md]
    F --> G[SkillRegistry]
    B[绑定接口] --> A[AgentService 校验版本并重建指定 Runtime]
    A --> Q[原子写入 Agent 的 TOML 配置]
    A --> G
    A --> X[DeepAgents skills 参数 + FilesystemBackend]
```

## 四种数据分别是什么

| 部件 | 保存什么 | 作用 |
|---|---|---|
| TOS | Skill 的 `SKILL.md` 正文对象 | 正文的远端持久存储；本机对象键为 `skills/{name}/SKILL.md`，租户模式增加 `tenants/{tenant}/` 前缀 |
| SQLite `managed_skills` | 名称、版本、描述、对象键、时间 | 管理目录；不把正文塞进数据库 |
| Agent 的 TOML 配置 | `skill_names` 和 `edit_revision` | 保存后台配置的 Skill 清单，供编辑和下次启动读取 |
| 本地 `data/skill-cache` + `SkillRegistry` | TOS 文件缓存和进程内来源索引 | DeepAgents 通过受限的虚拟文件系统读取文件；Registry 按名称解析来源 |

TOS 保存正文，SQLite 的托管 Skill 目录记录对象键、版本和描述。进程启动时会用 TOS 对象刷新本地缓存；TOS 暂时不可用时，如果缓存文件已存在，可继续从缓存启动。首次下载尚未缓存的托管 Skill 需要 TOS 可访问。

## 1. 上传为什么先校验

`POST /api/v1/skills/agents/{agent_name}/upload` 使用 multipart 上传。当前只接收一个 UTF-8 `SKILL.md` 文件，最大 64 KiB。文件必须以 YAML frontmatter 开始，并包含与请求中 `name` 一致的 `name` 和非空 `description`，例如：

```markdown
---
name: python-coach-notes
description: 用循序渐进的例子解释 Python 概念。
---

# Python 教学步骤
先询问学习者已有的经验，再用短例子解释。
```

上传步骤按这个顺序执行：

1. 路由读取文件并调用 `SkillManagementService.upload()`。
2. 用名称规则、大小、UTF-8 和 frontmatter 校验拒绝不合规内容。
3. `TosSkillStorage` 使用官方 SDK 的 `tos.TosClientV2(AK, SK, endpoint, region)`，把原始字节写入 bucket。
4. 将同一份正文写进 `data/skill-cache/{name}/SKILL.md`，供当前 Runtime 读取。
5. `LocalDataService` 把版本、描述、TOS 对象键写入 `managed_skills`。
6. `SkillRegistry` 将 Skill 登记为 `source="tos"`，虚拟目录为 `/skills/{name}/`。
7. 在同一请求中绑定到路径指定的 Agent，已有绑定则刷新运行时。

TOS 客户端是同步 SDK，因此适配器把网络调用放进 `asyncio.to_thread()`，避免阻塞 FastAPI 的事件循环。Access Key 只在服务配置里读取，不会返回到 API 响应、SQLite 或日志中。

## 2. Swagger 怎么操作

打开 `http://127.0.0.1:8000/docs`：

1. 展开 `POST /api/v1/skills/agents/{agent_name}/upload`，填 Skill 名称和版本，选择 `SKILL.md` 上传。
2. 调用 `GET /api/v1/skills` 查看已登记的本地和 TOS Skill。
3. 展开 `PUT /api/v1/skills/agents/{agent_name}`，例如 `python-coach`，请求体使用完整清单：

```json
{
  "skill_names": ["python-concept-tutor", "python-coach-notes"]
}
```

`PUT` 表示替换完整清单。传 `{"skill_names": []}` 表示这个 Agent 不使用任何 Skill。`GET /api/v1/skills/agents/{agent_name}` 可查看当前生效清单。`GET /api/v1/skills/agents/{agent_name}/{name}/download` 返回托管 Skill 的 Markdown 文件。

同样可以用 curl 上传和绑定：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/skills/agents/python-coach/upload \
  -F 'name=python-coach-notes' \
  -F 'version=1.0.0' \
  -F 'file=@SKILL.md;type=text/markdown'

curl -X PUT http://127.0.0.1:8000/api/v1/skills/agents/python-coach \
  -H 'Content-Type: application/json' \
  -d '{"skill_names":["python-concept-tutor","python-coach-notes"]}'
```

## 3. 绑定以后为什么需要重建 Runtime

DeepAgents 在创建 graph 时接收 `skills=[...]`。快捷绑定和完整编辑都先校验配置版本，再按新的 `skill_names` 构建运行时。保存时原子写入 `agent_definitions/overrides/{name}.toml` 并替换内存中的配置，下一次调用即可生效。

快捷绑定可在 PUT 请求体传入上次 GET 获得的 `edit_revision`，字段名为 `expected_revision`。如果期间有其他编辑已保存，服务返回 409，页面会提示载入最新配置。

启动时优先使用已编辑的 TOML。对于尚未编辑的 Agent，服务会沿用旧 SQLite 中显式保存的清单（包括空清单），或在没有旧绑定时读取 Agent 声明的默认值。

## 4. DeepAgents 最终怎样读到 Skill

`SkillRegistry.resolve_sources()` 将配置名解析为 DeepAgents 的虚拟目录，例如 `/skills/python-coach-notes/`。`DeepAgentsRuntimeFactory` 把目录放入 `create_deep_agent(..., skills=...)`，并通过 `CompositeBackend` 将 `/skills/` 路径映射到本机 `data/skill-cache`。文件系统权限配置禁止 Agent 对 `/skills/**` 写入，因此 Skill 是给 Agent 读取的知识和流程，不是 Agent 可自行修改的文件。

上传接口要求指定 Agent，上传成功后已经完成首次挂载。只有修改清单时才需要单独调用 PUT。当前 ReAct runtime 不支持 DeepAgents Skills，绑定时构造失败会返回明确错误，不会假装绑定成功。

## 5. 配置与常见问题

在 `.env` 中配置 `TOS_ACCESS_KEY`、`TOS_SECRET_KEY`、`TOS_ENDPOINT`、`TOS_REGION` 和 `TOS_SKILL_BUCKET`。项目默认北京地域 endpoint `https://tos-cn-beijing.volces.com`、region `cn-beijing`、bucket `skill-container`。TOS 控制台中需预先创建 bucket，并给密钥授予该 bucket 的对象读取和写入权限；应用不会自动创建 bucket。

- `503 tos_credentials_missing`：当前进程没有读到完整 AK/SK。检查项目根目录 `.env` 的变量名并重启服务。
- `502 skill_storage_error`：TOS 网络、签名、bucket 权限、endpoint 或 region 错误。检查服务端日志和 TOS 控制台权限。
- `422 invalid_skill`：名称、大小、UTF-8 或 YAML frontmatter 不符合约束。
- 绑定返回 `404 agent_not_found`：Agent 名称必须来自当前已加载的 Agent 定义。
- 上传接口能用而对话不使用该 Skill：检查绑定接口响应和 `GET /api/v1/skills/agents/{agent_name}`；还要确认使用的是 DeepAgents runtime。

TOS SDK 官方用法参考：[火山引擎 TOS Python SDK](https://github.com/volcengine/ve-tos-python-sdk)。
