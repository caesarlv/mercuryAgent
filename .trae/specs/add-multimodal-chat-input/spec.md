# 对话入口多模态支持 Spec

## Why

当前 `/api/v1/agent/chat` 与 `/chat/stream` 的 `AgentChatRequest.message` 仅接受纯文本（[schemas.py](src/mercury_agent/api/v1/schemas.py) `message: str`），应用层直接构造 `HumanMessage(content=message)`（[services.py](src/mercury_agent/application/services.py)）。用户无法上传截图、照片让 Agent 理解，知识库/IT 服务台等场景大量依赖"发张报错截图"这一动作。

## 行业方案调研（结论）

| 方案 | 代表 | 形态 | 适用 |
|---|---|---|---|
| 内联 content blocks | OpenAI Chat Completions `image_url`、Anthropic `source.base64`、Gemini `inline_data` | 消息体里直接塞 base64/URL | 小图、无状态调用；base64 体积 +33%，大请求体、日志与落库污染 |
| 先上传后引用 file_id | OpenAI Responses/Files、Anthropic Files API、Gemini Files API | `POST /files` 拿 id → 消息里引用 | 大文件、多轮复用、需要持久化与权限控制的场景 |
| LangChain 标准 content blocks | `{"type": "image", "base64"/"url"/"file_id", "mime_type"}` | 框架层统一抽象，适配器翻译为各家格式 | 本项目运行时构造 `HumanMessage` 的标准方式 |

**选型：上传引用为主（OpenAI Files 模式）+ LangChain 标准 blocks 构造消息。** 本地单进程服务，文件落盘 `data/uploads/`，消息与 checkpoint 只存引用；运行时读文件转 base64 block 喂给 OpenAI 兼容网关（data URL 为各家网关普遍支持）。不支持外部 URL 拉取（SSRF 风险，本地场景无需求）。

**模型能力：** 当前 DeepSeek 为纯文本模型。行业通行做法（Dify/Coze）是请求带图时校验模型视觉能力、不支持则明确报错。本期新增 `OPENAI_VISION_MODEL` 配置：带附件的轮次切换视觉模型，未配置则 422，不做 OCR/描述降级（避免隐性质量损失，降级属后续迭代）。

## What Changes

- 新增 `POST /api/v1/files`：multipart 上传图片，返回 `file_id`；白名单 `image/png|jpeg|webp`，单文件 ≤10MB，单次对话 ≤5 个附件，落盘 `data/uploads/{user_id}/{uuid}.{ext}`
- `AgentChatRequest` 新增 `attachments: list[str]`（file_id 列表，默认空，**向后兼容**，纯文本调用零改动）
- 应用层构造多模态 `HumanMessage(content=[{"type":"text",...},{"type":"image","base64":...,"mime_type":...}])`；附件缺失/越权（他人 file_id）→ 404/403
- 新增配置 `OPENAI_VISION_MODEL`（可选）；带附件轮次用视觉模型，未配置返回 422 `vision_model_not_configured`
- 消息记录 metadata 增加 `attachments`（id/文件名/MIME/大小），历史接口原样返回；**不改表结构、不做迁移**
- 记忆提取仅用文本部分；日志禁止打印 base64，只打 file_id/大小/MIME
- 知识库问答 Agent（kb_id 路径）本期不支持附件 → 422；SSE 事件流结构不变

## Impact

- Affected specs: 对话入口（chat / chat-stream）、消息持久化与历史、模型配置
- Affected code: `api/v1/schemas.py`、`api/v1/routes/agent.py`、新增 `api/v1/routes/files.py`、`application/services.py`、`application/local_data.py`（records）、`core/config.py`、`infra/runtime.py`（视觉模型构造）、`api/v1/router.py`
- 存储：新增 `data/uploads/` 目录；SQLite 表结构不变

## ADDED Requirements

### Requirement: 图片上传
系统 SHALL 提供 `POST /api/v1/files`，接收 multipart 图片并返回 `file_id`，按用户隔离存储。

#### Scenario: 上传成功
- **WHEN** 用户上传 2MB 的 PNG
- **THEN** 返回 200 与 `file_id`/文件名/MIME/大小，文件落盘 `data/uploads/{user_id}/`，日志含 user_id 与文件详情（不含内容）

#### Scenario: 非法类型或超限
- **WHEN** 上传 `application/pdf` 或 >10MB 文件
- **THEN** 返回 422 并说明原因，不落盘

### Requirement: 带图对话
系统 SHALL 在 `message` 之外接受 `attachments`，构造 LangChain 标准多模态 content blocks 进入 Agent。

#### Scenario: 视觉模型已配置
- **WHEN** 请求携带 1 个有效 `file_id` 且 `OPENAI_VISION_MODEL` 已配置
- **THEN** 该轮使用视觉模型，模型可描述图片内容，回答经 SSE 正常流式返回

#### Scenario: 视觉模型未配置
- **WHEN** 请求携带附件但 `OPENAI_VISION_MODEL` 为空
- **THEN** 返回 422 `vision_model_not_configured`，不消耗模型调用

#### Scenario: 附件无效或越权
- **WHEN** `file_id` 不存在或属于其他用户
- **THEN** 分别返回 404 / 403，对话不启动

#### Scenario: 知识库路径
- **WHEN** 请求同时携带 `kb_id` 与 `attachments`
- **THEN** 返回 422 提示知识库问答暂不支持附件

### Requirement: 历史回放
系统 SHALL 在消息记录与历史接口中保留并返回附件元数据。

#### Scenario: 查询历史
- **WHEN** 查询含图片轮次的会话历史
- **THEN** 用户消息 metadata 含 `attachments`（id/文件名/MIME/大小），纯文本轮次无该字段

## MODIFIED Requirements

### Requirement: 对话请求模型
`AgentChatRequest` 在保留 `message: str`（1~20000 字）不变的基础上，新增可选 `attachments: list[str]`（≤5 个）。原纯文本请求行为完全不变。

## REMOVED Requirements

无。

## 明确不做（本期）

- 外部图片 URL 拉取、内联 base64 直传请求体
- 音频/视频/PDF 附件；OCR/图像描述降级
- 前端上传 UI；附件生命周期清理；知识库文档图片理解
