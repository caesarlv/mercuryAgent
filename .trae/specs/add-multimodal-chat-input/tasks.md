# Tasks

- [x] Task 1: 文件上传域——新增 `POST /api/v1/files`，multipart 图片上传、MIME/大小/数量校验、按用户落盘 `data/uploads/`，返回 `file_id` 与元数据
  - [ ] SubTask 1.1: `infra/` 或 `application/` 新增上传存储模块（保存、按 id+user 读取、404/403 判定），日志含 user_id 与文件详情、不含内容
  - [ ] SubTask 1.2: 新增 `api/v1/routes/files.py` 并挂入 `api/v1/router.py`，响应模型入 `schemas.py`
- [x] Task 2: 视觉模型配置——`core/config.py` 新增 `OPENAI_VISION_MODEL`（默认空），`infra/runtime.py` 支持按轮次构造视觉模型实例
  - [ ] SubTask 2.1: 配置项 + `.env.example` 说明（密钥仍只在 .env）
  - [ ] SubTask 2.2: 带附件且未配置时抛业务异常 → API 层 422 `vision_model_not_configured`
- [ ] Task 3: 多模态消息构造——`AgentChatRequest` 增加 `attachments`；应用层把文本+附件组装成 LangChain 标准 content blocks 的 `HumanMessage`
  - [ ] SubTask 3.1: `schemas.py` 请求模型扩展（默认空列表，纯文本零改动）
  - [ ] SubTask 3.2: `application/services.py` chat/stream_chat 链路：解析附件→读文件转 base64 block→按轮切视觉模型；kb_id 路径带附件返回 422
- [ ] Task 4: 消息持久化与历史——用户消息 metadata 记录 `attachments`，历史接口返回该字段，记忆提取只用文本
  - [ ] SubTask 4.1: records 保存/查询链路透出附件元数据（不改表结构）
- [ ] Task 5: 端到端验证
  - [ ] SubTask 5.1: `uv run ruff check src/` 通过
  - [ ] SubTask 5.2: curl 走通：上传→带图 chat/stream→历史回放；负例：PDF/超限/他人 file_id/未配视觉模型/kb 路径带附件
  - [ ] SubTask 5.3: 纯文本回归：`uv run python -m mercury_agent.eval --limit 3` 与改造前行为一致

# Task Dependencies
- Task 2、Task 3 依赖 Task 1（附件读取与 file_id 语义）
- Task 4 依赖 Task 3（请求链路已携带附件元数据）
- Task 5 依赖全部；Task 1 与 Task 2 的配置项部分可并行
