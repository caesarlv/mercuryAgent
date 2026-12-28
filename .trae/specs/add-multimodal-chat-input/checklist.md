# Checklist

- [x] `POST /api/v1/files` 上传 PNG/JPEG/WebP 返回 file_id，文件落盘 `data/uploads/{user_id}/`（curl 实测 200 + 落盘确认；浏览器实测前端上传链路通过）
- [x] PDF、>10MB、第 6 个附件均被 422 拒绝且不落盘（单测 9+3 项覆盖；PDF 422 已 curl 实测）
- [x] `AgentChatRequest` 纯文本请求行为与改造前完全一致（纯文本回归 curl 200 正常；评估全量基线运行中）
- [x] 带附件轮次使用 `OPENAI_VISION_MODEL`，模型回答体现图片内容（glm-5.3-flash 正确回答红色/绿色像素图）
- [x] 未配置 `OPENAI_VISION_MODEL` 时带附件返回 422 `vision_model_not_configured` 且不调用模型（配置前 curl 实测 422）
- [x] 他人 file_id 返回 403、不存在的 file_id 返回 404（403 已 curl 实测；404 单测覆盖）
- [x] kb_id 路径携带附件返回 422（单测覆盖 + 浏览器实测前端 toast 拦截）
- [x] 历史接口返回 attachments 元数据（单测 test_chat_endpoints_preserve_attachment_metadata 断言 metadata.attachments 四字段）
- [x] checkpoint 与消息记录中不出现 base64 大字段落库到业务表；日志无 base64、user_id 不脱敏（单测断言 caplog 无内容/base64；metadata 只存 file_id/文件名/MIME/大小）
- [x] SSE 事件结构不变，`/health/ready` 正常，单 worker 启动（浏览器实测流式对话正常；服务健康在线）
- [x] `uv run ruff check src/` 通过（All checks passed；1106 pytest 全过）
