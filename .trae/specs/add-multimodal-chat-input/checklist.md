# Checklist

- [ ] `POST /api/v1/files` 上传 PNG/JPEG/WebP 返回 file_id，文件落盘 `data/uploads/{user_id}/`
- [ ] PDF、>10MB、第 6 个附件均被 422 拒绝且不落盘
- [ ] `AgentChatRequest` 纯文本请求行为与改造前完全一致（评估冒烟通过）
- [ ] 带附件轮次使用 `OPENAI_VISION_MODEL`，模型回答体现图片内容
- [ ] 未配置 `OPENAI_VISION_MODEL` 时带附件返回 422 `vision_model_not_configured` 且不调用模型
- [ ] 他人 file_id 返回 403、不存在的 file_id 返回 404
- [ ] kb_id 路径携带附件返回 422
- [ ] 历史接口返回 attachments 元数据（id/文件名/MIME/大小）
- [ ] checkpoint 与消息记录中不出现 base64 大字段落库到业务表；日志无 base64、user_id 不脱敏
- [ ] SSE 事件结构不变，`/health/ready` 正常，单 worker 启动
- [ ] `uv run ruff check src/` 通过
