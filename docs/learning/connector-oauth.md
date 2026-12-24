# 连接器里的授权与凭据

以 Alice 请 Agent 检索邮件为例。管理员允许 Alice 使用邮件连接器，Alice 还要选择**自己的邮箱**授权给该连接器。最后，当前 Agent 也需要绑定邮件查询工具。这三个判断分别解决“平台允许谁使用”“以谁的外部身份使用”“哪个 Agent 可以发起调用”。

## 从 Java 的视角读代码

| 在 Java 中常见的职责 | 本项目入口 | 做了什么 |
| --- | --- | --- |
| Controller | [connector_auth.py](../../src/mercury_agent/api/v1/routes/connector_auth.py) | 获取当前登录用户，检查平台授权，生成跳转地址和浏览器 cookie，验证回调 |
| 配置 Bean | [config.py](../../src/mercury_agent/connectors/config.py) 的 `RemoteConfig` | 服务端指定受信任的 MCP 地址和 OAuth 端点。请求体不能自定义地址 |
| OAuth 服务与凭据仓库 | [credentials.py](../../src/mercury_agent/connectors/credentials.py) 的 `CredentialVault` | 加密保存、刷新、删除用户令牌。服务端凭据不进入提示词 |
| 连接池 | [pool.py](../../src/mercury_agent/connectors/pool.py) | 池键包含服务、用户、授权版本。不同用户不会拿到同一条带凭据的连接 |

## 用本地 Swagger 走一遍授权

`CONNECTOR_ACCESS_KEYS`、`CONNECTOR_ADMINS` 和授权接口使用用户表的 `id`。先创建用户并在 `GET /api/v1/users` 取得 ID，或直接用已有的 `local-user`。下面是结构示例，域名和占位符都要替换。远端必须提供兼容的 HTTPS MCP 服务。已有 OAuth 应用还需在第三方平台登记完全一致的回调地址。示例只给邮件读取权限，实际权限名称以你的服务商配置为准。

```dotenv
CONNECTOR_ACCESS_KEYS='{"local-user":"<替换为Alice的独立随机令牌>"}'
CONNECTOR_ADMINS='["local-user"]'
CONNECTOR_VAULT_KEY=<替换为Fernet密钥>
CONNECTOR_REMOTES='{"mail":{"url":"https://mcp.example.com/mail","oauth":{"authorization_url":"https://id.example.com/authorize","token_url":"https://id.example.com/token","client_id":"example-client","redirect_uri":"http://127.0.0.1:8000/api/v1/connectors/oauth/callback","scopes":["mail.read"],"resource":"https://mcp.example.com/mail"}}}'
```

在本机运行以下命令生成示例中所需的两种密钥。保存到未纳入版本控制的 `.env`，不要贴到聊天或提交到仓库。保管好加密密钥，随意重新生成会导致原有密文无法读取。

```bash
uv run python -c 'from secrets import token_urlsafe; print(token_urlsafe(32))'
uv run python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())'
```

1. 重启后从 [Swagger](http://127.0.0.1:8000/docs) 以 Alice 身份登录。本文用默认账号 `local-user` 代表 Alice。使用 `PUT /api/v1/connectors/mail/grant` 提交 `{"user_id":"local-user","enabled":true}`。
2. 执行 `POST /api/v1/connectors/mail/oauth/start`。从返回值复制 `url`，在**同一个浏览器配置文件**中打开，核对服务商、账号和权限，再按需确认。使用 `127.0.0.1` 作为回调域名时，起始请求也要用 `127.0.0.1`，避免混用 `localhost`。
3. 浏览器回到 `GET /api/v1/connectors/oauth/callback`，看到 `{"server":"mail","authorized":true}` 即代表个人凭据已保存。随后还需要按项目的工具目录管理流程同步远程工具、给 Agent 绑定所需工具。
4. 解绑时执行 `DELETE /api/v1/connectors/mail/credential`，它会删除本地凭据和待完成的授权请求，并通知服务关闭关联连接。要让服务商也撤销授权，请到对应第三方的授权管理页操作。

示例按公开客户端处理，使用 PKCE 的 S256 方法。有 `client_secret` 时默认使用 `client_secret_basic`，仅在提供方明确要求时将 `token_auth_method` 设为 `client_secret_post`。`resource` 是发给授权服务器的资源标识，若配置必须等于 MCP URL。`issuer` 配置后会校验回调里的 `iss`。服务商不支持对应参数时应核对其文档再接入。

如果服务商直接颁发 Bearer 令牌，`CONNECTOR_REMOTES` 的该服务仅保留 `url`，省略 `oauth`。使用 `PUT /api/v1/connectors/{server}/credential` 提交 `{"token":"<该用户的外部服务令牌>"}`。请求头中的登录令牌标识 Alice，正文令牌用于第三方服务。两个令牌要分别保管。

## 为什么需要 state、PKCE 和授权版本

- `start` 在本地为 Alice 和 mail 生成 10 分钟有效的随机 `state`，数据库只存摘要。浏览器还持有仅用于回调的 HttpOnly cookie。每个用户和连接器只保留最近一笔请求。过期、重复或来自另一浏览器的回调都会被拒绝。
- 按 [PKCE 规范](https://www.rfc-editor.org/rfc/rfc7636.html)，跳转时发送 `code_challenge`，服务端加密保存 `code_verifier`，换取令牌时再提供校验串。浏览器不会收到访问令牌。回调从服务端记录还原 Alice，忽略额外的用户 ID，并在换码前后检查权限。
- `get` 检查收件方地址与 OAuth 配置，发现令牌临近过期时，使用 `refresh_token` 刷新。同进程同一用户和服务共用一把异步锁。刷新成功生成新版本，旧版本连接不会用于下一轮调用。如果撤权和刷新同时发生，旧响应不能把凭据写回来。
- `connector_credentials` 和 `connector_oauth_states` 使用 [Fernet](https://cryptography.io/en/latest/fernet/) 加密敏感内容，连接器名及用户 ID 等索引列仍然可读。部署时不要让网关记录回调 URL 的查询串、Authorization 请求头或凭据请求正文。

该实现按学习项目的单进程部署设计。没有进行第三方应用动态注册、服务商侧全局登出或多进程分布式锁。离线复现可运行 `uv run pytest -q tests/test_connector_credentials.py`，测试通过 `httpx.MockTransport` 模拟授权服务，不需要真实邮箱或令牌。
