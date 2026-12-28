# Mercury 单机运行与验收

Mac 与 ECS 运行同一份应用代码和同一份依赖锁。两个环境分别存储对话、知识库、个人记忆与任务，不同步历史库。生产 MySQL 故障不会触发 SQLite 回退。切换环境不会迁移历史数据。

| 服务 | 回环端口 | 持久化内容 |
| --- | --- | --- |
| Mercury | 8000 | 仅单进程执行后台任务，租户的 Agent 模板、工作目录和技能缓存位于 data/tenants |
| SQLite（dev） | 无 | 每个租户在 `data/tenants/<id>/` 存储 app.sqlite3、app.connectors.sqlite3、knowledge.sqlite3 和 history.db |
| MySQL 8.4（prod） | 13306 | 业务记录、连接器、LangGraph 断点、Mem0 历史和最近十条消息、知识库原文与中文倒排表 |
| Milvus 2.6.27 | 19530、9091 | 个人记忆与知识库分别使用租户专属集合，支持向量和 BM25 |
| Neo4j 5 Community | 7687、7474 | Graphiti 知识库实体、关系与证据关联 |

```mermaid
sequenceDiagram
  participant U as 浏览器
  participant A as Mercury
  participant D as 租户数据库
  participant V as Milvus
  participant G as Neo4j
  participant L as 模型服务
  opt 新用户首次申请
    U->>A: POST /api/v1/session/register
    A->>D: 创建待审账号和申请，禁用登录
    A-->>U: 202 等待审核，不签发会话
    管理员->>A: 核对工作区和用户名，通过或拒绝
    A->>D: 同一事务写入审核结果，仅通过时启用账号
  end
  opt 首次登录或重新登录
    U->>A: POST /api/v1/session，提交工作区、用户名和密码
    A->>D: 保存登录凭据摘要、成员、密钥校验值和过期时间
    A-->>U: HttpOnly Cookie 和当前登录标识
  end
  U->>A: GET /api/v1/session，凭 Cookie 恢复登录
  A-->>U: 工作区、成员、登录标识与过期时间
  U->>A: Cookie、登录标识、对话 ID、问题
  A->>D: 验证会话归属、读取图状态或知识库权限
  opt 需要检索
    A->>V: 在租户集合内召回
    opt 启用了知识图谱
      A->>G: 限定授权的图组检索关系
    end
    A->>D: 按当前发布版本核对原文与引用
  end
  A->>L: 问题与获准使用的上下文
  L-->>A: 回答或工具调用
  A->>D: 保存消息、普通 Agent 断点和待处理任务
  A-->>U: 回答、证据和执行状态
```

## 在 Mac 上运行

安装 Docker CLI、Colima、Node.js 22.7+ 和 uv。在项目根目录准备好 .env 和 .venv 后执行 `bash deploy/install-mcp.sh` 安装依赖并注册 macOS 登录后自动启动的服务。首次启动时从 .env.example 生成 .env，填写模型与工作区配置。新工作区要先配置 TENANTS。已存在的 .env 不要覆盖。

```bash
bash deploy/bootstrap.sh
```

本机 `.env` 使用以下配置，保留已有密钥和租户清单。

```dotenv
APP_ENV=dev
DATABASE_BACKEND=sqlite
MEMORY_MILVUS_URI=http://127.0.0.1:19530
GRAPH_ENABLED=true
NEO4J_URI=bolt://127.0.0.1:7687
```

直接启动 `.venv/bin/fastapi run --host 127.0.0.1 --port 8000 src/mercury_agent/main.py` 也会执行同一套准备流程。SQLite 用 Python 内置驱动，无需服务。应用只在 dev 自动启动本机标准地址的依赖，多个租户共用一次启动。启用长期记忆或配置方舟向量密钥时启动 Milvus，开启图谱时启动 Neo4j。云端和远程地址不会触发本机容器管理。

应用退出后容器继续运行。如需释放资源，先停应用，再用 `colima stop --profile mercury`。下次启动应用会恢复虚拟机并复用数据卷。不要删除虚拟机或数据卷。使用 `.venv/bin/python deploy/check-stack.py` 检查已配置 API 管理员的工作区。新库的管理员可在本机终端用 `.venv/bin/python -m mercury_agent.account_password north owner` 设置密码，按实际租户和账号替换参数。

## 在 ECS 上维护

工作目录为 /opt/mercury/app。应用进程用户为 mercury。数据库端口和应用仅绑定 127.0.0.1。SSH 隧道把云端页面转到本机 18000，便于同时保留 8000 本地开发环境。使用工作区用户名和密码登录。详见[账号、角色与租户管理](accounts.md)。

登录框和账号菜单会显示环境名。环境由项目 `.env` 的 `APP_ENV` 指定。云端用 `prod`。同一个浏览器中，登录有效期为 7 天，刷新、切换页面或新开标签页均可恢复。本地开发与 SSH 隧道入口分别登录。点击右上角账号可切换或退出，其他已打开的同站标签页会同步。更改账号密码后，旧会话失效。直接调用 API 仍使用 Bearer 密钥。

```bash
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18000:127.0.0.1:8000 -i "$HOME/Desktop/_mercury.pem" root@你的ECS地址
```

在服务器上检查运行状态。

```bash
cd /opt/mercury/app
systemctl status mercury-agent --no-pager
docker ps
docker stats --no-stream
df -h /
free -h
runuser -u mercury -- env PYTHON_DOTENV_DISABLED=1 .venv/bin/python deploy/check-stack.py
```

验收脚本检查健康页、鉴权、业务表、向量集合和 Neo4j。多租户时会在各工作区创建、读回并删除一条临时会话。不会调用大模型。

### 更新代码

只传应用源码、公开模板、静态资源、部署脚本和依赖清单。不要把本地 .env、data、mcp_workspace、.venv 或私钥打包上传。先备份服务器上独立维护的配置和数据，在部署目录执行以下步骤。服务端只有变更租户清单时才需重跑数据库授权脚本。

```bash
cd /opt/mercury/app
runuser -u mercury -- env UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple uv sync --frozen --no-dev --python /opt/mercury/python/bin/python3.12
# 初次安装或更新 MCP 依赖时执行。每个环境单独生成令牌。
runuser -u mercury -- env HOME=/opt/mercury bash deploy/install-mcp.sh
install -m 644 deploy/mercury-mcp.service /etc/systemd/system/mercury-mcp.service
systemctl daemon-reload
systemctl enable mercury-mcp
systemctl restart mercury-mcp
systemctl restart mercury-agent
curl -fsS --retry 15 --retry-connrefused --retry-delay 2 http://127.0.0.1:8000/health/ready
```

三库使用命名卷 mercury-mysql-data、mercury-milvus-data、mercury-neo4j-data。重启时复用原卷，避免执行清卷指令。应用与数据库全部在同一块盘上，命名卷不能替代异机备份。保留 .env 和原密码，改动 .env 中的密码不会替已初始化的数据库重设密码。单机 2 核 8 GiB 批量建图时注意内存和磁盘峰值。

### 全新 Linux 主机初始化

需要 Docker、Node.js、uv、Python 3.12 和独立 mercury 系统用户。先由该用户在部署目录安装依赖。配置 .env 的 APP_ENV=prod、DATABASE_BACKEND=mysql、MYSQL_PORT=13306、MEMORY_MILVUS_URI=http://127.0.0.1:19530 和 GRAPH_ENABLED=true，设置独立 NEO4J_PASSWORD。预先拉取官方 mysql:8.4、milvusdb/milvus:v2.6.27、neo4j:5-community，使用加速源时核验对应平台的官方摘要。然后执行以下命令。

```bash
cd /opt/mercury/app
bash deploy/linux-stores.sh
runuser -u mercury -- env HOME=/opt/mercury bash deploy/install-mcp.sh
install -m 644 deploy/mercury-mcp.service /etc/systemd/system/mercury-mcp.service
systemctl daemon-reload
systemctl enable mercury-mcp
systemctl restart mercury-mcp
install -m 644 deploy/mercury-agent.service /etc/systemd/system/mercury-agent.service
systemctl daemon-reload
systemctl enable --now mercury-agent
```

搜索与天气由独立的 mercury-mcp 进程提供。需要 Node.js 22.7+。安装脚本使用锁文件，保留已有 .env 配置，缺少令牌时生成 MCP_HTTP_TOKEN。用 `curl -fsS http://127.0.0.1:8765/health` 查进程，用连接器页的目录同步查 MCP 协议与鉴权。仅搜索需要 VOLCENGINE_SEARCH_API_KEY。修改 .env 后重启两个服务。

### 真实 MySQL 回归

只有手动运行 MySQL 集成测试时，才需要在独立的测试环境使用 .venv/bin/python deploy/mysql.py --tests 预建隔离测试库。设置 MERCURY_TEST_MYSQL_DATABASE=mercury_test_integration、MERCURY_TEST_MYSQL_HOST=127.0.0.1、MERCURY_TEST_MYSQL_PORT=13306、MERCURY_TEST_MYSQL_USER=mercury 和 MERCURY_TEST_MYSQL_PASSWORD。请通过测试进程注入密码，避免将密码写入命令历史。再执行 .venv/bin/pytest -q tests/test_mysql_*.py。原有离线测试沿用临时文件夹中的 SQLite 测试夹具。
