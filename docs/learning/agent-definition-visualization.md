# Agent 声明可视化与配置存储

## 本次实现

H5 对话工作台的 Agent 选择框下方新增“查看 Agent 声明”。选择 Agent 后打开只读详情卡片，可以查看：

- Agent 名称与版本
- Runtime 类型和模型名
- 系统提示词
- 明确授权的工具
- 引用的 Skills
- 调用前需要人工审批的工具

这些信息来自启动时已校验的 `AgentDefinition`，页面通过 `GET /api/v1/agents` 获取。页面没有第二份配置，也不直接读取 TOML 文件。

## 调用链

```text
agent_definitions/*.toml
  → load_agent_definitions()
  → Pydantic AgentDefinition 校验
  → RuntimeFactory 创建实际运行图
  → AgentService 保留对应的只读定义
  → GET /api/v1/agents 返回 names + definitions
  → H5 根据当前选择展示定义
```

接口中的 `agents` 字符串列表保留，兼容现有 H5 选择器；新增 `definitions` 字段提供详细声明。因此旧客户端只读 `agents` 时不受影响。

## 为什么先不迁到 MySQL

当前项目把 Agent 配置当作应用代码的一部分：启动时读取 TOML、校验工具和 Skill 引用、创建 LangGraph。Agent 实例仍是启动期构造的对象。只把 TOML 文本搬进 MySQL，并不会自动让 Agent 能热更新；还需要设计：

1. 配置表结构和 schema 版本迁移。
2. 启动时如何读取、校验，并在无效配置时阻止服务就绪。
3. 更新配置后怎样安全地重建 Runtime 和模型资源。
4. 正在运行的会话继续使用旧配置，还是立即切换到新版本。
5. 多 worker 如何同步缓存与运行图版本。
6. 编辑权限、审计记录、发布/回滚和密钥字段的保护。

在当前单机学习项目里，先做声明可视化可以帮助理解配置如何进入 Runtime，同时保持 TOML 为唯一事实来源。项目现有用户、会话和消息数据使用 SQLite，尚未配置 MySQL 连接、迁移工具或数据库服务。

## 什么时候改为数据库存储

当需要网页新增/编辑 Agent、多个管理员协作、配置审计或无代码发布时，再把声明抽象成 `AgentDefinitionRepository`：

```text
AgentDefinitionRepository
  ├── TomlAgentDefinitionRepository  # 当前本地学习实现
  └── MySqlAgentDefinitionRepository # 以后需要时增加
```

应用层通过 Repository 读取定义，验证与 RuntimeFactory 仍复用同一套 `AgentDefinition`。数据库保存的是声明数据；运行图仍需在进程启动或受控发布流程中创建。生产环境还要为配置增加版本号和发布状态，不能让每次聊天都重新读取/编译 Agent。

## 代码位置

- 定义模型：`src/mercury_agent/agent_definitions/models.py`
- TOML 加载与校验：`src/mercury_agent/agent_definitions/loader.py`
- 应用服务保留已装配定义：`src/mercury_agent/application/services.py`
- 查看 API：`src/mercury_agent/api/v1/routes/agents.py`
- H5 详情卡片：`src/mercury_agent/web/index.html`
