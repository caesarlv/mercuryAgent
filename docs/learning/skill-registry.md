# 学习说明：Skill 如何进入 Agent

本章对应迭代计划第 5 阶段。目标是理解 Skill 从本地文件到 DeepAgents 可发现来源的完整路径。Skill 正文继续使用容易阅读的 Markdown；单独的 TOML 元数据说明 Skill 的身份和来源；Agent 定义再通过名字选择自己需要的 Skill。

## 先用一句话区分 Tool 和 Skill

- **Tool 是动作**：模型可以调用它让程序做一件事，例如查询天气、搜索网页或统计单词。
- **Skill 是知识/流程**：它告诉模型遇到某类任务时如何分析和组织工作，例如怎样辅导 Python 初学者。

Skill 本身不等于工具授权。给 Agent 加了写作 Skill，不会因此获得文件写权限；能做哪些动作仍由 Agent 定义里的 `tool_names` 决定。

## 三份文件分别回答什么

项目里一个 Skill 由三部分组成：

| 文件 | 回答的问题 | 示例 |
| --- | --- | --- |
| `agent_definitions/python-coach.toml` | 哪个 Agent 要用这个 Skill？ | `skill_names = ["python-concept-tutor"]` |
| `skill_definitions/python-concept-tutor.toml` | 这个名字对应哪个 Skill、内容从哪里来？ | `source = "python-concept-tutor"` |
| `skills/python-concept-tutor/SKILL.md` | 模型需要遵循的具体知识和步骤是什么？ | frontmatter 加 Markdown 正文 |

Agent 只引用稳定名称，不直接填写文件系统路径。来源由项目自己的 Skill 定义管理，这样同一个目录不会被多个名字无意间重复登记。

```mermaid
flowchart LR
    A[Agent TOML<br/>skill_names] --> B[SkillRegistry.resolve_sources]
    C[skill_definitions/*.toml<br/>name/version/source] --> B
    D[skills/*/SKILL.md<br/>name/description/正文] --> E[启动时检查]
    C --> E
    B --> F[DeepAgents 可发现来源<br/>/skills/python-concept-tutor/]
    F --> G[create_deep_agent skills 参数]
    H[CompositeBackend] --> I[本地 skills/ 只读文件]
    G --> H
```

## 从 Agent 配置追到实际加载位置

以 `python-coach` 为例，顺着下面几步读代码：

1. [python-coach.toml](../../agent_definitions/python-coach.toml) 写 `skill_names = ["python-concept-tutor"]`。这是名字引用，不是 Skill 正文。
2. [python-concept-tutor.toml](../../skill_definitions/python-concept-tutor.toml) 说明名称、版本和 `source`。这里的 `source` 是相对 `skills/` 的目录。
3. [SKILL.md](../../skills/python-concept-tutor/SKILL.md) 保存人能读的内容。YAML frontmatter 提供 `name` 和 `description`，正文提供实际操作知识。
4. [SkillRegistry](../../src/mercury_agent/skill_definitions/registry.py) 在启动时读取所有元数据，并验证来源路径、frontmatter 和重名。
5. [应用组装代码](../../src/mercury_agent/infra/runtime.py) 对每份 Agent 定义调用 `resolve_sources()`，获得该 Agent 自己的 Skill 清单。
6. [DeepAgents 工厂](../../src/mercury_agent/infra/runtime_factories.py) 把清单传给 `create_deep_agent(skills=...)`。`CompositeBackend` 将 `/skills/` 虚拟路径映射到本地 `skills/` 目录。

`learning-agent` 选择 `k12-edu-tutor`；`python-coach` 选择 `python-concept-tutor`；`writing-coach` 不选择 Skill，而且使用 ReAct runtime。这说明 Skills 属于单个 Agent 的能力配置，不是启动后自动给所有 Agent 的全局提示词。

## Registry 在启动时做哪些检查

加载 `skill_definitions/*.toml` 时，Registry 会：

1. 按文件名排序读取 TOML，并校验 `name`、`version`、`source` 等元数据。
2. 检查 `source` 是 `skills/` 下的相对目录；拒绝绝对路径、`..` 和通过符号链接逃离 `skills/` 的来源。
3. 要求来源目录名与 Skill 名一致，并检查 `SKILL.md` 存在。
4. 解析 `SKILL.md` 开头的 YAML frontmatter，核对其中的 `name` 与 TOML 一致，并读取简介。
5. 拒绝重复 Skill 名称和两个定义指向同一个 `SKILL.md`。

随后 `resolve_sources(names, agent_name=...)` 按 Agent 清单逐项查找。缺失名字、重复引用或拼写错误会指出 Agent、出错名字和已登记的 Skill 列表。定义是在服务启动时加载的；修改 Agent 或 Skill 配置后要重启服务。

## 为什么来源要写两次名字

例如：

```toml
# skill_definitions/python-concept-tutor.toml
name = "python-concept-tutor"
version = "1.0.0"
source = "python-concept-tutor"
```

`name` 是 Registry 对外的稳定引用；`source` 是实际内容目录。此项目要求目录名与稳定名称一致，让初学者可以直接定位文件，也在启动时校验二者一致。以后来源格式变化时，可以集中调整 Registry，而不需要让每份 Agent 定义都知道本地目录细节。

## Skill 怎么被模型看到

文件放进 `skills/` 还不够。DeepAgents 工厂必须把 Registry 解析出的来源传给 `create_deep_agent(skills=...)`。这样 DeepAgents 才能把对应 Skill 纳入可发现目录。

DeepAgents 采用渐进式披露：Agent 先看到 Skill 的名字和简介；当用户任务与简介相关时，再读取完整 `SKILL.md`。所以简介要说明适用场景，正文再写详细流程。项目通过 `CompositeBackend` 把虚拟 `/skills/` 路径映射到本地 `skills/` 目录，其它虚拟文件留在 `StateBackend`。

项目还对 `/skills/**` 设置写操作拒绝规则。Agent 可以读取并遵循 Skill 内容，不能通过 DeepAgents 文件工具改写 Skill 文件。请把 Skill 看作可信的项目配置：只有你信任的内容才应该放进这个目录。

## 为什么 ReAct 不支持这里的 Skill

当前 `writing-coach` 用的是基础 `create_agent` ReAct runtime。它没有配置 DeepAgents 的 Skill 发现、文件后端和权限规则。因此 ReAct Agent 若填写非空 `skill_names`，启动时会清楚报错；不会忽略配置造成“看起来加载了但模型没读到”的误解。

## 如何增加一个 Skill

1. 在 `skills/<稳定名称>/SKILL.md` 新建文件，开头加上 `name` 和 `description` 的 YAML frontmatter，再写 Markdown 内容。
2. 在 `skill_definitions/<稳定名称>.toml` 中声明唯一名称、版本和相对来源目录。
3. 在需要使用它的 `agent_definitions/<agent>.toml` 中，将名称加入 `skill_names`。
4. 确认该 Agent 使用 `deepagents` runtime，然后重启服务。若缺文件、名称不一致或来源错误，启动错误会指出检查点。

示例：

```toml
# agent_definitions/python-coach.toml
runtime_type = "deepagents"
skill_names = ["python-concept-tutor"]
```

注意，完整 Agent TOML 还需要 `name`、`version`、`model`、`system_prompt` 和 `tool_names` 等必需字段。

## 代码阅读顺序

1. [Agent TOML](../../agent_definitions/python-coach.toml)：看 Agent 如何按名称选择 Skill。
2. [Skill 元数据 TOML](../../skill_definitions/python-concept-tutor.toml)：看稳定名称如何指向本地来源。
3. [Skill 正文](../../skills/python-concept-tutor/SKILL.md)：看模型最终需要遵循的内容格式。
4. `src/mercury_agent/skill_definitions/models.py`：看 Pydantic 元数据约束。
5. `src/mercury_agent/skill_definitions/registry.py`：看文件校验和按名称解析。
6. `src/mercury_agent/infra/runtime.py`：看 Registry 如何在启动时参与 Agent 装配。
7. `src/mercury_agent/infra/runtime_factories.py`：看 `skills`、文件后端和只读权限怎样交给 DeepAgents。

## 这一阶段的边界

这是本地文件、进程内 Registry 的学习实现。它没有数据库、远程市场、在线安装或热更新；TOML 在进程启动时加载。Skill 内容保存在项目里，添加或修改后需要重启服务。
