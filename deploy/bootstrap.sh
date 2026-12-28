#!/usr/bin/env bash
# mercuryAgent 一键安装 + 启动（macOS）
#
# 同事只需两步：
#   git clone <仓库地址> mercuryAgent && cd mercuryAgent
#   bash deploy/bootstrap.sh
#
# 脚本依次做四件事：
#   1. 检查并安装 uv（Python 包管理器，会自动下载托管的 Python 3.12，无需手动装 Python）
#   2. 按 uv.lock 锁定版本精确安装依赖
#   3. 首次运行时生成 .env 并提醒填写密钥
#   4. 单进程启动服务（后台记忆和图索引任务由单个消费者调度）
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# ---------- 1) uv ----------
if ! command -v uv >/dev/null 2>&1; then
    echo "==> 未检测到 uv，开始安装..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # 安装位置是 ~/.local/bin，当前会话需要手动加入 PATH
    export PATH="$HOME/.local/bin:$PATH"
fi

# ---------- 2) 依赖 ----------
echo "==> 安装依赖（按 uv.lock 锁定版本，约 1-2 分钟）..."
# 国内网络直连 PyPI 容易超时，默认走清华镜像；网络畅通时可去掉此行
UV_DEFAULT_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple" uv sync --python 3.12

# ---------- 3) 配置 ----------
if [ ! -f .env ]; then
    if [ -f .env.example ]; then
        cp .env.example .env
    else
        (umask 077; printf '%s\n' 'APP_ENV=dev' 'DATABASE_BACKEND=sqlite' 'OPENAI_API_KEY=your-api-key' > .env)
    fi
    echo "==> 已生成 .env，请填写以下配置后重新运行本脚本："
    echo "      OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL   对话模型（必填）"
    echo "      ARK_API_KEY                                        记忆功能向量检索（可选）"
    echo "      VOLCENGINE_SEARCH_API_KEY                          搜索工具（可选）"
    open -e .env 2>/dev/null || true
    exit 0
fi
if grep -q '^OPENAI_API_KEY=your-api-key' .env; then
    echo "==> .env 里的 OPENAI_API_KEY 还没填，填写保存后重新运行本脚本"
    open -e .env 2>/dev/null || true
    exit 1
fi

# ---------- 4) 启动 ----------
# 本地 MCP 由 launchd 独立托管，重复启动应用不重新安装依赖。
if [[ "$(uname)" == Darwin ]] && ! grep -Eq '^APP_ENV=.*prod' .env &&
   ! grep -Eq '^MCP_HTTP_BASE_URL=.*https://' .env &&
   ! launchctl print "gui/$(id -u)/me.mercurylake.mcp" >/dev/null 2>&1; then
    bash deploy/install-mcp.sh
fi
echo "==> 启动服务：文档页面 http://127.0.0.1:8000/docs"
echo "    停止服务：Ctrl + C"
exec uv run fastapi run --host 127.0.0.1 --port 8000 src/mercury_agent/main.py
