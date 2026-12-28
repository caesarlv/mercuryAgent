#!/usr/bin/env bash
# Run as the application user. Dependencies are installed only during setup.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
test -f .env
node -e 'const [major, minor] = process.versions.node.split(".").map(Number); if (major < 22 || (major === 22 && minor < 7)) throw Error("Node.js >=22.7 required")'
npm ci --prefix deploy/mcp --prefer-offline --ignore-scripts --no-fund --no-audit
.venv/bin/python - <<'PY'
import secrets
from dotenv import dotenv_values, set_key
from cryptography.fernet import Fernet
values = dotenv_values(".env")
if not values.get("CONNECTOR_VAULT_KEY"):
    set_key(".env", "CONNECTOR_VAULT_KEY", Fernet.generate_key().decode(), quote_mode="never")
if not values.get("MCP_HTTP_TOKEN"):
    set_key(".env", "MCP_HTTP_TOKEN", secrets.token_urlsafe(40), quote_mode="never")
if not values.get("MCP_HTTP_BASE_URL"):
    set_key(".env", "MCP_HTTP_BASE_URL", "http://127.0.0.1:8765", quote_mode="never")
PY
if [[ "$(uname)" == Darwin ]]; then
    label=me.mercurylake.mcp
    plist="$HOME/Library/LaunchAgents/$label.plist"
    mkdir -p "$HOME/Library/LaunchAgents"
    .venv/bin/python - "$label" "$plist" "$(command -v node)" <<'PY'
import plistlib, sys
from pathlib import Path
label, path, node = sys.argv[1:]
Path(path).write_bytes(plistlib.dumps(dict(
    Label=label, ProgramArguments=[node, str(Path("deploy/mcp/server.mjs").resolve())],
    WorkingDirectory=str(Path.cwd()), RunAtLoad=True, KeepAlive=dict(SuccessfulExit=False),
    Umask=0o077,
)))
PY
    domain="gui/$(id -u)"
    if launchctl print "$domain/$label" >/dev/null 2>&1; then
        launchctl bootout "$domain/$label"
    fi
    launchctl bootstrap "$domain" "$plist"
fi
