"""Provision Mercury's dedicated MySQL container and explicit per-workspace grants."""

import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".env"
DOCKER = ["docker", "--context", "colima-mercury"] if sys.platform == "darwin" else ["docker"]
NAME = "mercury-mysql"


def run(*args, **kwargs):
    return subprocess.run([*DOCKER, *args], check=True, text=True, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tests", action="store_true", help="create isolated integration databases"
    )
    options = parser.parse_args()
    if not ENV.is_file():
        raise SystemExit("Create .env first")
    ENV.chmod(0o600)
    env = dotenv_values(ENV, interpolate=False)
    if not env.get("MYSQL_PASSWORD"):
        password = secrets.token_hex(24)
        with ENV.open("a") as stream:
            stream.write(f"\nMYSQL_PASSWORD={password}\n")
        env["MYSQL_PASSWORD"] = password
    password = env["MYSQL_PASSWORD"]
    port = int(env.get("MYSQL_PORT", "13306"))
    user = env.get("MYSQL_USER", "mercury")
    prefix = env.get("MYSQL_DATABASE", "mercury")
    names = [prefix]
    for tenant in json.loads(env.get("TENANTS", "[]")):
        names.append(prefix + "_t_" + tenant["id"].replace("-", "_"))
    if options.tests:
        names += [
            "mercury_test_" + key for key in ("records", "knowledge", "checkpoint", "integration")
        ]
    if not all(re.fullmatch("[a-z][a-z0-9_]{0,63}", item) for item in [*names, user]):
        raise SystemExit("Invalid database/user identifier")
    if not re.fullmatch(r"[A-Za-z0-9_@.!+-]{16,128}", password):
        raise SystemExit("Use a generated MySQL password or at least 16 safe characters")
    exists = run(
        "ps", "-a", "--filter", f"name=^/{NAME}$", "--format", "{{.Names}}", capture_output=True
    ).stdout.strip()
    if not exists:
        run(
            "run",
            "-d",
            "--name",
            NAME,
            "--restart",
            "unless-stopped",
            "--label",
            "mercury.managed=mysql",
            "--log-opt",
            "max-size=20m",
            "--log-opt",
            "max-file=3",
            "-p",
            f"127.0.0.1:{port}:3306",
            "-v",
            "mercury-mysql-data:/var/lib/mysql",
            "-e",
            "MYSQL_ROOT_PASSWORD",
            "-e",
            "MYSQL_ROOT_HOST=localhost",
            "mysql:8.4",
            "--max-connections=80",
            "--innodb-buffer-pool-size=256M",
            "--performance-schema=OFF",
            "--log-bin-trust-function-creators=ON",
            "--character-set-server=utf8mb4",
            "--collation-server=utf8mb4_0900_bin",
            "--max-allowed-packet=64M",
            env={**os.environ, "MYSQL_ROOT_PASSWORD": secrets.token_hex(32)},
        )
    elif (
        run(
            "inspect",
            "-f",
            '{{ index .Config.Labels "mercury.managed" }}',
            NAME,
            capture_output=True,
        ).stdout.strip()
        != "mysql"
    ):
        raise SystemExit("Refusing to reuse an unmanaged container")
    else:
        run("start", NAME)
    cmd = [
        "exec",
        "-i",
        NAME,
        "sh",
        "-c",
        'MYSQL_PWD="$MYSQL_ROOT_PASSWORD" exec mysql -uroot --protocol=SOCKET -N',
    ]
    for _ in range(90):
        try:
            if (
                run(*cmd, input="SELECT @@skip_networking;", capture_output=True).stdout.strip()
                != "0"
            ):
                time.sleep(1)
                continue
            break
        except subprocess.CalledProcessError:
            time.sleep(2)
    else:
        raise SystemExit("MySQL startup timeout")
    sql = [f"CREATE USER IF NOT EXISTS '{user}'@'%' IDENTIFIED BY '{password}';"]
    for name in names:
        sql += [
            f"CREATE DATABASE IF NOT EXISTS `{name}` CHARSET utf8mb4 COLLATE utf8mb4_0900_bin;",
            f"GRANT ALL ON `{name.replace('_', chr(92) + '_')}`.* TO '{user}'@'%';",
        ]
    if json.loads(env.get("TENANTS", "[]")):
        # Allow online provisioning only in the dedicated tenant namespace. No global GRANT.
        namespace = (prefix + "_t_").replace("_", chr(92) + "_") + "%"
        sql.append(
            f"GRANT SELECT,INSERT,UPDATE,DELETE,CREATE,INDEX,ALTER,REFERENCES,DROP,"
            "CREATE VIEW,SHOW VIEW,CREATE TEMPORARY TABLES,TRIGGER "
            f"ON `{namespace}`.* TO '{user}'@'%';"
        )
    try:
        run(*cmd, input="\n".join(sql), capture_output=True)
    except subprocess.CalledProcessError:
        raise SystemExit("Database provisioning failed, check server permissions") from None
    print(f"MySQL ready on loopback port {port} ({len(names)} databases)")


if __name__ == "__main__":
    main()
