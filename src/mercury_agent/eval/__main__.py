"""评估入口：uv run python -m mercury_agent.eval 执行黄金集并产出报告。"""

import argparse
import asyncio
import json
import logging
import sqlite3
import sys
from pathlib import Path
from uuid import uuid4

import httpx

from mercury_agent.application.local_data import LocalDataService
from mercury_agent.core.config import Settings
from mercury_agent.eval import report
from mercury_agent.eval.judge import JudgeService
from mercury_agent.eval.models import GoldenCase, describe_distribution, load_golden_set
from mercury_agent.eval.runner import AgentStreamRunner

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mercury_agent.eval",
        description="对运行中的 mercuryAgent 服务执行黄金集评估并产出基线报告。",
    )
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条（冒烟）")
    parser.add_argument("--agent", type=str, default=None, help="只跑指定 Agent 的 case")
    parser.add_argument("--list", action="store_true", help="打印黄金集条数与分布")
    parser.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL, help="服务地址")
    return parser.parse_args()


async def _preflight(base_url: str) -> None:
    """先确认服务可用，避免跑到一半才失败。"""
    try:
        response = await httpx.AsyncClient().get(f"{base_url.rstrip('/')}/health/ready")
        if response.status_code == 200:
            return
        raise ConnectionError(f"健康检查返回 {response.status_code}")
    except httpx.HTTPError as exc:
        raise ConnectionError(
            f"服务未启动（{exc}）。请先执行：uv run fastapi run "
            "--host 127.0.0.1 --port 8000 src/mercury_agent/main.py"
        ) from exc


async def _insert_result_with_retry(local_data: LocalDataService, record: dict) -> bool:
    """SQLite 双进程写锁兜底：busy 重试一次，仍失败落旁路 JSONL。"""
    try:
        await local_data.insert_eval_result(record)
        return True
    except sqlite3.OperationalError as exc:
        logger.warning("eval_result_insert_busy_retry", extra={"error": str(exc)})
        await asyncio.sleep(1)
        try:
            await local_data.insert_eval_result(record)
            return True
        except sqlite3.OperationalError as exc:
            logger.exception("eval_result_insert_failed_fallback_file")
            fallback = PROJECT_ROOT / "data" / "eval_reports" / "pending_results.jsonl"
            fallback.parent.mkdir(parents=True, exist_ok=True)
            with fallback.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            return False


async def _run_evaluation(cases: list[GoldenCase], base_url: str) -> int:
    settings = Settings()
    database_path = Path(settings.sqlite_db_path).expanduser()
    if not database_path.is_absolute():
        database_path = Path.cwd() / database_path

    local_data = LocalDataService(database_path)
    await local_data.initialize()
    # 对话接口按 users.id 匹配 user_id；eval-user 用固定 id 幂等创建，
    # 与 local-user 隔离，避免评估对话污染真实用户的长期记忆。
    await local_data.ensure_user(user_id="eval-user", display_name="评估专用用户")

    runner = AgentStreamRunner(base_url, settings.eval_case_timeout_seconds)
    judge = JudgeService(settings)

    run_id = str(uuid4())
    await local_data.start_eval_run(run_id, len(cases))
    logger.info("eval_run_started", extra={"run_id": run_id, "cases": len(cases)})

    inserted = 0
    for case in cases:
        execution = await runner.run(case)
        judged = {"scores": None, "reason": "未评审", "judge_error": False}
        if execution.judgeable:
            judged = await judge.judge(case, execution)
        record = {
            "id": str(uuid4()),
            "run_id": run_id,
            "case_id": case.id,
            "question": case.question,
            "answer": execution.answer,
            "trap": case.trap,
            "tool_calls": execution.tool_calls,
            "token_usage": execution.token_usage,
            "scores": judged,
            "latency_ms": execution.latency_ms,
            "status": execution.status,
        }
        if await _insert_result_with_retry(local_data, record):
            inserted += 1

    await local_data.finish_eval_run(run_id, len(cases))
    await _render_report(local_data, run_id)
    return 0 if inserted == len(cases) else 1


async def _render_report(local_data: LocalDataService, run_id: str) -> Path:
    """汇总本次 run 并与上一次 run 对比，产出 markdown 报告。"""
    results = await local_data.list_eval_results(run_id)
    metrics = report.compute_metrics(results)

    run_ids = await local_data.list_eval_run_ids(limit=2)
    previous_run_id = next((item for item in run_ids if item != run_id), None)
    previous_metrics = None
    if previous_run_id:
        previous_results = await local_data.list_eval_results(previous_run_id)
        previous_metrics = report.compute_metrics(previous_results)

    content = report.render_markdown(
        run_id=run_id,
        metrics=metrics,
        previous_metrics=previous_metrics,
        previous_run_id=previous_run_id,
        results=results,
    )
    path = report.save_report(content, PROJECT_ROOT / "data" / "eval_reports", run_id)

    print(f"run {run_id[:8]} 完成：{metrics['ok_count']}/{metrics['total_cases']} ok")
    print(f"事实正确率 {metrics['fact_rate']:.3f} | 拒答正确率 {metrics['refusal_rate']:.3f} "
          f"| 平均 token/问 {metrics['avg_tokens']:.0f} | p95 延迟 {metrics['p95_latency_ms']}ms "
          f"| 工具成功率 {metrics['tool_success_rate']:.3f}")
    if metrics["judge_error_count"]:
        print(f"注意：{metrics['judge_error_count']} 条 judge 调用失败，已单独统计")
    print(f"报告：{path}")
    return path


async def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    args = _parse_args()
    settings = Settings()
    golden_path = Path(settings.eval_golden_set_path).expanduser()
    if not golden_path.is_absolute():
        golden_path = Path.cwd() / golden_path

    try:
        cases = load_golden_set(golden_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"黄金集加载失败：{exc}", file=sys.stderr)
        return 1

    if args.agent:
        cases = [case for case in cases if case.agent_name == args.agent]
    if args.list:
        distribution = describe_distribution(cases)
        print(f"黄金集共 {len(cases)} 条，分布：{distribution}")
        return 0

    if args.limit is not None and args.limit > 0:
        cases = cases[: args.limit]

    try:
        await _preflight(args.base_url)
    except ConnectionError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return await _run_evaluation(cases, args.base_url)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
