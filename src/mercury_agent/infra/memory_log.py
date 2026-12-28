"""后台记忆任务单独轮转，只记录阶段、耗时、计数和异常类型。"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def start_memory_log(directory: Path) -> RotatingFileHandler | None:
    """独立配置，避免依赖 FastAPI CLI 对应用 INFO 日志的默认处理。"""
    logger = logging.getLogger("mercury_agent.memory_jobs")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            directory / "memory-jobs.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
    except OSError:
        logger.warning("memory_log_unavailable")
        return None
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return handler


def stop_memory_log(handler: RotatingFileHandler | None) -> None:
    if handler is not None:
        logging.getLogger("mercury_agent.memory_jobs").removeHandler(handler)
        handler.close()
