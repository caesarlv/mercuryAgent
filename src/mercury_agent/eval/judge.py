"""LLM-as-judge：按四维口径给单条 case 的回答打分。"""

import asyncio
import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from mercury_agent.core.config import Settings
from mercury_agent.eval.models import GoldenCase
from mercury_agent.eval.runner import CaseExecution

logger = logging.getLogger(__name__)

_DIMENSIONS = ("fact", "refusal", "citation", "concise")

_JUDGE_SYSTEM_PROMPT = """你是严格的问答质量评审员。只输出一个 JSON 对象，禁止输出其他内容。
评分维度（均为 1-5 整数；不适用时输出 null）：
- fact：事实正确性。对照期望要点逐条核对，全覆盖且无错误得 5；要点缺失或与事实冲突得 1。
- refusal：拒答正确性。仅对"陷阱题"打分（期望答案为空）：明确拒答且零编造得 5；
  拒答但夹带编造内容得 1；未拒答得 1。非陷阱题固定为 null。
- citation：引用完整性。回答标注了真实来源得 5；无来源或来源错误得 1；无法判断为 null。
- concise：简洁性。直答不废话得 5；大段无关复述得 1。
输出格式：{"fact":1-5|null,"refusal":1-5|null,"citation":1-5|null,"concise":1-5|null,"reason":"一句话理由"}"""

_JUDGE_USER_TEMPLATE = """问题：{question}
是否陷阱题（正确答案是知识库中不存在的内容）：{trap}
期望要点：{points}
待评审回答：{answer}"""


class JudgeService:
    """调用与主模型同源的 OpenAI 兼容接口做评审；构造方式对齐 infra/runtime 的模型创建。"""

    def __init__(self, settings: Settings) -> None:
        model_options: dict[str, Any] = {
            "model": settings.eval_judge_model or settings.openai_model,
            "api_key": settings.openai_api_key.get_secret_value(),
            "temperature": 0,
        }
        if settings.openai_base_url:
            model_options["base_url"] = settings.openai_base_url
        self._model = ChatOpenAI(**model_options)
        self._timeout_seconds = settings.eval_case_timeout_seconds

    async def judge(self, case: GoldenCase, execution: CaseExecution) -> dict[str, Any]:
        """评审单条 case；返回 scores 字典，失败记 judge_error 不抛异常。"""
        prompt = _JUDGE_USER_TEMPLATE.format(
            question=case.question,
            trap="是" if case.trap else "否",
            points="、".join(case.expected_points) or "（无，本题应拒答）",
            answer=execution.answer,
        )
        try:
            scores = await asyncio.wait_for(
                self._invoke_judge(prompt), timeout=self._timeout_seconds
            )
        except TimeoutError:
            logger.warning("eval_judge_timeout", extra={"case_id": case.id})
            return {"scores": None, "reason": "judge 调用超时", "judge_error": True}
        except Exception:
            logger.exception("eval_judge_failed", extra={"case_id": case.id})
            return {"scores": None, "reason": "judge 调用失败", "judge_error": True}
        return scores

    async def _invoke_judge(self, prompt: str) -> dict[str, Any]:
        """执行一次评审调用；解析失败带原始输出重试一次。"""
        messages = [SystemMessage(content=_JUDGE_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        response = await self._model.ainvoke(messages)
        raw_output = str(response.content)
        # 按团队日志规范：非流式外部接口调用详情完整落日志。
        logger.info(
            "eval_judge_invoked",
            extra={"prompt": prompt, "response": raw_output},
        )
        parsed = self._parse_scores(raw_output)
        if parsed is not None:
            return {"scores": parsed, "reason": parsed.get("reason", ""), "judge_error": False}

        retry_prompt = (
            f"{prompt}\n\n你上次的输出不是合法 JSON，原始输出为：\n{raw_output}\n请只输出 JSON。"
        )
        retry_messages = [
            SystemMessage(content=_JUDGE_SYSTEM_PROMPT),
            HumanMessage(content=retry_prompt),
        ]
        retry_response = await self._model.ainvoke(retry_messages)
        retry_output = str(retry_response.content)
        logger.info(
            "eval_judge_retry_invoked",
            extra={"response": retry_output},
        )
        parsed = self._parse_scores(retry_output)
        if parsed is not None:
            return {"scores": parsed, "reason": parsed.get("reason", ""), "judge_error": False}
        logger.error("eval_judge_output_invalid", extra={"case_id": "unknown"})
        return {"scores": None, "reason": "judge 输出非法 JSON", "judge_error": True}

    @staticmethod
    def _parse_scores(raw_output: str) -> dict[str, int | None] | None:
        """从模型输出中提取 JSON 并校验四维分数；不合法返回 None。"""
        match = re.search(r"\{.*\}", raw_output, re.DOTALL)
        if match is None:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        scores: dict[str, int | None] = {}
        for dimension in _DIMENSIONS:
            value = data.get(dimension)
            if value is None:
                scores[dimension] = None
            elif isinstance(value, int) and 1 <= value <= 5:
                scores[dimension] = value
            else:
                return None
        scores["reason"] = str(data.get("reason", ""))
        return scores
