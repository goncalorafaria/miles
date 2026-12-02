"""Async LiteRegistry variant of the upstream TMax Harbor agent."""

import asyncio
import logging
import os
import uuid
from copy import deepcopy
from typing import Any

import litellm
from Vanillux2Agent.agent import (
    ABORT_EXCEPTIONS,
    LLM_OUTER_TIMEOUT_BUFFER_SECONDS,
    LLM_TIMEOUT_SECONDS,
    MAX_RETRIES,
    RETRY_BASE_DELAY,
    TOOL_SCHEMAS,
    Vanillux2Agent,
    _CommandResult,
    _format_error_message,
)

logger = logging.getLogger(__name__)


class GatewayAgent(Vanillux2Agent):
    def __init__(self, *args, direct_sglang_url: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if direct_sglang_url:
            self.api_base = direct_sglang_url
        self.chat_session_id = None if direct_sglang_url else f"tblite-{uuid.uuid4().hex}"

    async def _execute_bash(self, command, environment):
        if not command:
            return _CommandResult("", _format_error_message("'command' parameter is required."), 2, False)
        return await super()._execute_bash(command, environment)

    async def _query_with_retry(self, model: str, messages: list[dict[str, Any]]) -> Any:
        api_base = self.api_base or os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")
        tool_schemas = deepcopy(TOOL_SCHEMAS)
        if self.persistent_bash:
            tool_schemas[0]["function"]["description"] = "Execute a bash command in a persistent shell. Working directory and environment variables are preserved between calls."
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                llm_timeout = LLM_TIMEOUT_SECONDS
                completion_kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "tools": tool_schemas,
                    "max_tokens": self.max_tokens,
                    "api_base": api_base,
                    "timeout": llm_timeout,
                    "request_timeout": llm_timeout,
                    "num_retries": 0,
                }
                if self.chat_session_id is not None:
                    completion_kwargs["extra_headers"] = {"X-Session-ID": self.chat_session_id}
                if self.temperature is not None:
                    completion_kwargs["temperature"] = self.temperature
                if self.top_p is not None and not (model.startswith("anthropic/") and self.temperature is not None):
                    completion_kwargs["top_p"] = self.top_p
                if self.top_k is not None:
                    completion_kwargs.setdefault("extra_body", {})["top_k"] = self.top_k
                return await asyncio.wait_for(
                    litellm.acompletion(**completion_kwargs),
                    timeout=llm_timeout + LLM_OUTER_TIMEOUT_BUFFER_SECONDS,
                )
            except ABORT_EXCEPTIONS:
                raise
            except Exception as exc:
                if attempt == MAX_RETRIES:
                    logger.error("Max retries reached: %s: %s", type(exc).__name__, exc)
                    raise
                delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))
                logger.warning("Retry %s/%s after %s: %s (waiting %.0fs)", attempt, MAX_RETRIES, type(exc).__name__, exc, delay)
                await asyncio.sleep(delay)
