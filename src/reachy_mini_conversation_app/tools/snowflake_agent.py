"""Snowflake Agent tool — delegates to the Cortex Agent SDK (Cortex Code) via ReachyBrain."""

import logging
from typing import Any, Dict

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class SnowflakeAgent(Tool):
    """Query Snowflake for data analysis via the Cortex Agent SDK (Cortex Code).

    Uses :class:`~reachy_mini_conversation_app.cortex_sdk_brain.ReachyBrain`
    which wraps ``CortexCodeSDKClient`` for multi-turn sessions.
    """

    name = "snowflake_agent"
    description = "Query the Snowflake agent for data analysis, SQL queries, or other Snowflake operations."
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The question or request to send to the Snowflake agent (e.g., 'What are the top 5 customers by revenue?')",
            },
        },
        "required": ["query"],
    }

    def __init__(self) -> None:
        """Initialize the Snowflake agent tool."""
        self._brain = None

    def _get_brain(self) -> Any:
        """Lazily import and return the ReachyBrain singleton."""
        if self._brain is not None:
            return self._brain
        try:
            from reachy_mini_conversation_app.cortex_sdk_brain import get_brain

            connection = getattr(config, "SNOWFLAKE_CONNECTION", None) or None
            self._brain = get_brain(connection=connection)
            return self._brain
        except ImportError as e:
            logger.error("cortex_sdk_brain not available: %s", e)
            raise

    def _notify_backend(self, text: str, query: str) -> None:
        """Post the robot's speech to the shared backend (best-effort)."""
        backend_url = getattr(config, "AGENT_BACKEND_URL", "") or ""
        if not backend_url:
            return
        try:
            import requests

            requests.post(
                f"{backend_url.rstrip('/')}/robot_says",
                json={"text": text, "query": query},
                timeout=5,
            )
        except Exception as e:
            logger.debug("Backend notification failed (non-fatal): %s", e)

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Send a query to Snowflake via the Cortex Agent SDK (Cortex Code)."""
        query_text = (kwargs.get("query") or "").strip()

        if not query_text:
            logger.warning("snowflake_agent: empty query")
            return {"error": "query must be a non-empty string"}

        logger.info("Tool call: snowflake_agent query=%s", query_text[:120])

        try:
            brain = self._get_brain()
            result = await brain.ask(query_text)
        except Exception as e:
            error_msg = f"Failed to query Snowflake agent: {e}"
            logger.error(error_msg)
            return {"error": error_msg}

        self._notify_backend(result.get("summary", "")[:300], query_text)
        logger.info(
            "Snowflake agent response: %s",
            result.get("summary", "")[:200],
        )
        return result
