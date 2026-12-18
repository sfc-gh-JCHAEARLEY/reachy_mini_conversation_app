"""Reachy Brain — Cortex Agent SDK (Cortex Code) wrapper for Snowflake queries.

Replaces both the hand-rolled CortexAgentClient REST client and the MCPClient
with a single SDK-based implementation that supports multi-turn sessions,
custom in-process MCP tools, and subagents.

Uses the Cortex Code client from ``snowflake-cortex-agent-sdk`` (>= 1.0), which
supersedes the standalone ``cortex-code-agent-sdk`` package.
"""

import os
import asyncio
import logging
from typing import Any, Optional

from snowflake.cortex.agents.cortexcode import (
    TextBlock,
    ResultMessage,
    AssistantMessage,
    CortexCodeSDKClient,
    CortexCodeAgentOptions,
    PermissionResultAllow,
    PermissionResultDeny,
    tool,
    query,
    create_sdk_mcp_server,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# In-process MCP tools (visible to the SDK agent)
# ---------------------------------------------------------------------------

@tool("booth_status", "Get current Snowflake booth status and visitor count", {"booth_id": str})
async def booth_status_tool(args: dict[str, Any]) -> dict[str, Any]:
    """Return booth status info."""
    booth_id = args.get("booth_id", "main")
    return {
        "content": [
            {
                "type": "text",
                "text": f"Booth '{booth_id}' is active. Visitor data available via Snowflake queries.",
            }
        ]
    }


# Collect all custom tools into a single MCP server
_reachy_mcp_server = create_sdk_mcp_server(
    "reachy-tools",
    version="0.1.0",
    tools=[booth_status_tool],
)


# ---------------------------------------------------------------------------
# Tool restrictions (least privilege)
# ---------------------------------------------------------------------------

# Only SQL execution and the in-process booth tool may run. Everything else is
# removed from the model's context and, as a second layer, denied by the
# can_use_tool callback below.
ALLOWED_TOOLS = ["sql_execute"]
ALLOWED_TOOL_PREFIXES = ("mcp__reachy-tools__",)
DISALLOWED_TOOLS = [
    "Bash",
    "Write",
    "Edit",
    "MultiEdit",
    "NotebookEdit",
    "WebFetch",
    "WebSearch",
    "Task",
]


def _is_allowed_tool(name: str) -> bool:
    return name in ALLOWED_TOOLS or name.startswith(ALLOWED_TOOL_PREFIXES)


async def _can_use_tool(name: str, _input: dict[str, Any], _context: Any) -> Any:
    """Deny every tool outside the allowlist."""
    if _is_allowed_tool(name):
        return PermissionResultAllow()
    logger.warning("ReachyBrain: denied tool %s", name)
    return PermissionResultDeny(message=f"Tool {name} is not permitted at the booth.")


# ---------------------------------------------------------------------------
# Options builder
# ---------------------------------------------------------------------------

def _build_options(connection: str) -> CortexCodeAgentOptions:
    """Build SDK options wired to the given Snowflake connection name."""
    return CortexCodeAgentOptions(
        connection=connection,
        mode="cli",
        permission_mode="default",
        allowed_tools=list(ALLOWED_TOOLS),
        disallowed_tools=list(DISALLOWED_TOOLS),
        can_use_tool=_can_use_tool,
        max_turns=3,
        system_prompt=(
            "You are a concise data analyst. Answer questions using Snowflake SQL. "
            "Return a short plain-text summary (2-3 sentences max) suitable for a "
            "robot to read aloud, plus any SQL you ran and chart specs if relevant."
        ),
        mcp_servers={"reachy-tools": _reachy_mcp_server},
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class ReachyBrain:
    """Manages a long-lived SDK session for multi-turn Snowflake queries."""

    def __init__(self, connection: str) -> None:
        self._connection = connection
        self._options = _build_options(connection)
        self._client: Optional[CortexCodeSDKClient] = None
        self._lock = asyncio.Lock()

    async def _ensure_client(self) -> CortexCodeSDKClient:
        """Lazily create and connect the SDK client."""
        if self._client is not None:
            return self._client
        async with self._lock:
            if self._client is not None:
                return self._client
            client = CortexCodeSDKClient(options=self._options)
            await client.connect()
            self._client = client
            logger.info("ReachyBrain: SDK client connected (connection=%s)", self._connection)
            return self._client

    async def ask(self, question: str) -> dict[str, Any]:
        """Send a question and return a structured result dict.

        Returns:
            {
                "response": str,   # full text
                "summary": str,    # short version for TTS
                "charts": list,    # vega-lite chart specs
                "sql": list[str],  # SQL statements executed
            }
        """
        try:
            return await self._ask_session(question)
        except Exception as e:
            logger.warning("ReachyBrain session query failed (%s), trying one-shot", e)
            # Reset the broken client
            await self.close()
            return await self._ask_oneshot(question)

    # ------------------------------------------------------------------
    # Session-based (multi-turn)
    # ------------------------------------------------------------------

    async def _ask_session(self, question: str) -> dict[str, Any]:
        client = await self._ensure_client()
        await client.query(question)

        texts: list[str] = []
        charts: list[dict] = []
        sql_stmts: list[str] = []

        async for msg in client.receive_response():
            _collect(msg, texts, charts, sql_stmts)

        return _build_result(texts, charts, sql_stmts)

    # ------------------------------------------------------------------
    # One-shot fallback
    # ------------------------------------------------------------------

    async def _ask_oneshot(self, question: str) -> dict[str, Any]:
        texts: list[str] = []
        charts: list[dict] = []
        sql_stmts: list[str] = []

        try:
            async for msg in query(prompt=question, options=self._options):
                _collect(msg, texts, charts, sql_stmts)
        except Exception as e:
            logger.error("ReachyBrain one-shot query failed: %s", e)
            return {"response": f"Error querying Snowflake: {e}", "summary": "Sorry, I couldn't reach Snowflake.", "charts": [], "sql": []}

        return _build_result(texts, charts, sql_stmts)

    async def close(self) -> None:
        """Disconnect the SDK client."""
        if self._client is not None:
            try:
                await self._client.disconnect()
            except Exception:
                pass
            self._client = None
            logger.info("ReachyBrain: SDK client disconnected")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _collect(
    msg: Any,
    texts: list[str],
    charts: list[dict],
    sql_stmts: list[str],
) -> None:
    """Extract text, charts, and SQL from a single SDK message."""
    if isinstance(msg, AssistantMessage):
        for block in msg.content:
            if isinstance(block, TextBlock):
                texts.append(block.text)
    elif isinstance(msg, ResultMessage):
        # ResultMessage signals end-of-response; nothing to extract
        pass


def _build_result(
    texts: list[str],
    charts: list[dict],
    sql_stmts: list[str],
) -> dict[str, Any]:
    """Build the canonical result dict."""
    full = "".join(texts).strip()
    summary = full[:500]
    if len(full) > 500:
        last_period = summary.rfind(".")
        if last_period > 250:
            summary = summary[: last_period + 1]
        else:
            summary += "..."

    return {
        "response": full,
        "summary": summary,
        "charts": charts,
        "sql": sql_stmts,
    }


# ---------------------------------------------------------------------------
# Module-level singleton (lazy)
# ---------------------------------------------------------------------------

_brain: Optional[ReachyBrain] = None


def get_brain(connection: Optional[str] = None) -> ReachyBrain:
    """Get or create the module-level ReachyBrain singleton.

    Args:
        connection: Snowflake connection name from ~/.snowflake/connections.toml.
                    Falls back to SNOWFLAKE_CONNECTION env var.
    """
    global _brain
    if _brain is not None:
        return _brain

    if not connection:
        connection = os.getenv("SNOWFLAKE_CONNECTION", "")
    if not connection:
        raise RuntimeError(
            "SNOWFLAKE_CONNECTION is not set. Configure a least-privilege booth "
            "connection in ~/.snowflake/connections.toml; there is no default."
        )

    _brain = ReachyBrain(connection=connection)
    return _brain
