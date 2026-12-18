"""Tests for the SnowflakeAgent tool (SDK-based)."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from reachy_mini_conversation_app.tools.snowflake_agent import SnowflakeAgent


@pytest.fixture
def agent():
    """Create a SnowflakeAgent instance."""
    return SnowflakeAgent()


@pytest.fixture
def mock_deps():
    """Create mock ToolDependencies."""
    return MagicMock()


# --- empty / missing query ---


@pytest.mark.asyncio
async def test_empty_query_returns_error(agent, mock_deps):
    """Empty query string returns an error."""
    result = await agent(mock_deps, query="")
    assert "error" in result
    assert "non-empty" in result["error"]


@pytest.mark.asyncio
async def test_whitespace_query_returns_error(agent, mock_deps):
    """Whitespace-only query returns an error."""
    result = await agent(mock_deps, query="   ")
    assert "error" in result


@pytest.mark.asyncio
async def test_missing_query_returns_error(agent, mock_deps):
    """No query kwarg returns an error."""
    result = await agent(mock_deps)
    assert "error" in result


# --- successful query via brain ---


@pytest.mark.asyncio
async def test_successful_query(agent, mock_deps):
    """Successful query returns response from brain.ask()."""
    mock_brain = AsyncMock()
    mock_brain.ask = AsyncMock(return_value={
        "response": "Top customers are A, B, C.",
        "summary": "Top customers are A, B, C.",
        "charts": [],
        "sql": ["SELECT * FROM customers LIMIT 5"],
    })
    agent._brain = mock_brain

    result = await agent(mock_deps, query="top 5 customers")
    assert result["response"] == "Top customers are A, B, C."
    assert result["sql"] == ["SELECT * FROM customers LIMIT 5"]
    mock_brain.ask.assert_awaited_once_with("top 5 customers")


# --- brain exception ---


@pytest.mark.asyncio
async def test_brain_exception_returns_error(agent, mock_deps):
    """Exception from brain.ask() is caught and returned as error."""
    mock_brain = AsyncMock()
    mock_brain.ask = AsyncMock(side_effect=Exception("SDK connection failed"))
    agent._brain = mock_brain

    result = await agent(mock_deps, query="test query")
    assert "error" in result
    assert "SDK connection failed" in result["error"]


# --- lazy initialization ---


@pytest.mark.asyncio
async def test_lazy_init_creates_brain(agent, mock_deps):
    """Brain is lazily initialized on first call."""
    assert agent._brain is None

    mock_brain = AsyncMock()
    mock_brain.ask = AsyncMock(return_value={
        "response": "ok",
        "summary": "ok",
        "charts": [],
        "sql": [],
    })

    with patch("reachy_mini_conversation_app.tools.snowflake_agent.config") as mock_config:
        mock_config.SNOWFLAKE_CONNECTION = "test-conn"
        mock_config.AGENT_BACKEND_URL = ""

        with patch(
            "reachy_mini_conversation_app.cortex_sdk_brain.get_brain",
            return_value=mock_brain,
        ):
            result = await agent(mock_deps, query="test")
            assert result["response"] == "ok"


@pytest.mark.asyncio
async def test_lazy_init_import_error(agent, mock_deps):
    """ImportError during lazy init returns error."""
    agent._brain = None

    with patch("reachy_mini_conversation_app.tools.snowflake_agent.config") as mock_config:
        mock_config.SNOWFLAKE_CONNECTION = "test-conn"
        mock_config.AGENT_BACKEND_URL = ""

        with patch.dict("sys.modules", {"reachy_mini_conversation_app.cortex_sdk_brain": None}):
            result = await agent(mock_deps, query="test")
            assert "error" in result


# --- tool spec ---


def test_tool_spec(agent):
    """Tool spec has correct structure."""
    spec = agent.spec()
    assert spec["type"] == "function"
    assert spec["name"] == "snowflake_agent"
    assert "query" in spec["parameters"]["properties"]
    assert "query" in spec["parameters"]["required"]
