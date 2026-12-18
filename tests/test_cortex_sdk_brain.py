"""Least-privilege checks for the Cortex Code agent options."""

from pathlib import Path

import pytest

from reachy_mini_conversation_app import cortex_sdk_brain as brain_mod


def test_options_do_not_bypass_permissions():
    opts = brain_mod._build_options("booth")
    assert opts.permission_mode != "bypassPermissions"
    assert opts.allow_dangerously_skip_permissions is False


def test_options_restrict_tools():
    opts = brain_mod._build_options("booth")
    assert opts.allowed_tools == ["sql_execute"]
    for dangerous in ("Bash", "Write", "Edit", "WebFetch"):
        assert dangerous in opts.disallowed_tools
    assert opts.can_use_tool is brain_mod._can_use_tool


@pytest.mark.asyncio
async def test_can_use_tool_allows_sql_and_booth_tool():
    allowed = await brain_mod._can_use_tool("sql_execute", {}, None)
    assert allowed.behavior == "allow"
    booth = await brain_mod._can_use_tool("mcp__reachy-tools__booth_status", {}, None)
    assert booth.behavior == "allow"


@pytest.mark.asyncio
async def test_can_use_tool_denies_everything_else():
    for name in ("Bash", "Write", "Edit", "WebFetch", "unknown_tool"):
        result = await brain_mod._can_use_tool(name, {}, None)
        assert result.behavior == "deny"


def test_get_brain_fails_closed_without_connection(monkeypatch):
    monkeypatch.delenv("SNOWFLAKE_CONNECTION", raising=False)
    monkeypatch.setattr(brain_mod, "_brain", None)
    with pytest.raises(RuntimeError, match="SNOWFLAKE_CONNECTION"):
        brain_mod.get_brain(connection=None)


def test_booth_profile_excludes_snowflake_agent():
    profiles = Path(brain_mod.__file__).parent / "profiles"
    tools = (profiles / "snowflake_community" / "tools.txt").read_text().split()
    assert "snowflake_agent" not in tools
