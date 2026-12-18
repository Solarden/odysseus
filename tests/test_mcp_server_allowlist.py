"""Per-user MCP server grants: a non-admin reaches only the servers an admin listed."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import core.auth
from src.tool_security import is_public_blocked_tool, mcp_servers_for_owner

GRANTED = "a1b2c3d4"


class _FakeAuth:
    grants = {"house": [GRANTED, "email", "builtin_browser", 7]}
    is_configured = True

    def get_user_created_stamp(self, owner):
        return 1.0 if owner in ("house", "root") else None

    def is_admin(self, owner):
        return owner == "root"

    def get_privileges(self, owner):
        return {"allowed_mcp_servers": self.grants.get(owner, [])}


class _BrokenAuth:
    def __init__(self):
        raise RuntimeError("auth store unreadable")


@pytest.fixture
def fake_auth(monkeypatch):
    monkeypatch.setattr(core.auth, "AuthManager", _FakeAuth)
    monkeypatch.setattr(core.auth, "_DEFAULT_AUTH_MANAGER", _FakeAuth())


@pytest.mark.parametrize(
    "tool, owner, blocked",
    [
        (f"mcp__{GRANTED}__turn_on", "house", False),
        ("mcp__deadbeef__turn_on", "house", True),
        ("mcp__email__send_email", "house", True),
        ("mcp__builtin_browser__browser_click", "house", True),
        ("bash", "house", True),
        ("send_email", "house", True),
        (f"mcp__{GRANTED}__turn_on", None, True),
        (f"mcp__{GRANTED}__turn_on", "stranger", True),
        ("web_search", "house", False),
    ],
)
def test_gate(fake_auth, tool, owner, blocked):
    assert is_public_blocked_tool(tool, owner) is blocked


def test_builtin_and_malformed_ids_are_never_granted(fake_auth):
    assert mcp_servers_for_owner("house") == {GRANTED}
    assert mcp_servers_for_owner("root") == set()


def test_unreadable_grants_fail_closed(monkeypatch):
    monkeypatch.setattr(core.auth, "AuthManager", _BrokenAuth)
    assert mcp_servers_for_owner("house") == set()
    assert is_public_blocked_tool(f"mcp__{GRANTED}__turn_on", "house") is True


def _manager(servers):
    from src.agent_runtime.remote_resources import configuration_incarnation, endpoint_identity
    from src.mcp_manager import McpManager

    manager = McpManager()
    for server in servers:
        session = SimpleNamespace(call_tool=AsyncMock(return_value=SimpleNamespace(
            content=[SimpleNamespace(text="ok")], isError=False)))
        url = f"https://{server}.test/mcp"
        manager._sessions[server] = session
        manager._tools[server] = [{"name": "turn_on"}]
        manager._resource_endpoints[server] = (endpoint_identity(url), configuration_incarnation(url))
        manager._register_resource_connection(server, session)

    return manager


@pytest.mark.parametrize(
    "owner, admin, granted",
    [
        ("house", False, {f"mcp__{GRANTED}__turn_on"}),
        ("root", True, {f"mcp__{GRANTED}__turn_on", "mcp__deadbeef__turn_on"}),
        ("stranger", False, set()),
    ],
)
def test_request_authority_admits_owner_mcp_tools(fake_auth, monkeypatch, owner, admin, granted):
    import src.tool_security as ts
    from src import agent_tools
    from src.agent_runtime.authority import create_request_authority

    monkeypatch.setattr(agent_tools, "get_mcp_manager", lambda: _manager([GRANTED, "deadbeef", "email"]))
    monkeypatch.setattr(ts, "owner_is_admin_or_single_user", lambda o: admin)

    authority = create_request_authority("turn on the lamp", owner=owner)

    offered = {g.tool for g in authority.grants} | authority.approvable
    assert {tool for tool in offered if tool.startswith("mcp__")} == granted


def test_granted_server_is_offered_and_approvable_for_non_admin(fake_auth, monkeypatch):
    import src.tool_execution as te
    import src.tool_security as ts
    from src import agent_tools
    from backend.agent.capabilities import approval_eligible, filter_schemas
    from src.agent_runtime.authority import ExactOperation, create_request_authority

    manager = _manager([GRANTED, "deadbeef"])
    monkeypatch.setattr(ts, "owner_is_admin_or_single_user", lambda owner: False)
    monkeypatch.setattr(te, "get_mcp_manager", lambda: manager)
    monkeypatch.setattr(agent_tools, "get_mcp_manager", lambda: manager)
    authority = create_request_authority("turn on the lamp", owner="house")
    names = [f"mcp__{GRANTED}__turn_on", "mcp__deadbeef__turn_on"]

    offered = filter_schemas([{"function": {"name": name}} for name in names], authority)
    eligible = [name for name in names if approval_eligible(authority, ExactOperation.normalize(name, "{}"))]

    assert [schema["function"]["name"] for schema in offered] == [f"mcp__{GRANTED}__turn_on"]
    assert eligible == [f"mcp__{GRANTED}__turn_on"]
