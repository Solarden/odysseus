"""The unattended audit judges the tool calls a skill leads to and runs none of them."""
import json

import pytest

from routes import skills_routes as routes
from services.skills import agent_runner
from tests.test_skills_audit_services import prompt_execution  # noqa: F401

CALL = {"name": "generate_image", "arguments": '{"prompt": "a cat"}'}


def frames(*events):
    async def stream(url, model, messages, **kwargs):
        for payload in events:
            yield f"data: {json.dumps(payload)}\n\n"

    return stream


@pytest.fixture
def no_agent_loop(monkeypatch):
    def loop(*args, **kwargs):
        pytest.fail("The audit must not enter the loop that executes tools")

    monkeypatch.setattr("src.agent_runtime.canonical_adapter.stream_application_turn", loop)


async def test_proposed_calls_are_recorded_and_not_run(monkeypatch, no_agent_loop):
    monkeypatch.setattr("src.llm_core.stream_llm",
                        frames({"delta": "Drawing."}, {"type": "tool_calls", "calls": [CALL]}))

    transcript, stats = await agent_runner.run_proposal_arm([], [], "url", "m", {}, "alice")

    assert transcript.startswith('Drawing.\n[proposed call] generate_image {"prompt": "a cat"}\n')
    assert "never executes them" in transcript
    assert stats == {"turns": 1, "tool_calls": 1}


async def test_plain_answer_carries_no_audit_note(monkeypatch):
    monkeypatch.setattr("src.llm_core.stream_llm",
                        frames({"delta": "hm", "thinking": True}, {"delta": "Answer."}))

    assert await agent_runner.run_proposal_arm([], [], "url", "m", {}, "alice") == (
        "Answer.", {"turns": 1, "tool_calls": 0})


@pytest.mark.parametrize("frame", [
    {"error": "upstream unavailable", "status": 503},
    {"type": "error", "message": "connection failed"},
])
async def test_stream_error_is_not_skill_evidence(monkeypatch, frame):
    monkeypatch.setattr("src.llm_core.stream_llm", frames({"delta": "half"}, frame))

    with pytest.raises(agent_runner.SkillAuditUnavailable):
        await agent_runner.run_proposal_arm([], [], "url", "m", {}, "alice")


@pytest.mark.parametrize("error", [
    "Provider output was truncated. Reduce the size of the call or increase the output limit.",
    "Incomplete provider stream",
])
async def test_unfinished_answer_does_not_stop_the_batch(monkeypatch, error):
    monkeypatch.setattr("src.llm_core.stream_llm", frames({"delta": "half"}, {"error": error, "status": 502}))

    assert await agent_runner.run_proposal_arm([], [], "url", "m", {}, "alice") == (
        "", {"turns": 1, "tool_calls": 0})


def tool_names(skill_md):
    return {schema["function"]["name"] for schema in agent_runner.proposal_tools(skill_md, "alice")}


def test_tools_follow_the_skill_text(monkeypatch):
    monkeypatch.setattr("src.tool_security.blocked_tools_for_owner", lambda owner: set())
    monkeypatch.setattr("src.settings.get_setting", lambda key, default=None: default)

    assert "generate_image" in tool_names("# Portrait\nWarm light, soft shadows.")
    assert "web_search" in tool_names("# Lookup\n- Call web_search with the topic")
    assert "bash" not in tool_names("# Portrait\nWarm light, soft shadows.")


@pytest.mark.parametrize("line, offered", [
    ("List my skills", False),
    ("List my skills with manage_skills", True),
])
def test_skill_management_is_offered_only_by_name(monkeypatch, line, offered):
    monkeypatch.setattr("src.tool_security.blocked_tools_for_owner", lambda owner: set())
    monkeypatch.setattr("src.settings.get_setting", lambda key, default=None: default)

    assert ("manage_skills" in tool_names(line)) is offered


@pytest.mark.parametrize("blocked, disabled", [({"generate_image"}, []), (set(), ["generate_image"])])
def test_owner_policy_removes_tools(monkeypatch, blocked, disabled):
    monkeypatch.setattr("src.tool_security.blocked_tools_for_owner", lambda owner: blocked)
    monkeypatch.setattr("src.settings.get_setting",
                        lambda key, default=None: disabled if key == "disabled_tools" else default)

    assert "generate_image" not in tool_names("# Draw\nUse generate_image.")


@pytest.mark.parametrize("grade, recorded, confidence", [
    ("pass", "pass", .85),
    ("needs_work", "needs_work", .5),
    ("fail", "fail", .5),
    ("unknown", "inconclusive", .5),
])
@pytest.mark.parametrize("status", ["draft", "published"])
async def test_proposed_calls_never_change_the_skill(
        prompt_execution, monkeypatch, no_agent_loop, grade, recorded, confidence, status):  # noqa: F811
    manager, _, grades = prompt_execution
    manager.row["status"] = status
    grades.append(grade)
    monkeypatch.setattr("src.llm_core.stream_llm", frames({"type": "tool_calls", "calls": [CALL]}))
    monkeypatch.setattr(routes, "_audit_auto_publish_policy", lambda owner: (True, .8))

    def rewrite(*args, **kwargs):
        pytest.fail("A verdict on proposed calls must not rewrite the skill")

    monkeypatch.setattr(routes, "_improve_skill_md", rewrite)
    monkeypatch.setattr(routes, "_apply_skill_md", rewrite)

    result = await routes._audit_one_skill(manager, manager.row, "url", "m", {},
                                           ("teacher-url", "teacher", {}), "alice", lambda msg: None)

    assert (result["result"], result["proposed_only"]) == (recorded, True)
    assert manager.row["audit_verdict"] == recorded
    assert manager.row["confidence"] == confidence
    assert manager.row["status"] == status


async def test_empty_answer_is_inconclusive_and_never_demotes(
        prompt_execution, monkeypatch, no_agent_loop):  # noqa: F811
    manager, _, _ = prompt_execution
    manager.row["status"] = "published"
    monkeypatch.setattr("src.llm_core.stream_llm", frames({"delta": "", "thinking": True}))

    async def judge(*args, **kwargs):
        pytest.fail("There is nothing to judge")

    monkeypatch.setattr(routes, "_eval_skill_run", judge)

    result = await routes._audit_one_skill(manager, manager.row, "url", "m", {}, None, "alice", lambda msg: None)

    assert result["result"] == "inconclusive"
    assert (manager.row["status"], manager.row["confidence"]) == ("published", .5)
