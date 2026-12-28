"""Regression for idle UI polls that must not count as foreground activity."""

import pytest

from src.interactive_gate import should_track_interactive_request


def test_email_unread_state_is_passive_like_urgency_state():
    assert should_track_interactive_request("/api/email/urgency-state") is False
    assert should_track_interactive_request("/api/email/unread-state") is False


def test_latest_run_poll_does_not_stop_the_run_it_reads():
    assert should_track_interactive_request("/api/codex/tasks/latest-run") is False
    assert should_track_interactive_request("/api/codex/tasks/pause", method="POST") is True


@pytest.mark.parametrize("path, method, tracked", [
    ("/api/notes", "GET", False),
    ("/api/notes", "POST", True),
    ("/api/notes/7", "PUT", True),
])
def test_reminder_poll_is_passive_and_note_edits_are_not(path, method, tracked):
    assert should_track_interactive_request(path, method=method) is tracked


def test_real_interactive_paths_still_tracked():
    assert should_track_interactive_request("/api/chat_stream") is True
    assert should_track_interactive_request("/api/email/messages") is True
    assert should_track_interactive_request("/api/tasks", method="POST") is True


def test_options_never_tracked():
    assert should_track_interactive_request("/api/email/unread-state", method="OPTIONS") is False
    assert should_track_interactive_request("/api/chat_stream", method="OPTIONS") is False


def test_foreground_gate_uses_shared_http_and_detached_stream_state(monkeypatch):
    from types import SimpleNamespace
    from routes import chat_routes
    from src import agent_runs, interactive_gate

    monkeypatch.setattr(agent_runs, "_RUNS", {})
    assert interactive_gate._has_active_chat_stream() is False
    monkeypatch.setitem(chat_routes._active_streams, "live-http", {"status": "streaming"})
    assert interactive_gate._has_active_chat_stream() is True
    chat_routes._active_streams.pop("live-http")
    agent_runs._RUNS["detached"] = SimpleNamespace(status="running")
    assert interactive_gate._has_active_chat_stream() is True
    agent_runs._RUNS["detached"].status = "done"
    assert interactive_gate._has_active_chat_stream() is False
