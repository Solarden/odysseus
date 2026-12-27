"""The scheduled summary pass catches up on mail that arrived while it was not running."""
import asyncio
import sqlite3
from datetime import datetime, timedelta

import pytest

from tests.helpers.account_lifecycle import install_account_lifecycle


class _Mailbox:
    """INBOX of (uid, arrival time) with the SEARCH SINCE and FETCH the pass uses."""

    def __init__(self, arrivals):
        self.arrivals = dict(enumerate(arrivals, start=1))
        self.full_fetches = []

    def select(self, _folder, readonly=True):
        return "OK", []

    def uid(self, command, *args):
        if command == "SEARCH":
            since = datetime.min if args[1] == "ALL" else datetime.strptime(args[1], "(SINCE %d-%b-%Y)")
            return "OK", [b" ".join(b"%d" % uid for uid, at in self.arrivals.items() if at >= since)]

        assert command == "FETCH"
        response = []
        for uid in map(int, args[0].split(b",")):
            headers = f"Message-ID: <{uid}@example.com>\r\n"
            if args[1] == "(RFC822)":
                self.full_fetches.append(uid)
                headers += f"From: Sender <sender@example.com>\r\nSubject: Mail {uid}\r\n"
                body = "Please read this message, it is long enough to summarize. " * 4
            else:
                body = ""
            response += [(b"%d (UID %d BODY[] {1}" % (uid, uid), f"{headers}\r\n{body}".encode()), b")"]
        return "OK", response

    def logout(self):
        return None


@pytest.fixture
def summary_task(tmp_path, monkeypatch):
    """Run the scheduled action for alice against a stubbed mailbox and model."""
    import core.database as cdb
    import routes.email.email_helpers as email_helpers
    import routes.email.email_pollers as email_pollers
    from src.builtin_actions import action_summarize_emails

    env = install_account_lifecycle(tmp_path, monkeypatch, mailboxes={"acct-alice": "alice"})
    db_path = tmp_path / "scheduled_emails.db"
    monkeypatch.setattr(email_helpers, "SCHEDULED_DB", db_path)
    monkeypatch.setattr(email_pollers, "SCHEDULED_DB", db_path)
    email_helpers._init_scheduled_db()

    summarized = []

    async def fake_summary(**kwargs):
        summarized.append(int(kwargs["subject"].removeprefix("Mail ")))
        return "- Summary"

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    monkeypatch.setattr(email_pollers, "_load_settings", dict)
    monkeypatch.setattr(email_pollers, "_get_email_config", lambda *_a, **_kw: {"from_address": "alice@example.com"})
    monkeypatch.setattr(email_pollers, "resolve_task_candidates", lambda **_kw: [("http://llm", "model", {})])
    monkeypatch.setattr(email_pollers, "_generate_scheduled_email_summary", fake_summary)

    with env.factory() as db:
        db.add(cdb.ScheduledTask(
            id="task", name="Email (Summary)", owner="alice", task_type="action", action="summarize_emails",
        ))
        db.commit()

    class Task:
        def __init__(self):
            self.summarized = summarized

        def use_mailbox(self, mailbox):
            monkeypatch.setattr(email_pollers, "_imap_connect", lambda *_a, **_kw: mailbox)

        def record_run(self, started_at, status="success", error=None):
            with env.factory() as db:
                db.add(cdb.TaskRun(
                    id=started_at.isoformat(), task_id="task", started_at=started_at, status=status, error=error,
                ))
                db.commit()

        async def run(self):
            """One scheduled run; returns the uids it summarized and its digest."""
            before = len(summarized)
            result, success = await action_summarize_emails(owner="alice")
            assert success, result
            self.record_run(datetime.utcnow())
            return summarized[before:], result

        def stored(self):
            with sqlite3.connect(db_path) as conn:
                return conn.execute("SELECT COUNT(*) FROM email_summaries").fetchone()[0]

    return Task()


@pytest.mark.asyncio
async def test_mail_from_a_gap_is_summarized_once_and_the_digest_names_the_gap(summary_task):
    now = datetime.utcnow()
    summary_task.use_mailbox(_Mailbox([now - timedelta(days=4), now]))
    last_run = now - timedelta(days=5)
    summary_task.record_run(last_run)
    summary_task.record_run(now - timedelta(days=2), status="error", error="No model configured")
    summary_task.record_run(now - timedelta(hours=1), status="skipped", error="Task no longer active (status=paused)")

    first, digest = await summary_task.run()
    second, next_digest = await summary_task.run()

    assert first == [2, 1]
    assert digest.splitlines()[0].startswith(f"No email summary run since {last_run:%Y-%m-%d %H:%M} UTC")
    assert second == []
    assert not next_digest.startswith("No email summary run")
    assert summary_task.stored() == 2


@pytest.mark.asyncio
async def test_backlog_past_the_newest_30_drains_over_several_runs(summary_task):
    now = datetime.utcnow()
    count = 42
    mailbox = _Mailbox([now - timedelta(days=5) + timedelta(hours=2 * i) for i in range(count)])
    summary_task.use_mailbox(mailbox)
    summary_task.record_run(now - timedelta(days=5))

    runs = [(await summary_task.run())[0] for _ in range(9)]

    assert [len(run) for run in runs] == [5] * 8 + [2]
    assert runs[0] == [42, 41, 40, 39, 38]
    assert runs[6] == [1, 2, 3, 4, 5]
    assert sorted(summary_task.summarized) == list(range(1, count + 1))

    mailbox.full_fetches.clear()
    assert (await summary_task.run())[0] == []
    assert len(mailbox.full_fetches) == 30
