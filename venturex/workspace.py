"""Single-user workspace. Each thread has one writer and durable graph checkpoints."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time
from uuid import UUID, uuid4

from filelock import FileLock, Timeout
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .config import DATA_DIR
from .guardrails import clean_brief, public_error, scrub
from .models import Brief
from .workflow import build_graph


def now():
    """Return a UTC timestamp that can be stored and sorted as text in SQLite."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Workspace:
    """Connect Streamlit to background jobs, SQLite history and the LangGraph workflow."""
    def __init__(self, directory: Path = DATA_DIR):
        """Start a small worker pool and create missing tables without clearing saved work."""
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        # Background workers let Streamlit refresh while the model or a tool is busy.
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="venturex")
        with self.connection() as db:
            # WAL lets the UI read saved events while a worker is adding new ones.
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS threads(
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, created TEXT, updated TEXT,
                    status TEXT, request TEXT, run_id TEXT, error TEXT);
                CREATE TABLE IF NOT EXISTS preferences(key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS events(
                    id INTEGER PRIMARY KEY, thread_id TEXT, run_id TEXT, at TEXT,
                    agent TEXT, event TEXT, detail TEXT);
                CREATE INDEX IF NOT EXISTS events_thread ON events(thread_id, id);
            """)

    @contextmanager
    def connection(self):
        """Open workspace.db for one operation, commit on success and close the connection."""
        db = sqlite3.connect(self.directory / "workspace.db", timeout=20)
        with closing(db), db:
            db.row_factory = sqlite3.Row
            yield db

    @contextmanager
    def graph(self):
        """Build the workflow with a SQLite saver that persists state between runs."""
        with SqliteSaver.from_conn_string(str(self.directory / "checkpoints.db")) as saver:
            yield build_graph(saver)

    def default_assumptions(self):
        """Read the optional assumptions used to prefill a new brief."""
        with self.connection() as db:
            row = db.execute("SELECT value FROM preferences WHERE key='assumptions'").fetchone()
            return row[0] if row else ""

    def save_assumptions(self, value):
        """Save the user’s chosen defaults after masking sensitive details."""
        with self.connection() as db:
            db.execute("INSERT OR REPLACE INTO preferences VALUES('assumptions', ?)", (scrub(value[:1200]),))

    def threads(self):
        """Return the short list of assessments for the sidebar and history page, newest first."""
        with self.connection() as db:
            return [dict(row) for row in db.execute("SELECT id,title,updated,status FROM threads ORDER BY updated DESC,rowid DESC")]

    def thread(self, tid):
        """Load one assessment record by ID, or return None if it does not exist."""
        with self.connection() as db:
            row = db.execute("SELECT * FROM threads WHERE id=?", (tid,)).fetchone()
            return dict(row) if row else None

    def events(self, tid, run_id=None):
        """Read progress in arrival order for one thread, optionally limited to one run."""
        with self.connection() as db:
            rows = db.execute("SELECT * FROM events WHERE thread_id=? AND (? IS NULL OR run_id=?) ORDER BY id",
                              (tid, run_id, run_id))
            return [dict(row) for row in rows]

    def event(self, tid, rid, entry):
        """Save one progress message with its thread, run, agent and timestamp."""
        with self.connection() as db:
            db.execute("INSERT INTO events(thread_id,run_id,at,agent,event,detail) VALUES(?,?,?,?,?,?)",
                       (tid, rid, now(), entry["agent"], entry["event"], entry["detail"]))

    def snapshot(self, tid):
        """Read the latest saved graph state without calling any agents."""
        with self.graph() as graph:
            return graph.get_state({"configurable": {"thread_id": tid}}).values

    def _lock(self, tid):
        """Create a lock shared by all workers that might write to this assessment."""
        return FileLock(self.directory / f"{tid}.lock", timeout=0, thread_local=False)

    def busy(self, tid):
        """Check whether a worker holds this thread’s lock without waiting for it."""
        try:
            with self._lock(tid):
                return False
        except Timeout:
            return True

    def create(self, brief, review_required=False):
        """Validate the brief, queue a new assessment and return its permanent thread ID."""
        brief = clean_brief(Brief.model_validate(brief))
        # tid identifies the assessment. rid identifies one execution within that assessment.
        tid = uuid4().hex
        rid = uuid4().hex
        payload = {"brief": brief, "action": "assess", "dialogue": [], "request_id": rid,
                   "review_required": review_required}
        with self.connection() as db:
            db.execute("INSERT INTO threads VALUES(?,?,?,?,?,?,?,?)",
                       (tid, brief["title"], now(), now(), "Queued", json.dumps(payload), rid, ""))
        self.launch(tid)
        return tid

    def launch(self, tid, question=None, *, approval=None, retry=False):
        """Choose the next action and submit it to a background worker.

        A thread keeps its history across runs. A retry, approval or question gets
        a new run ID so its progress can be distinguished in the activity log.
        """
        if not self.thread(tid):
            raise ValueError("Unknown assessment.")
        lock = self._lock(tid)
        try:
            lock.acquire()
        except Timeout:
            raise ValueError("This thread already has an active run.") from None
        try:
            row = self.thread(tid)
            # A retry starts a new attempt in the same thread. The graph can reuse successful sections.
            if retry:
                if row["status"] != "Partial":
                    raise ValueError("Retry is available for partial assessments.")
                state = self.snapshot(tid)
                rid = uuid4().hex
                payload = {"action": "assess", "brief": state["brief"], "request_id": rid,
                           "review_required": state.get("review_required", False),
                           "retry": True, "dialogue_start": len(state.get("dialogue", []))}
            # False is a real response to the review. None means no review decision was sent.
            elif approval is not None:
                if row["status"] != "Review needed":
                    raise ValueError("This profile is no longer waiting for review.")
                rid = uuid4().hex
                payload = {**json.loads(row["request"]), "approval": approval}
            elif question is None:
                if row["status"] not in {"Queued", "Running", "Interrupted"}:
                    raise ValueError("This assessment is already saved.")
                payload, rid = json.loads(row["request"]), row["run_id"]
            else:
                question = scrub(question.strip())
                if not question or len(question) > 1500:
                    raise ValueError("Enter a question of 1 to 1500 characters.")
                if row["status"] not in {"Complete", "Partial"}:
                    raise ValueError("Finish the assessment before asking a follow-up.")
                if not self.snapshot(tid).get("profile", {}).get("in_scope"):
                    raise ValueError("Retry the assessment first. The idea profile is unavailable.")
                rid = uuid4().hex
                payload = {"action": "ask", "question": question, "request_id": rid}
            with self.connection() as db:
                db.execute("UPDATE threads SET status='Running',request=?,run_id=?,error='',updated=? WHERE id=?",
                           (json.dumps(payload), rid, now(), tid))
            # The worker takes responsibility for releasing the lock once the job starts.
            self.pool.submit(self._run, tid, rid, payload, lock)
        except BaseException:
            lock.release()
            raise

    def _save_outputs(self, tid, rid, updates):
        """Record each agent’s output and status as soon as its graph node returns."""
        for node, changes in updates.items():
            if not node.endswith("_agent"):
                continue
            agent = node.removesuffix("_agent")
            field = "profile" if agent == "idea" else agent
            value = changes[field]
            self.event(tid, rid, {
                "agent": agent,
                "event": "Output",
                "detail": json.dumps(value, ensure_ascii=False),
            })
            status = "Incomplete" if value.get("error") else "Completed"
            self.event(tid, rid, {
                "agent": agent,
                "event": status,
                "detail": value.get("error", "Output received"),
            })

    def _stream(self, graph, inputs, config, tid, rid):
        """Save finished agent results and live progress messages as the graph runs."""
        pending_text = ""
        last_flush = time.monotonic()
        # Updates contain completed node results. Custom events carry progress and chat text.
        for mode, entry in graph.stream(inputs, config, stream_mode=["updates", "custom"]):
            if mode == "updates":
                self._save_outputs(tid, rid, entry)
                continue
            # Group small text chunks so a streamed answer does not write once per token.
            if entry["event"] == "Text":
                pending_text += entry["detail"]
                if time.monotonic() - last_flush < .2:
                    continue
                entry = entry.copy()
                entry["detail"] = pending_text
                pending_text = ""
                last_flush = time.monotonic()
            elif entry["event"] == "Reset text":
                pending_text = ""
            self.event(tid, rid, entry)
        if pending_text:
            self.event(tid, rid, {"agent": "follow_up", "event": "Text", "detail": pending_text})

    def _run(self, tid, rid, payload, lock):
        """Start or resume a checkpoint, then save the final status and release the lock."""
        status, error = "Interrupted", ""
        config = {
            "run_id": UUID(rid),
            "configurable": {"thread_id": tid},
            "run_name": "VentureX / " + payload["action"],
            "tags": ["venturex", payload["action"]],
            "metadata": {"thread_id": tid, "assessment_run": rid},
        }
        try:
            with self.graph() as graph:
                snapshot = graph.get_state(config)
                # A restart can happen after the graph finishes but before the status is saved.
                # Compare request IDs to avoid running an already completed request again.
                same_request = snapshot.values.get("request_id") == payload["request_id"]
                if not same_request or snapshot.next:
                    if payload.get("retry") and not same_request:
                        self.event(tid, rid, {"agent": "orchestrator", "event": "Retry assessment",
                                              "detail": "Reusing the saved brief and successful research"})
                    if same_request:
                        detail = "Resuming checkpoint"
                        inputs = None  # Continue the pending steps without submitting the brief again.
                    else:
                        detail = "Opening workflow"
                        inputs = payload
                    self.event(tid, rid, {"agent": "orchestrator", "event": "Started", "detail": detail})
                    if snapshot.interrupts and "approval" in payload:
                        # LangGraph passes this value back to interrupt() in review_profile().
                        inputs = Command(resume=payload["approval"])
                        detail = "Profile approved" if payload["approval"] else "Research declined"
                        self.event(tid, rid, {"agent": "orchestrator", "event": "Review", "detail": detail})
                    self._stream(graph, inputs, config, tid, rid)
                snapshot = graph.get_state(config)
                if snapshot.interrupts:
                    status = "Review needed"
                    self.event(tid, rid, {"agent": "orchestrator", "event": "Paused",
                                          "detail": "Waiting for profile review"})
                else:
                    status = assessment_status(snapshot.values)
        except Exception as exc:
            error = public_error(exc)
        finally:
            try:
                with self.connection() as db:
                    # Only update this run’s row if its ID is still current.
                    db.execute("UPDATE threads SET updated=?,status=?,error=? WHERE id=? AND run_id=?",
                               (now(), status, error, tid, rid))
            finally:
                lock.release()


def assessment_status(state):
    """Determine whether the saved state is complete, partial, declined or outside scope."""
    profile = state.get("profile", {})
    if state.get("approved") is False:
        return "Declined"
    if not profile or profile.get("error"):
        return "Partial"
    if not profile.get("in_scope"):
        return "Outside scope"
    for key in ("market", "historical", "financial", "risk"):
        if not state.get(key) or state[key].get("error"):
            return "Partial"
    if state["risk"].get("scorecard", {}).get("overall") is None:
        return "Partial"
    return "Complete"
