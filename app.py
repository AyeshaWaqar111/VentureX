"""Start the Streamlit app and choose which page to show on each rerun."""

import json
import os
from uuid import UUID, uuid4

import streamlit as st
from pydantic import ValidationError

from venturex.config import model_names
from venturex.library import CORPUS
from venturex.report import pdf_report
from venturex.ui import (STYLE, activity, analyst, brand, heading, latest_attempt, live_activity,
                         monitor, report, review_panel, route_failures, saved_outputs, score_strip, step)
from venturex.workspace import Workspace

st.set_page_config(page_title="VentureX · Feasibility workspace", page_icon="◈", layout="wide")
st.html(STYLE)


@st.cache_resource(max_entries=1)
def workspace(implementation_id: int):
    """Share one Workspace and its background workers across Streamlit reruns."""
    # Streamlit hashes this argument even though the constructor takes no arguments.
    return Workspace()


# A reloaded class needs a fresh worker pool. SQLite keeps the same threads and checkpoints.
ws = workspace(id(Workspace))
# Session state remembers the current page and draft while Streamlit reruns the script.
# Workspace stores the actual assessment so it can be reopened after a restart.
ss = st.session_state


def go(page, tid=None):
    """Switch pages and put the selected assessment ID in the browser address."""
    ss.page, ss.tid = page, tid
    if tid:
        st.query_params["assessment"] = tid
    else:
        st.query_params.clear()
    st.rerun()


def new_draft(initial=None):
    """Open a blank form or prefill a new draft from a saved brief."""
    ss.draft = initial or {}
    ss.form_key = uuid4().hex
    go("brief")


# A saved link may point to a thread that no longer exists. Open the form in that case.
if "page" not in ss:
    saved = st.query_params.get("assessment")
    if saved and ws.thread(saved):
        ss.page = "report"
        ss.tid = saved
    else:
        ss.page = "brief"
        ss.tid = None

with st.sidebar:
    brand()
    if st.button("New assessment", type="primary", icon=":material/add:", width="stretch"):
        new_draft()
    recent = ws.threads()
    st.caption("WORKSPACE")
    for page, label, glyph in (("brief", "Venture brief", "edit_note"),
                               ("history", f"Reports  ·  {len(recent)}", "description"),
                               ("library", "Case library", "auto_stories")):
        with st.container(key="selected" if ss.page == page else "nav_" + page):
            if st.button(label, icon=f":material/{glyph}:", width="stretch"):
                go(page)
    st.caption("RECENT ASSESSMENTS")
    if not recent:
        st.caption("Your saved reports will appear here.")
    for row in recent[:6]:
        symbol = {"Complete": "task", "Review needed": "fact_check", "Partial": "pending"}.get(row["status"], "description")
        if st.button(row["title"], icon=f":material/{symbol}:", key="recent_" + row["id"],
                     width="stretch", help=f'{row["title"]} · {row["status"]}'):
            go("report", row["id"])
    with st.expander("Connections"):
        try:
            primary, fallback = model_names()
            st.text(f"Primary · {primary}\nFallback · {fallback}")
        except ValueError as exc:
            st.error(str(exc))
        st.caption("Credential presence")
        for label, env in (("OmniRoute", "OMNIROUTE_API_KEY"),
                           ("Groq", "GROQ_API_KEY"), ("OpenAI", "OPENAI_API_KEY"),
                           ("Tavily search", "TAVILY_API_KEY"), ("LangSmith tracing", "LANGSMITH_API_KEY")):
            st.text(f"{label} · {'Set' if os.getenv(env) else 'Missing'}")
        st.caption("Tracing switch · " + ("enabled" if os.getenv("LANGSMITH_TRACING", "").lower() == "true" else "disabled"))


def submit_brief(form_key):
    """Validate before the page renders so old widgets never overlap the live view."""
    def value(name):
        """Read a submitted widget using the unique key for this draft."""
        return ss[f"{form_key}_{name}"]

    labels = {"title": "Venture name", "idea": "Business idea", "features": "Core features",
              "customers": "Paying customer", "sector": "Sector", "assumptions": "Other assumptions",
              "price": "Subscription per customer", "accounts": "Paying customers",
              "fixed": "Fixed operating costs", "variable": "Variable cost per customer",
              "investment": "Starting capital"}
    brief = {}
    for name in labels:
        # The form calls this field "buyer". The stored brief calls it "customers".
        widget_name = "buyer" if name == "customers" else name
        brief[name] = value(widget_name)
    try:
        tid = ws.create(brief, review_required=value("review"))
    except ValidationError as exc:
        errors = []
        for issue in exc.errors(include_input=False):
            # A rule for the whole form can fail without naming an individual field.
            location = issue.get("loc")
            label = "Venture brief"
            if location:
                label = labels.get(location[0], label)
            errors.append(f"{label} · {issue['msg']}")
        ss.form_errors = errors
        return
    except ValueError as exc:
        ss.form_errors = [str(exc)]
        return
    if value("remember"):
        ws.save_assumptions(brief["assumptions"])
    ss.page, ss.tid = "report", tid
    st.query_params["assessment"] = tid


def brief_page():
    """Show the input form beside the five agents waiting for a new idea."""
    heading("Lahore, Pakistan  ·  B2B SaaS", "Evaluate a startup idea", badge="New assessment")
    left, right = st.columns([2.05, 1], gap="medium")
    with right:
        monitor()
    with left:
        analyst("Five specialists · Evidence-based assessment")
    d = ss.get("draft", {})
    form_key = ss.setdefault("form_key", uuid4().hex)
    # Explicit widget keys also reset prefilled revisions when starting a fresh draft.
    def key(name):
        """Give each field a name that belongs only to the current draft."""
        return f"{form_key}_{name}"
    with left, st.form("brief_" + form_key):
        step(1, "Venture brief", "Describe the software you’re building and the Lahore businesses that will pay for it.")
        st.text_input("Venture name", value=d.get("title", ""), max_chars=90, key=key("title"),
                              placeholder="Your working title")
        st.text_area("Business idea", value=d.get("idea", ""), max_chars=4000, height=110, key=key("idea"),
                            placeholder="What problem will the software solve, and who will pay for it?")
        cols = st.columns(2)
        sectors = ["Retail", "Wholesale", "Restaurants & food"]
        cols[0].selectbox("Sector", sectors, index=sectors.index(d.get("sector", "Retail")), key=key("sector"))
        cols[1].text_input("Paying customer", d.get("customers", ""), max_chars=900, key=key("buyer"),
                                  placeholder="e.g. Independent grocery stores")
        st.text_area("Core features", value=d.get("features", ""), height=70, max_chars=1000, key=key("features"))
        st.divider()
        step(2, "Unit economics", "Monthly amounts in PKR. Leave unknowns blank and use 0 for known zero costs.")
        a, b = st.columns(2)
        def amount(column, field, label):
            """Draw a PKR input where an empty field means the amount is unknown."""
            column.number_input(label, min_value=0.0, value=d.get(field), step=100.0,
                                       max_value=1_000_000_000_000.0, placeholder="Unknown", key=key(field))
        amount(a, "price", "Subscription per customer")
        b.number_input("Paying customers", min_value=0, max_value=100_000_000, value=d.get("accounts"),
                                  step=1, placeholder="Unknown", key=key("accounts"))
        amount(a, "fixed", "Fixed operating costs")
        amount(b, "variable", "Variable cost per customer")
        amount(a, "investment", "Starting capital")
        st.text_area("Other assumptions", d.get("assumptions", ws.default_assumptions()),
                                   max_chars=1200, key=key("assumptions"))
        step(3, "Research preferences")
        st.checkbox("Use these assumptions as the default for future briefs", key=key("remember"))
        st.checkbox("Review the idea profile before market research starts", value=True, key=key("review"))
        st.form_submit_button("Run assessment", type="primary", icon=":material/arrow_forward:", width="stretch",
                              on_click=submit_brief, args=(form_key,))
    for message in ss.pop("form_errors", []):
        left.error(message)


def library_page():
    """Search the same case records used by the historical agent."""
    records = json.loads(CORPUS.read_bytes())
    heading("Research sources  /  Pakistan", "Case library",
            f"{len(records)} documented businesses and operations. Each record carries a source and an evidence date.")
    term = st.text_input("Search cases", placeholder="Company, sector or feature")
    cols = st.columns(2)
    results = [r for r in records if term.casefold() in " ".join(r.values()).casefold()]
    if not results:
        st.info("No cases match this search.")
    for i, row in enumerate(results):
        with cols[i % 2], st.container(border=True):
            st.caption(row["category"].upper())
            st.subheader(row["name"])
            st.text(row["fact"])
            st.caption(f'{row["status"]} · {row["date_type"]} {row["evidence_date"]}')
            st.link_button("Read evidence ↗", row["url"])


def history_page():
    """List saved assessments by title and open the selected thread."""
    heading("Workspace  /  Saved research", "Assessment history")
    term = st.text_input("Find an assessment", placeholder="Search by venture name")
    rows = [r for r in ws.threads() if term.casefold() in r["title"].casefold()]
    if not rows:
        st.info("No matching assessments.")
    for r in rows:
        with st.container(border=True):
            name, time, btn = st.columns([3, 2, 1])
            name.subheader(r["title"])
            time.caption(r["status"] + " · " + r["updated"][:16].replace("T", " ") + " UTC")
            if btn.button("Open", key="open_" + r["id"]):
                go("report", r["id"])


def report_page():
    """Show live progress for an active job or load its saved checkpoint."""
    tid = ss.tid
    row = ws.thread(tid)
    heading("Assessment  ·  Lahore, Pakistan", row["title"], "Saved " + row["created"][:10], row["status"])
    if row["status"] in {"Running", "Queued"} and ws.busy(tid):
        # Only this panel refreshes while the background worker runs.
        @st.fragment(run_every=1)
        def live():
            """Refresh the progress panel every second until the worker finishes."""
            current = ws.thread(tid)
            if current["status"] not in {"Running", "Queued"} or not ws.busy(tid):
                st.rerun()
            request = json.loads(current["request"])
            events = latest_attempt(ws.events(tid))
            left, right = st.columns([2.05, 1], gap="medium")
            outputs = saved_outputs(events)
            with right:
                monitor(outputs, events, "Running" if request["action"] == "assess" else "Follow-up")
            with left:
                if request["action"] == "assess":
                    analyst("Working on your assessment · Live updates")
                    st.subheader("Live activity")
                    live_activity(events)
                    with st.expander("All tool calls and steps"):
                        activity(events)
                    return
                analyst("Answering your follow-up")
                st.text(request["question"])
                answer = ""
                current_events = [e for e in events if e["run_id"] == current["run_id"]]
                for e in current_events:
                    if e["event"] == "Reset text":
                        answer = ""
                    elif e["event"] == "Text":
                        answer += e["detail"]
                if answer:
                    st.markdown(answer)
                activity(current_events)
        # Return after the live view so a half-finished report never appears underneath it.
        live()
        return
    if row["status"] in {"Queued", "Running", "Interrupted"}:
        st.warning(row["error"] or "The previous worker stopped. Its checkpoint is available.")
        if st.button("Resume saved run"):
            ws.launch(tid)
            st.rerun()
    state = ws.snapshot(tid)
    if not state.get("brief"):
        return
    events = ws.events(tid)
    left, right = st.columns([2.05, 1], gap="medium")
    with right:
        monitor(state, events, row["status"])
    with left:
        saved_report(tid, row, state, events)


def saved_report(tid, row, state, events):
    """Handle profile review, retries, downloads and chat for a saved thread."""
    if row["status"] == "Review needed":
        review_panel(state)
        approve, revise, decline = st.columns(3)
        if approve.button("Approve and research", type="primary"):
            ws.launch(tid, approval=True)
            st.rerun()
        if revise.button("Revise brief"):
            new_draft(state["brief"])
        if decline.button("Stop research"):
            ws.launch(tid, approval=False)
            st.rerun()
        with st.expander("Activity log"):
            activity(latest_attempt(events))
        return
    profile_failed = bool(state.get("profile", {}).get("error"))
    if row["status"] == "Declined":
        st.info("Research stopped after profile review.")
    if row["status"] == "Outside scope":
        st.warning(state["profile"].get("scope_reason", "Outside the supported scope."))
    elif row["status"] == "Partial":
        if profile_failed:
            failures = route_failures(events, "idea")
            if len(failures) > 1:
                st.error("Idea analysis stopped before the scope check. The model routes failed.")
                for failure in failures:
                    st.text(failure)
            else:
                st.error("Idea analysis stopped before the scope check. " + state["profile"]["error"])
        elif state.get("market", {}).get("error"):
            st.warning("Market intelligence · " + state["market"]["error"])
            st.caption("Risk synthesis needs verified market evidence. The other saved results are available below.")
        elif state.get("risk", {}).get("error"):
            st.warning("Risk evaluation · " + state["risk"]["error"])
        else:
            st.warning("Partial assessment. Review the evidence gaps and incomplete sections below.")
        if st.button("Retry assessment", type="primary", icon=":material/refresh:",
                     help="Use the saved brief and current provider. Keep successful research and recalculate the decision."):
            try:
                ws.launch(tid, retry=True)
                st.rerun()
            except ValueError as exc:
                st.warning(str(exc))
    default_tab = "Assessment"
    if not profile_failed and json.loads(row["request"])["action"] == "ask":
        default_tab = "Follow-up"
    dossier, discussion, log = st.tabs(["Assessment", "Follow-up", "Activity log"], default=default_tab)
    with dossier, st.container(key="assessment_report"):
        actions = st.columns(2)
        actions[0].download_button("Download PDF", pdf_report(state, tid, row["created"]),
                                   file_name=f"venturex-{tid[:8]}.pdf", mime="application/pdf",
                                   icon=":material/download:", on_click="ignore")
        if actions[1].button("Revise brief", icon=":material/edit:"):
            new_draft(state["brief"])
        score_strip(state)
        report(state)
    with discussion:
        # Keep old chat visible but separate it from answers about the revised assessment.
        start = state.get("dialogue_start", 0)
        dialogue = state.get("dialogue", [])
        if start:
            with st.expander("Conversation before the latest assessment"):
                for pair in dialogue[:start]:
                    st.text(pair["question"])
                    st.markdown(pair["answer"])
        for pair in dialogue[start:]:
            with st.chat_message("user"):
                st.text(pair["question"])
            with st.chat_message("assistant"):
                st.markdown(pair["answer"])
        if profile_failed:
            st.info("Retry the assessment to generate a report before asking follow-up questions.")
        elif row["status"] in {"Complete", "Partial"}:
            with st.form("followup_" + tid, clear_on_submit=True):
                question = st.text_input("Ask about this assessment", max_chars=1500,
                                         placeholder="Which assumption should I validate first?")
                if st.form_submit_button("Ask analyst"):
                    try:
                        ws.launch(tid, question)
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
    with log:
        st.caption("LangSmith correlation · most recent run")
        st.code(f"thread_id = {tid}\nrun_id = {UUID(row['run_id'])}", language=None)
        show_previous = st.checkbox("Include previous attempts", value=False, key=f"all_events_{tid}")
        activity(events if show_previous else latest_attempt(events))


# Select the function for this page and call it once.
pages = {
    "brief": brief_page,
    "library": library_page,
    "history": history_page,
    "report": report_page,
}
current_page = pages[ss.page]
current_page()
