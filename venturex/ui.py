"""VentureX workspace, live specialist updates and the evidence dashboard."""
import json
from base64 import b64encode
from html import escape
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from .narrative import reader_state
from .report import (pkr, report_sections, market_groups, finance_stats, additional_finance,
                     financial_outlook, missing_inputs)

STYLE = "<style>" + Path(__file__).with_name("style.css").read_text(encoding="utf-8") + "</style>"

# These SVG paths are the shapes used by icon(). Each name selects one drawing.
ICONS = {
    "spark": "M10 4l2 6 6 2-6 2-2 6-2-6-6-2 6-2z M18 2v6m-3-3h6m-2 11v5m-2.5-2.5h5",
    "idea": "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0 M12 11v2",
    "market": "M15 20v-2a4 4 0 0 0-4-4H7a4 4 0 0 0-4 4v2 M12.5 7.5a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0 M16 4q6 3.5 0 7m1 3q4 1 4 6",
    "historical": "M12 6Q6 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14",
    "financial": "M3 20h18M6 16v-5m6 5V4m6 12V8",
    "risk": "M3 18l7-7 4 4 7-9m-7 0h7v7",
    "clock": "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 7v5l3 2",
    "check": "M4 12l5 5L20 6",
    "alert": "M12 4l10 16H2zM12 10v4m0 3h.1",
    "link": "M6 18L18 6M7 6h11v11",
    "file": "M5 3h10l4 4v14H5z M9 12h6m-6 4h5M14 3v5h5",
}
COLORS = {"idea": "#7754f6", "market": "#ed931b", "historical": "#0ca97d",
          "financial": "#417ff6", "risk": "#ec5374"}


def icon(name, size=18, color="currentColor"):
    """Build a small inline icon from one of the SVG paths above."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" '
           f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="{ICONS[name]}"/></svg>')
    mask = b64encode(svg.encode()).decode("ascii")
    return (f'<span class="glyph" aria-hidden="true" style="width:{size}px;height:{size}px;color:{color};'
            f'mask:url(data:image/svg+xml;base64,{mask}) center/contain no-repeat"></span>')


def brand():
    """Draw the VentureX name and logo at the top of the sidebar."""
    st.html(f'<div class="vx row wordmark"><div class="tile brand">{icon("spark", 25)}</div>'
            '<div><b>AI VentureX</b><small>Startup intelligence</small></div></div>')


def heading(kicker, title, subtitle="", badge=""):
    """Render the page title with an optional subtitle and status badge."""
    tag = f'<span class="pill">{icon("file", 15)}{escape(badge)}</span>' if badge else ""
    st.html(f'<div class="vx row between mast"><div class="grow"><div class="overline">{escape(kicker)}</div>'
            f'<h1>{escape(title)}</h1><div class="sub">{escape(subtitle)}</div></div>{tag}</div>')


def analyst(description):
    """Show the analyst banner and describe what is happening now."""
    st.html(f'<div class="vx row analyst"><span class="tile brand">{icon("spark", 21)}</span>'
            f'<div><b>Venture Analyst</b><small>{escape(description)}</small></div></div>')


def step(number, label, description=""):
    """Label a numbered part of the venture brief form."""
    note = f'<div class="lead">{escape(description)}</div>' if description else ""
    st.html(f'<div class="vx"><div class="row"><span class="step">{number:02}</span>'
            f'<b class="step-title">{escape(label)}</b></div>{note}</div>')


# Use the same agent keys as workflow.py. Each entry has a display name and a live message.
AGENTS = {
    "idea": ("Idea analysis", "Check the buyer, product and scope"),
    "market": ("Market intelligence", "Find customer needs and competing products"),
    "historical": ("Historical intelligence", "Compare relevant Pakistani businesses"),
    "financial": ("Financial analysis", "Calculate unit economics and scenarios"),
    "risk": ("Risk evaluation", "Combine evidence and assess feasibility"),
}


def output_summary(agent, value):
    """Turn an agent’s saved result into a short line for the live feed."""
    if value.get("error"):
        return value["error"]
    if agent == "idea":
        return value["summary"] if value["in_scope"] else value["scope_reason"]
    if agent == "market":
        findings = value["findings"]
        sources = {item["source_id"] for item in findings}
        return f"{len(findings)} findings across {len(sources)} cited sources"
    if agent == "historical":
        return ", ".join(row["name"] for row in value["comparisons"])
    if agent == "financial":
        base = value["base"]
        return f"Monthly revenue {pkr(base['revenue'])} · Profit {pkr(base['profit'])}"
    card = value["scorecard"]
    if card["overall"] is None:
        return card["classification"]
    return f"{card['overall']:g}/100 · {card['classification']}"


def latest_attempt(events):
    """Keep events from the most recent assessment retry onward."""
    for index in range(len(events) - 1, -1, -1):
        if events[index]["event"] == "Retry assessment":
            return events[index:]
    return events


def route_failures(events, agent):
    """Show the final failed model attempts, excluding errors recovered earlier."""
    failures = []
    route = "Model"
    for step in latest_attempt(events):
        if step["agent"] != agent:
            continue
        if step["event"] in {"Started", "Tool call", "Token usage"}:
            failures.clear()
        elif step["event"] == "Model call":
            route = step["detail"]
        elif step["event"] == "Model error":
            failures.append(f"{route} · {step['detail']}")
    return list(dict.fromkeys(failures))


def saved_outputs(events):
    """Rebuild the right panel from agent results that have arrived so far."""
    outputs = {}
    for event in latest_attempt(events):
        agent = event["agent"]
        if agent not in AGENTS:
            continue
        key = "profile" if agent == "idea" else agent
        # An agent running again may replace its earlier result. Hide the old one until it returns.
        if event["event"] == "Started":
            outputs.pop(key, None)
        if event["event"] == "Output":
            outputs[key] = json.loads(event["detail"])
    return outputs


def agent_statuses(state, events, status):
    """Choose a progress label for each agent from its output, events and run status."""
    rows = []
    for name, (label, _) in AGENTS.items():
        output = state.get("profile" if name == "idea" else name)
        steps = [e for e in events if e["agent"] == name]
        if output:
            phase = "Incomplete" if output.get("error") else "Completed"
            if output.get("blocked"):
                phase = "Blocked"
        elif status in {"Declined", "Outside scope"}:
            phase = "Skipped"
        elif state.get("profile", {}).get("error"):
            phase = "Blocked"
        elif status == "Interrupted":
            phase = "Paused"
        elif status == "Review needed":
            phase = "Awaiting approval"
        elif steps and status in {"Running", "Queued"}:
            phase = "Running"
        else:
            if name == "idea":
                phase = "Waiting for idea"
            elif not status:
                phase = "Ready"
            else:
                phase = "Waiting"
        rows.append((name, label, phase))
    return rows


def score_risk(score):
    """Display the same score-based band in both dashboard badges."""
    if score is None:
        return "Uncertain"
    if score <= 50:
        return "High"
    return "Moderate" if score < 70 else "Low"


def pulse(state, status):
    """Build the feasibility ring and the three score bars for the right panel."""
    card = state.get("risk", {}).get("scorecard", {})
    score = card.get("overall")
    value = "—" if score is None else f"{score:g}"
    title = card.get("classification") or {
        "Running": "Assessing your idea", "Queued": "Assessment queued",
        "Review needed": "Review your profile", "Outside scope": "Outside scope",
        "Declined": "Research stopped", "Partial": "Pending evidence", "Interrupted": "Run paused",
    }.get(status, "Awaiting your idea")
    tone = ""
    if score is not None:
        tone = "good"
    elif status in {"Partial", "Interrupted"}:
        tone = "warn"
    if score is not None:
        note = f'<b>{score_risk(score)} risk</b><small>Based on the feasibility score</small>'
    elif not status:
        note = "<small>Your score will appear here once the agents finish their assessment.</small>"
    elif status == "Review needed":
        note = "<small>Approve the profile to start the three research agents.</small>"
    elif status in {"Outside scope", "Declined"}:
        note = "<small>The assessment ended before scoring.</small>"
    else:
        note = "<small>Scoring requires market, competitor and financial evidence.</small>"
    bars = ""
    for (label, points), color in zip(card.get("dimensions", {}).items(), ("#7356ec", "#ed931b", "#417ff6")):
        text = "Pending" if points is None else f"{points}/100"
        bars += (f'<div class="dimension"><div class="row between"><span>{escape(label)}</span><b>{text}</b></div>'
                 f'<div class="meter"><i style="--tone:{color};width:{points or 0}%"></i></div></div>')
    return (f'<div class="panel"><div class="row between"><div class="overline">Feasibility pulse</div>'
            f'<span class="pill {tone}">{escape(status or "Not started")}</span></div>'
            f'<div class="pulse-title">{escape(title)}</div><div class="row">'
            f'<div class="ring" style="--angle:{score or 0}%"><div><b>{value}</b><small>/ 100</small></div></div>'
            f'<div class="grow">{note}</div></div>{bars}</div>')


def monitor(state=None, events=(), status=""):
    """Show the score, the five agent statuses and early findings beside the main page."""
    state = state or {}
    rows = agent_statuses(state, latest_attempt(events), status)
    done = sum(phase == "Completed" for _, _, phase in rows)
    count = f"{done} of 5 done" if status else "Standing by"
    body, segments = "", ""
    for name, label, phase in rows:
        color = COLORS[name]
        flag, tint = {"Completed": ("check", "#069c71"), "Incomplete": ("alert", "#d16528"),
                      "Running": ("spark", color), "Blocked": ("alert", "#d16528")}.get(phase, ("clock", "#adb0c6"))
        motion = "breathe" if phase == "Running" else ""
        body += (f'<div class="row agent {phase.lower()}" style="--tone:{color};--wash:{color}15">'
                 f'<span class="tile">{icon(name)}</span><div class="grow"><b>{label}</b>'
                 f'<small>{phase}</small></div><span class="{motion}">{icon(flag, 16, tint)}</span></div>')
        opacity = 1 if not status or phase in {"Running", "Completed"} else .2
        segments += f'<i style="background:{color};opacity:{opacity}"></i>'
    signals = []
    f = state.get("financial", {})
    if f.get("base", {}).get("profit") is not None:
        signals.append(("Monthly operating profit", pkr(f["base"]["profit"])))
    market = state.get("market", {})
    if market.get("findings"):
        refs = {item["source_id"] for item in market["findings"]}
        signals.append(("Market evidence", f'{len(market["findings"])} findings · {len(refs)} cited sources'))
    cases = state.get("historical", {}).get("comparisons", [])
    if cases:
        signals.append(("Historical matches", ", ".join(case["name"] for case in cases)))
    if not signals and state.get("profile", {}).get("buyer"):
        signals.append(("Target buyer", state["profile"]["buyer"]))
    content = "".join(f'<div class="signal"><strong>{label}</strong>{escape(value)}</div>' for label, value in signals)
    if not content:
        content = '<div class="signal">Market and financial insights will appear as evidence arrives.</div>'
    with st.container(key="monitor"):
        st.html(f'<div class="vx monitor">{pulse(state, status)}<div class="panel"><div class="row between">'
                f'<div class="panel-title">{icon("spark")} Agent activity</div><small>{count}</small></div>'
                f'{body}<div class="segments">{segments}</div></div>'
                f'<div class="panel"><div class="panel-title">{icon("risk")} {"Key" if status == "Complete" else "Early"} signals</div>'
                f'{content}</div><div class="foot">{icon("check", 15)}'
                'Market 35% · Differentiation 25% · Financial feasibility 40%</div></div>')


def live_activity(events):
    """Render public execution events. Never display model reasoning or raw tool payloads."""
    events = latest_attempt(events)
    labels = {name: pair[0] for name, pair in AGENTS.items()}
    labels.update(orchestrator="Workflow", follow_up="Venture Analyst")
    waiting, lines = set(), []
    for e in events:
        name, kind, detail = e["agent"], e["event"], e["detail"]
        if name in AGENTS and kind == "Started":
            waiting.add(name)
            detail = AGENTS[name][1]
        if kind in {"Incomplete", "Completed"}:
            waiting.discard(name)
        if kind == "Output":
            detail = output_summary(name, json.loads(detail))
            kind = "Result"
        if kind in {"Text", "Reset text", "Token usage", "Completed"}:
            continue
        lines.append(f'<div class="trace"><time>{escape(e["at"][11:19])}</time>'
                     f'<b>{escape(labels.get(name, name))}</b> · {escape(kind)}<span>{escape(detail)}</span></div>')
    phase = "Preparing assessment"
    if "idea" in waiting:
        phase = "Checking scope and buyer"
    elif "risk" in waiting:
        phase = "Weighing evidence and risks"
    elif waiting:
        phase = "Researching in parallel" if len(waiting) > 1 else labels[next(iter(waiting))]
    elif events:
        phase = "Updating the assessment"
    # Keep the live feed short. The activity log still holds the full history.
    body = "".join(lines[-7:])
    st.html(f'<div class="vx panel"><div class="row stream-head"><span class="breathe">{icon("spark", 21)}</span>'
            f'<span class="thinking">{phase} …</span></div><div class="stream-body">{body}</div></div>')


def activity(events):
    """Show the detailed progress log newest first, excluding answer chunks and raw results."""
    events = [e for e in events if e["event"] not in {"Text", "Reset text", "Output"}]
    if not events:
        st.caption("Activity appears when the workflow starts.")
        return
    rows = "".join(f'<div class="feedrow"><time>{escape(e["at"][11:19])}</time>'
                   f'<b>{escape(e["agent"].replace("_"," ").title())}</b>'
                   f'<span>{escape(e["event"])} · {escape(e["detail"])}</span></div>' for e in reversed(events))
    st.caption("Most recent first · UTC")
    st.html('<div class="feed">' + rows + '</div>')


def render_entries(group):
    """Render a shared report section as labeled text, lists and source links."""
    rows = ""
    for entry in group.entries:
        rows += point_list(entry.label, entry.items) if entry.items else field(entry.label, entry.text)
        if entry.url:
            rows += (f'<a target="_blank" rel="noopener noreferrer" href="{escape(entry.url)}">'
                     f'Open source {icon("link", 14)}</a><div class="line"></div>')
    st.html(f'<div class="vx">{rows}</div>')


def point_list(label, items):
    """Put related points under a single heading and escape the text for HTML."""
    if not items:
        return ""
    bullets = "".join(f"<li>{escape(str(item))}</li>" for item in items)
    return f'<div class="point-list"><b class="field">{escape(label)}</b><ul>{bullets}</ul></div>'


def field(label, text):
    """Build one labeled text field and omit missing values."""
    if text is None or text == "":
        return ""
    return f'<div class="entry"><b class="field">{escape(label)}</b>{escape(str(text))}</div>'


def stats(values):
    """Display label and value pairs in a compact grid."""
    cells = "".join(f'<div><small>{escape(label)}</small><span class="stat">{escape(value)}</span></div>'
                    for label, value in values)
    st.html(f'<div class="vx statgrid">{cells}</div>')


def checklist(items):
    """Number the supplied points in their original order, starting at one."""
    rows = "".join(f'<div class="row"><span class="number">{number}</span><div>{escape(text)}</div></div>'
                   for number, text in enumerate(items, 1))
    return f'<div class="checklist">{rows}</div>'


def decision_brief(risk, sources):
    """Show the recommendation, actions, strengths, weaknesses and supporting sources."""
    card = risk["scorecard"]
    level = score_risk(card.get("overall"))
    badge = f'<span class="pill" title="Based on the feasibility score">{level} risk</span>'
    summary = risk.get("summary") or risk.get("error") or "The assessment needs more evidence."
    st.html(f'<div class="vx"><div class="decision"><div class="row between">'
            f'<span class="overline">Feasibility outlook</span>{badge}</div>'
            f'<h2>{escape(card["classification"])}</h2><p>{escape(summary)}</p></div></div>')
    if risk.get("financial_alerts"):
        st.html(f'<div class="vx panel">{point_list("Financial warnings", risk["financial_alerts"])}</div>')
    if risk.get("next_steps"):
        st.html(f'<div class="vx panel"><div class="panel-title">{icon("check")} Recommended next steps</div>'
                f'<div class="line">{checklist(risk["next_steps"])}</div></div>')
    with st.expander("Decision brief", expanded=True):
        parts = ""
        for key, title in (("strengths", "Strengths"), ("weaknesses", "Weaknesses")):
            values = risk.get(key, [])
            if values:
                parts += f'<div class="panel"><b>{title}</b><div class="line">{checklist(values)}</div></div>'
        if parts:
            st.html(f'<div class="vx grid">{parts}</div>')
        reasons = "".join(field(title, risk.get(key)) for key, title in (
            ("risk_reason", "Risk assessment"), ("market_rationale", "Market feasibility · 35%"),
            ("differentiation_rationale", "Differentiation · 25%")))
        if sources:
            links = "".join(f'<li><a href="{escape(url)}" target="_blank" rel="noopener noreferrer">'
                            f'{escape(title)} {icon("link", 14)}</a><small>{escape(domain)}</small></li>'
                            for domain, title, url in sources)
            reasons += f'<div class="point-list"><b class="field">Sources behind the scores</b><ul>{links}</ul></div>'
        reasons += point_list("Key risks", risk.get("important_risks", []))
        reasons += point_list("Evidence gaps", risk.get("limitations", []))
        if reasons:
            st.html(f'<div class="vx">{reasons}</div>')
        st.caption("The financial rubric contributes 40%. Scores of 70 or more are feasible, 50 to under 70 are conditionally feasible, and below 50 are not feasible. All three dimensions need evidence.")


def citation(item, source):
    """Pair a market quote with its source link and evidence type."""
    label = source["id"]
    if source.get("retrieved"):
        label += " · " + source["retrieved"]
    label += " · " + source["title"]
    evidence_type = "Search + page" if source.get("page_read") else "Search"
    return (f'<div class="quote">“{escape(item["excerpt"])}”</div><small>{evidence_type}</small>'
            f'<a target="_blank" rel="noopener noreferrer" href="{escape(source["url"])}">'
            f'{escape(label)} {icon("link", 14)}</a>')


def competitors_panel(market):
    """Group competitor findings by product and show their supporting quotes."""
    groups, _ = market_groups(market)
    st.subheader("Competitor landscape")
    if not groups:
        st.info("No competitor comparison passed the evidence checks. Competitor pricing and differentiation remain unverified.")
        return
    cards = ""
    for group in groups:
        first, source = group[0]
        name = first.get("competitor_name")
        label = "Competitor" if name else "Competitor source"
        content = "".join(f'<div class="line">{escape(item["finding"])}{citation(item, ref)}</div>'
                          for item, ref in group)
        cards += (f'<div class="panel"><div class="overline">{label}</div>'
                  f'<div class="panel-title">{escape(name or source["title"])}</div>{content}</div>')
    st.html(f'<div class="vx">{cards}</div>')


def market_panel(market):
    """Show other market findings, research limitations and any unreviewed sources."""
    _, signals = market_groups(market)
    with st.expander("Market intelligence", expanded=bool(signals)):
        rows = "".join(f'<div class="case"><span class="pill">{escape(item["kind"])}</span>'
                       f'<div class="lead">{escape(item["finding"])}</div>{citation(item, source)}</div>'
                       for item, source in signals)
        if rows:
            st.html(f'<div class="vx">{rows}</div>')
        if market.get("error"):
            st.info(market["error"])
            for i, source in enumerate(market.get("sources", [])):
                st.link_button("Unreviewed · " + source["title"], source["url"], key=f"unreviewed_{i}")
        for note in market.get("limitations", []):
            st.caption(note)


def finance_panel(finance, group):
    """Show the monthly figures, scenario comparison, missing inputs and financial risks."""
    with st.expander("Financial analysis", expanded=True):
        if finance.get("base"):
            st.html(f'<div class="vx">{field("What the figures mean", financial_outlook(finance))}</div>')
            stats(finance_stats(finance))
            for label, text in additional_finance(finance):
                st.html(f'<div class="vx">{field(label, text)}</div>')
            rows = finance["scenarios"]
            if rows and all(row["profit"] is not None for row in rows):
                fig = go.Figure()
                for key, label, colour in (("revenue", "Revenue", "#7154e8"), ("expenses", "Costs", "#c7bef5"),
                                            ("profit", "Operating profit", "#13a882")):
                    fig.add_bar(name=label, x=[r["scenario"] for r in rows], y=[r[key] for r in rows],
                                marker_color=["#e45d78" if r[key] < 0 else colour for r in rows],
                                hovertemplate=label + " · PKR %{y:,.2f}<extra></extra>")
                fig.update_layout(height=280, margin=dict(t=8, b=0, l=0, r=0), barmode="group", bargap=.28,
                                  legend=dict(orientation="h", y=1.05), yaxis_title="PKR / month",
                                  plot_bgcolor="white", paper_bgcolor="white", font_color="#626681")
                st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
            table_rows = []
            for row in rows:
                customer_count = row["customers"]
                table_rows.append({
                    "Scenario": row["scenario"],
                    "Customers": str(customer_count) if customer_count is not None else "—",
                    "Revenue": pkr(row["revenue"]),
                    "Costs": pkr(row["expenses"]),
                    "Profit": pkr(row["profit"]),
                })
            st.table(table_rows)
            notes = point_list("Assumptions to validate", finance.get("assumptions_to_validate", []))
            notes += point_list("Financial risks", finance.get("risks", []))
            notes += point_list("Missing inputs", missing_inputs(finance))
            if notes:
                st.html(f'<div class="vx">{notes}</div>')
            st.caption("Financial score · 25 points each for positive contribution, revenue, base profit and downside profit. Only customer count varies by scenario.")
            if finance.get("error"):
                st.info(finance["error"])
        else:
            render_entries(group)


def review_panel(state):
    """Show the proposed interpretation and submitted figures before the approval step."""
    brief = state["brief"]
    profile = reader_state(state)["profile"]
    analyst("Waiting for your approval")
    st.subheader("Verify the assessment")
    st.caption("Review the interpretation and the monthly PKR figures. Research starts after approval.")
    fields = field("Submitted idea", brief["idea"]) + "".join(field(label, profile.get(key)) for key, label in (
        ("summary", "Product"), ("buyer", "Paying customer"),
        ("category", "Category"), ("value_proposition", "Value proposition"), ("revenue_model", "Revenue model")))
    fields += point_list("Product features", profile.get("features", []))
    fields += point_list("Assumptions to validate", profile.get("assumptions", []))
    fields += point_list("Questions to resolve", profile.get("missing", []))
    st.html(f'<div class="vx panel">{fields}</div>')
    stats(input_stats(brief))
    if brief.get("assumptions"):
        st.text(brief["assumptions"])


def input_stats(brief):
    """Format the original PKR inputs and customer count for display."""
    return [("Subscription / month", pkr(brief["price"])),
            ("Paying customers", str(brief["accounts"]) if brief["accounts"] is not None else "Unavailable"),
            ("Fixed costs / month", pkr(brief["fixed"])), ("Variable cost / customer", pkr(brief["variable"])),
            ("Starting capital", pkr(brief["investment"])), ("Sector", brief["sector"])]


def report(state):
    """Assemble the saved assessment in the order the reader sees on screen."""
    state = reader_state(state)
    groups = {group.title: group for group in report_sections(state)}
    risk = state.get("risk", {})
    if risk.get("scorecard"):
        decision_brief(risk, state["reading_sources"])
    elif risk.get("error"):
        st.info(risk["error"])
    market = state.get("market")
    if market:
        competitors_panel(market)
        market_panel(market)
    if "Historical comparisons" in groups:
        with st.expander("Historical comparisons", expanded=False):
            render_entries(groups["Historical comparisons"])
    if "financial" in state or state.get("profile", {}).get("error"):
        finance_panel(state.get("financial", {}), groups["Financial analysis"])
    if "Idea profile" in groups and state.get("profile"):
        with st.expander("Idea profile", expanded=not risk):
            render_entries(groups["Idea profile"])
            stats(input_stats(state["brief"]))


def score_strip(state):
    """Display feasibility, number of cited sources and historical matches."""
    card = state.get("risk", {}).get("scorecard")
    if card:
        cols = st.columns(3)
        score = card["overall"]
        score_text = "Pending evidence" if score is None else f"{score:g} / 100"
        findings = state.get("market", {}).get("findings", [])
        source_ids = {finding["source_id"] for finding in findings}
        comparisons = state.get("historical", {}).get("comparisons", [])
        cols[0].metric("Feasibility", score_text)
        cols[1].metric("Cited sources", len(source_ids))
        cols[2].metric("Historical matches", len(comparisons))
