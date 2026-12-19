"""One presentation model for the on-screen dossier and the PDF."""
from dataclasses import dataclass, field
from io import BytesIO
from xml.sax.saxutils import escape, quoteattr

from .models import Brief
from .finance import calculate
from .narrative import lower_initial, reader_state, sentence

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.pagesizes import A4
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, KeepTogether, Table, TableStyle, CondPageBreak


@dataclass
class Entry:
    """One labeled paragraph or list with an optional link to its source."""
    label: str
    text: str
    url: str = ""
    items: tuple[str, ...] = ()


@dataclass
class Section:
    """A named group of report entries shared by the dashboard, PDF and evaluation."""
    title: str
    entries: list[Entry] = field(default_factory=list)

    def points(self, label, items, url=""):
        """Store one list under a single heading and keep a text copy for the evaluator."""
        items = tuple(item for item in items if item)
        if items:
            self.entries.append(Entry(label, "\n".join(f"- {item}" for item in items), url=url, items=items))

    def add(self, label, value, url=""):
        """Append nonempty values as individual entries, keeping numeric zeros."""
        if isinstance(value, list):
            for item in value:
                self.add(label, item, url)
        elif value is not None and value != "":
            self.entries.append(Entry(label, str(value), url))


def pkr(value):
    """Format a rupee amount or label a missing value as unavailable."""
    return "Unavailable" if value is None else f"PKR {value:,.2f}"


def market_groups(market):
    """Group verified comparisons by product, falling back to source for older reports."""
    sources = {s["id"]: s for s in market.get("sources", [])}
    competitors, signals = {}, []
    for finding in market.get("findings", []):
        source = sources.get(finding["source_id"])
        if not source:
            continue
        pair = (finding, source)
        if finding["kind"] == "Competitor":
            name = finding.get("competitor_name")
            group = ("product", name.casefold()) if name else ("source", source["id"])
            competitors.setdefault(group, []).append(pair)
        else:
            signals.append(pair)
    return list(competitors.values()), signals


def finance_stats(finance):
    """Prepare the financial highlights shown on the dashboard and in the PDF."""
    base = finance.get("base", {})
    revenue, profit = base.get("revenue"), base.get("profit")
    margin = f"{profit / revenue:.1%}" if revenue and profit is not None else "Unavailable"
    threshold = finance.get("break_even_customers")
    runway = finance.get("runway_months")
    if runway is not None:
        runway_text = f"{runway:g} months"
    elif profit is not None and profit >= 0:
        runway_text = "No operating loss"
    else:
        runway_text = "Unavailable"
    return [
        ("Monthly revenue", pkr(revenue)), ("Monthly profit", pkr(profit)),
        ("Monthly expenses", pkr(base.get("expenses"))), ("Operating margin", margin),
        ("Annualised revenue", pkr(base.get("annual_revenue"))),
        ("Contribution per customer", pkr(finance.get("contribution"))),
        ("Break-even customers", f"{threshold:,}" if threshold is not None else "Unavailable"),
        ("Cash runway", runway_text),
    ]


def additional_finance(f):
    """Yield payback and extra scenarios only when the calculator supplied them."""
    if "payback_months" in f:
        months = f["payback_months"]
        yield "Simple payback", f"{months:g} months at constant base profit" if months is not None else "Unavailable"
    for row in f.get("volume_stress", []):
        if row["profit"] is not None:
            yield row["scenario"], f'{row["customers"]} customers · Monthly profit {pkr(row["profit"])}'
    estimate = f.get("zero_variable_cost_sensitivity")
    if estimate:
        months = estimate["payback_months"]
        duration = f"{months:g} months" if months is not None else "unavailable"
        yield "Sensitivity only · missing variable cost provisionally set to zero", (
            f'Monthly expenses {pkr(estimate["expenses"])} · Profit {pkr(estimate["profit"])} · '
            f'Break-even customers {estimate["break_even_customers"] if estimate["break_even_customers"] is not None else "unavailable"} · '
            f'Payback {duration}. Excluded from scoring.')


INPUT_NAMES = {"price": "monthly subscription price", "accounts": "expected paying customer count",
               "variable": "variable cost per customer", "fixed": "monthly fixed costs",
               "investment": "starting capital"}


def missing_inputs(finance):
    """Turn missing field names into requests the founder can act on."""
    return [f"Enter the {INPUT_NAMES.get(key, key)} to complete this part of the forecast."
            for key in finance.get("missing", [])]


def financial_outlook(finance):
    """Explain the monthly result and how far the business is from breaking even."""
    base = finance.get("base", {})
    count, profit = base.get("customers"), base.get("profit")
    threshold = finance.get("break_even_customers")
    if count is None or profit is None:
        return "The available figures support only a partial forecast. Unknown amounts remain excluded from the base case."
    if profit > 0:
        outcome = "an operating profit of " + pkr(profit)
    elif profit < 0:
        outcome = "an operating loss of " + pkr(-profit)
    else:
        outcome = "no operating profit or loss"
    noun = "customer" if count == 1 else "customers"
    text = f"At {count:,} paying {noun}, the business projects {outcome} per month."
    if threshold is not None:
        gap = count - threshold
        noun = "customer" if abs(gap) == 1 else "customers"
        if gap > 0:
            text += f" The forecast is {gap:,} {noun} above the break-even point of {threshold:,}, assuming prices and costs stay constant."
        elif gap < 0:
            text += f" It needs {abs(gap):,} additional paying {noun} to cover monthly operating costs."
        else:
            text += " This is the minimum customer count needed to cover monthly operating costs."
    elif finance.get("contribution") is not None and finance["contribution"] <= 0:
        text += " Each sale contributes nothing toward fixed costs or increases the loss. Revisit pricing and unit costs before expanding."
    return text


def sections(state):
    """Convert a raw checkpoint into readable report sections."""
    return report_sections(reader_state(state))


def report_sections(state):
    """Arrange the prepared state into sections, keeping partial results and limitations."""
    brief = state["brief"]
    profile = state.get("profile", {})
    decision = state.get("risk", {})
    result = Section("Decision brief")
    card = decision.get("scorecard", {})
    if card:
        result.add("Classification", card["classification"])
        result.add("Overall score", card["overall"] if card["overall"] is not None else "Withheld until all three dimensions have evidence")
        for key, value in card["dimensions"].items():
            result.add(key, "Insufficient evidence" if value is None else f"{value}/100")
    result.add("Risk level", decision.get("risk_level"))
    result.add("Risk assessment", decision.get("risk_reason"))
    result.points("Financial warnings", decision.get("financial_alerts", []))
    result.add("Summary", decision.get("summary"))
    result.add("Market rationale", decision.get("market_rationale"))
    result.add("Differentiation rationale", decision.get("differentiation_rationale"))
    for key, label in (("strengths", "Strengths"), ("weaknesses", "Weaknesses"),
                       ("important_risks", "Key risks"), ("next_steps", "Recommended next steps"),
                       ("limitations", "Evidence gaps")):
        result.points(label, decision.get(key, []))
    result.add("Incomplete", decision.get("error"))
    for index, (publisher, title, url) in enumerate(state["reading_sources"]):
        result.add("Sources behind the scores" if index == 0 else "", f"{publisher} · {title}", url)
    if card:
        result.add("Scoring method", "Market 35%, differentiation 25%, financial feasibility 40%. Scores of 70 or more are feasible, 50 to under 70 conditionally feasible, and below 50 not feasible. These are project rubric scores. Historical status carries no numerical weight.")

    idea = Section("Idea profile")
    for key, label in (("idea", "Submitted idea"), ("customers", "Target customers"), ("sector", "Sector"),
                       ("features", "Proposed features"), ("assumptions", "Other assumptions")):
        idea.add(label, brief[key])
    for key, label in (("summary", "Product overview"), ("scope_reason", "Why this idea fits the scope" if profile.get("in_scope") else "Scope decision"),
                       ("category", "Product category"), ("buyer", "Who pays"),
                       ("value_proposition", "Customer benefit"), ("revenue_model", "How the business earns revenue")):
        idea.add(label, profile.get(key))
    idea.points("Product features", profile.get("features", []))
    idea.points("Assumptions to validate", profile.get("assumptions", []))
    idea.points("Questions to resolve", profile.get("missing", []))
    idea.add("Incomplete", profile.get("error"))

    market = Section("Market intelligence")
    m = state.get("market", {})
    rivals = Section("Competitor landscape")
    competitors, signals = market_groups(m)
    sources = {s["id"]: s for s in m.get("sources", [])}
    for group in competitors:
        for item, source in group:
            rivals.add(item.get("competitor_name") or source["title"], item["finding"])
            rivals.add(source["id"], f'“{item["excerpt"]}” — {source["title"]}', source["url"])
    if m and not competitors:
        rivals.add("Evidence gap", "No competitor comparison passed the evidence checks.")
    for item, source in signals:
        market.add(item["kind"], item["finding"])
        evidence_type = "Search result and page" if source.get("page_read") else "Search result"
        market.add("Evidence", evidence_type + (" · " + source["retrieved"] if source.get("retrieved") else ""))
        market.add(source["id"], f'“{item["excerpt"]}” — {source["title"]}', source["url"])
    if m.get("error"):
        for source in sources.values():
            market.add("Unreviewed search result", source["title"], source["url"])
    market.add("Limitation", m.get("limitations"))
    market.add("Incomplete", m.get("error"))

    history = Section("Historical comparisons")
    h = state.get("historical", {})
    for row in h.get("comparisons", []):
        details = f'The {lower_initial(row["category"])} case lists {row["name"]} as {lower_initial(row["status"])}'
        if row.get("business_model") and row.get("buyers"):
            overview = f'The business offers {lower_initial(row["business_model"])} for {lower_initial(row["buyers"])}.'
        else:
            overview = ""
        history.points(row["name"], [
            f'{details} ({lower_initial(row["date_type"])} {row["evidence_date"]}).', overview,
            sentence(row["fact"]), row["similarity"], row["difference"], row["lesson"],
        ], url=row["url"])
    for record in h.get("retrieved", []):
        history.add("Unreviewed case", record["name"], record["url"])
    history.points("Limitations", h.get("limitations", []))
    history.add("Incomplete", h.get("error"))

    finance = Section("Financial analysis")
    for key, label in (("price", "Monthly subscription"), ("fixed", "Monthly fixed costs"),
                       ("variable", "Monthly variable cost per customer"), ("investment", "Starting capital")):
        finance.add(label, pkr(brief[key]))
    finance.add("Expected paying customers", brief["accounts"] if brief["accounts"] is not None else "Unavailable")
    f = state.get("financial", {})
    # A failed profile can still show local arithmetic, clearly marked as awaiting review.
    if profile.get("error") and "base" not in f:
        f = calculate(Brief.model_validate(brief))
        finance.add("Calculation status", "Calculated locally from the brief. Specialist review is pending.")
    if "base" in f:
        finance.add("What the figures mean", financial_outlook(f))
        for key, label in (("revenue", "Monthly recurring revenue"), ("annual_revenue", "Annualised revenue"),
                           ("expenses", "Monthly expenses"), ("profit", "Monthly operating profit")):
            finance.add(label, pkr(f["base"][key]))
        finance.add("Contribution per customer", pkr(f["contribution"]))
        finance.add("Break-even customers", f["break_even_customers"] if f["break_even_customers"] is not None else "Unavailable")
        if f["runway_months"] is not None:
            finance.add("Starting capital at base monthly loss", f'{f["runway_months"]} months')
        for row in f["scenarios"]:
            count = row["customers"] if row["customers"] is not None else "unknown"
            finance.add(row["scenario"], f'{count} customers · Revenue {pkr(row["revenue"])} · Expenses {pkr(row["expenses"])} · Profit {pkr(row["profit"])}')
        for label, text in additional_finance(f):
            finance.add(label, text)
        finance.add("Financial rubric", "25 points each for positive per-customer contribution, recurring revenue, base profit and downside profit. Scenarios vary paying customers while holding prices and unit costs constant.")
        finance.points("Missing inputs", missing_inputs(f))
    finance.points("Assumptions to validate", f.get("assumptions_to_validate", []))
    finance.points("Financial risks", f.get("risks", []))
    finance.add("Incomplete", f.get("error"))
    return [s for s in (result, rivals, market, finance, history, idea) if s.entries]


def pdf_report(state, thread_id, created):
    """Build the PDF in memory and return its bytes to the Streamlit download button."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=22*mm, rightMargin=22*mm,
                            topMargin=23*mm, bottomMargin=22*mm, title=state["brief"]["title"],
                            author="VentureX")
    ink = colors.HexColor("#202042")
    accent = colors.HexColor("#6146CE")
    muted = colors.HexColor("#656786")
    tint = colors.HexColor("#F3F1FC")
    width = doc.width - 12

    def style(name, font, size, lead, color=ink, **kwargs):
        """Create a reusable font and spacing style for PDF paragraphs."""
        return ParagraphStyle(name, fontName=font, fontSize=size, leading=lead, textColor=color,
                              alignment=TA_LEFT, **kwargs)

    title = style("Title", "Helvetica-Bold", 26, 31, spaceAfter=6)
    heading = style("Heading", "Helvetica-Bold", 16, 20, spaceBefore=16, spaceAfter=8, keepWithNext=True)
    label = style("Label", "Helvetica-Bold", 9, 12, accent, spaceBefore=4, keepWithNext=True)
    body = style("Body", "Helvetica", 10, 14, spaceAfter=4)
    small = style("Small", "Helvetica", 8.5, 12, muted)
    bullet = style("Bullet", "Helvetica", 10, 14, leftIndent=13, bulletIndent=1, spaceAfter=5)
    light = style("Light", "Helvetica-Bold", 9, 12, colors.white)
    big = style("Big", "Helvetica-Bold", 15, 19, colors.white)

    def table(rows, weights):
        """Allocate column widths by weight and repeat the header on each new page."""
        block = Table(rows, colWidths=[width * n / sum(weights) for n in weights], repeatRows=1)
        block.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#483697")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [tint, colors.white]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ]))
        return block

    story = [Paragraph("VENTUREX  /  FEASIBILITY RESEARCH", label), Spacer(1, 9),
             Paragraph(escape(state["brief"]["title"]), title),
             Paragraph(f'Lahore, Pakistan  ·  {escape(state["brief"]["sector"])}  ·  {escape(created[:10])}', small),
             Spacer(1, 16)]
    risk, finance = state.get("risk", {}), state.get("financial", {})
    card = risk.get("scorecard")
    if card:
        value = "Pending" if card["overall"] is None else f'{card["overall"]:g} / 100'
        header = [Paragraph(f"Feasibility<br/>{value}", big), Paragraph(escape(card["classification"]), big),
                  Paragraph(escape(risk.get("risk_level", "Pending")) + " risk", light)]
        scores = [Paragraph(f"{escape(key)}<br/><b>{points if points is not None else 'Pending'}</b>", body)
                  for key, points in card["dimensions"].items()]
        story.append(table([header, scores], [1, 1.2, 1]))
    def pdf_text(value):
        """Normalize special hyphens and spaces and escape ReportLab markup."""
        return escape(value.replace("\u2011", "-").replace("\u2010", "-").replace("\u202f", " "))

    for index, section in enumerate(sections(state), 1):
        story.append(CondPageBreak(105))
        story.append(Paragraph(f"{index:02}   {section.title}", heading))
        # Skip labels already shown in tables so the PDF does not repeat the same figures.
        omit = set()
        if card and section.title == "Decision brief":
            omit = {"Classification", "Overall score", "Risk level", *card["dimensions"]}
        if section.title == "Financial analysis" and finance.get("base"):
            matrix = [[Paragraph(col, light) for col in ("Scenario", "Buyers", "Revenue", "Costs", "Profit")]]
            for row in finance["scenarios"]:
                counts = str(row["customers"]) if row["customers"] is not None else "Unknown"
                values = [row["scenario"], counts] + [pkr(row[key]) for key in ("revenue", "expenses", "profit")]
                matrix.append([Paragraph(escape(cell), small) for cell in values])
                omit.add(row["scenario"])
            story.extend([table(matrix, [1.15, .75, 1.2, 1.2, 1.2]), Spacer(1, 8)])
            stats = finance_stats(finance)
            summary = [[Paragraph("Operating margin", light), Paragraph("Annualised revenue", light),
                        Paragraph("Break-even buyers", light)],
                       [Paragraph(escape(stats[i][1]), body) for i in (3, 4, 6)]]
            story.extend([table(summary, [1, 1, 1]), Spacer(1, 6)])
            omit.update({"Annualised revenue", "Monthly recurring revenue", "Break-even customers",
                         "Monthly expenses", "Monthly operating profit"})
        for entry in section.entries:
            if entry.label in omit:
                continue
            chunk = [Paragraph(pdf_text(entry.label), label)] if entry.label else []
            if entry.items:
                # Keep the heading with the first point while allowing long lists to span pages.
                story.extend(chunk)
                for item in entry.items:
                    story.append(Paragraph(pdf_text(item), bullet, bulletText="•"))
                chunk = []
            else:
                chunk.append(Paragraph(pdf_text(entry.text), body))
            if entry.url:
                chunk.append(Paragraph(f'<link href={quoteattr(entry.url)} color="#6146CE">{escape(entry.url)}</link>', small))
            if chunk:
                story.append(KeepTogether(chunk))

    def footer(canvas, _doc):
        """Draw the page number and a short assessment ID on each PDF page."""
        canvas.setFillColor(accent)
        canvas.rect(0, A4[1] - 5, A4[0], 5, fill=1, stroke=0)
        canvas.setStrokeColor(tint)
        canvas.line(22*mm, 18*mm, A4[0]-22*mm, 18*mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(muted)
        canvas.drawString(22*mm, 12*mm, f"VentureX  /  Assessment {thread_id[:8]}")
        canvas.drawRightString(A4[0]-22*mm, 12*mm, f"Page {canvas.getPageNumber()}")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
