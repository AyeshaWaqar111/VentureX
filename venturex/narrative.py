"""Reader-facing copy for saved assessments. Never modify the scored checkpoint."""
import re
from urllib.parse import urlsplit

from .guardrails import SOURCE_ID
from .research import norm_url


def sentence(text):
    """Add a full stop only when a sentence has no closing punctuation."""
    text = text.strip()
    if not text or text.endswith((".", "!", "?", "…", ".”", "?”")):
        return text
    return text + "."


def lower_initial(text):
    """Adjust the first letter when joining a phrase to the middle of a sentence."""
    # Keep acronyms and mixed-case product names intact.
    if text[:1].isupper() and text[1:2].islower() and not re.search(r"[a-z][A-Z]", text.split()[0]):
        return text[:1].lower() + text[1:]
    return text


def points(values, lead=""):
    """Preserve order, remove embedded labels, and punctuate older lists."""
    unique = {}
    for raw in values:
        text = re.sub(r"^(?:[-•*]\s+|\d+[.)]\s+)", "", raw.strip())
        text = re.sub(r"^(?:\*\*)?(?:Key risks?|Financial risks?|Evidence gaps?|Assumptions? to validate)"
                      r"(?:\*\*|:)\s*:?\s*", "", text, flags=re.I)
        if not text:
            continue
        if lead == "The assessment is limited by ":
            text = re.sub(r"^Limited source coverage;\s*", "The sources cover only part of the market. ",
                          text, flags=re.I)
            text = re.sub(r"\. pricing (.+?) not provided\.$", r". Pricing \1 is unavailable.", text)
        if lead and text[-1] not in ".!?" and not re.search(
            r"\b(is|are|can|could|may|will|would|has|have|should|must|helps?|allows?|"
            r"enhances?|reduces?|ensures?|expands?|requires?|supports|offers?|"
            r"verify|clarify|test|estimate|confirm|review|check|identify|does|do|fails?|needs?|limits?)\b", text, re.I
        ):
            if lead == "One concern is " and re.search(r" (uncertain|unknown|unverified|unconfirmed)$", text):
                subject, adjective = text.rsplit(" ", 1)
                verb = "remain" if subject.endswith("s") else "remains"
                text = f"{subject} {verb} {adjective}"
            elif lead == "One concern is " and " not factored in " in text:
                subject, scope = text.split(" not factored in ", 1)
                text = f"The assessment omits {lower_initial(subject)} from its {scope}"
            elif lead == "Clarify " and text.lower().endswith(" costs"):
                text = f"How much should the team budget for {lower_initial(text[:-6])}?"
            elif lead == "Clarify " and text.lower().endswith(" requirements"):
                text = f"Which {lower_initial(text)} apply to this product?"
            elif lead == "Clarify " and text.lower().endswith(" assumptions"):
                text = f"What evidence supports the {lower_initial(text)}?"
            else:
                text = lead + lower_initial(text)
        text = sentence(text)
        unique.setdefault(" ".join(text.casefold().split()), text)
    return list(unique.values())


def features(values):
    """Collect legacy feature names into readable sentences without repeated prefixes."""
    values = list(dict.fromkeys(item.strip() for item in values if item.strip()))
    descriptions = [value for value in values if value.endswith((".", "!", "?"))]
    names = [value for value in values if value not in descriptions]
    if names:
        names = [lower_initial(word) for word in names]
        if len(names) == 1:
            listed = names[0]
        else:
            listed = ", ".join(names[:-1]) + " and " + names[-1]
        descriptions.insert(0, f"The proposed software includes {listed}.")
    return descriptions


def source_links(market):
    """Map cited source IDs to readable publisher names, titles and checked URLs."""
    cited = {item["source_id"] for item in market.get("findings", [])}
    # Only use a brand as a publisher when its name matches the source hostname.
    brands = {}
    for finding in market.get("findings", []):
        name = finding.get("competitor_name")
        if name:
            brands[re.sub(r"[^a-z0-9]", "", name.casefold())] = name
    links = {}
    for row in market.get("sources", []):
        if row["id"] not in cited:
            continue
        url = norm_url(row.get("url"))
        if url:
            domain = urlsplit(url).hostname.removeprefix("www.")
            publisher = brands.get(domain.split(".")[0].replace("-", ""), domain)
            links[row["id"]] = (publisher, row.get("title") or domain, url)
    return links


def readable_text(text, links, used):
    """Translate identifiers in narrative only. Resolve links from verified metadata."""
    def reference(match):
        """Replace one source ID and remember its link for the list of references."""
        key = match.group()
        if key not in links:
            return "an unverified source"
        domain, title, url = links[key]
        used.setdefault(url, (domain, title, url))
        return domain

    text = re.sub(r"\b[Ss]ource\s+(?=\[?S-[\w-]+)", "", text)
    text = re.sub(r"\[(S-[\w-]+)\]", r"\1", text)
    text = SOURCE_ID.sub(reference, text)
    # Older reports sometimes cite a vendor immediately before naming it again.
    for publisher, _, _ in used.values():
        name = re.escape(publisher)
        text = re.sub(rf"(?<!\w){name} (?:shows|notes|says|reports|indicates) (?:that )?(?={name}\b)",
                      "", text, flags=re.I)
    return re.sub(r"^an unverified source", "An unverified source", text)


def qualify_growth_claims(risk, original, market, links):
    """Qualify legacy claims that infer buying intent from general growth alone."""
    refs = set(SOURCE_ID.findall(original))
    claims = [f for f in market.get("findings", []) if f["source_id"] in refs
              and f["kind"] in {"Customer need", "Demand indicator"}]
    if not claims or any(f["kind"] == "Customer need" for f in claims):
        return
    if not any(re.search(r"\b(growing|growth|expansion|increasing)\b", f["excerpt"], re.I)
               for f in claims if f["source_id"] in links):
        return

    # Retain the attributed observation, the links and any subsequent reasoning.
    pattern = re.compile(
        r"(\b(?:growth|expansion|growing)\b[^.!?]*?),\s*(?:supporting|proving|confirming) "
        r"(?:strong |high )?(?:demand|buyer need|purchase intent)\b[^.!?]*[.]?", re.I)
    rationale, changed = pattern.subn(
        r"\1. This trend suggests a potential market. Willingness to pay for this specific "
        r"product still needs to be tested with prospective buyers.", risk["market_rationale"])
    if changed:
        risk["market_rationale"] = rationale
        if risk.get("summary"):
            risk["summary"] = re.sub(r"Market evidence shows growing demand[^.]*\.",
                                     "The evidence points to industry growth, but purchase intent remains untested.",
                                     risk["summary"], flags=re.I)


def runway_note(match):
    """Replace a legacy runway warning when the base case has no operating loss."""
    prefix = ". " if match.start() else ""
    return (
        prefix + "The base case has no operating loss. Test how long starting capital would last "
        "if sales fell below break-even."
    )


def reader_state(state):
    """Use the same citations and grouped prose for the dashboard, export and judge."""
    # Work on copies so formatting a report never changes the saved scores or evidence.
    result = dict(state)
    market = state.get("market", {})
    links = source_links(market)
    used = {}
    for section in ("risk", "financial", "profile", "historical"):
        if section not in state:
            continue
        record = dict(state[section])
        for key, value in record.items():
            if isinstance(value, str):
                record[key] = readable_text(value, links, used)
            elif isinstance(value, list) and all(isinstance(v, str) for v in value):
                record[key] = [readable_text(v, links, used) for v in value]
        result[section] = record

    risk = result.get("risk", {})
    finance = result.get("financial", {})
    profile = result.get("profile", {})
    if risk.get("market_rationale"):
        qualify_growth_claims(risk, state["risk"]["market_rationale"], market, links)

    for record, key, lead in (
        (risk, "strengths", "The proposal highlights "),
        (risk, "weaknesses", "One concern is "),
        (risk, "important_risks", "Watch for "),
        (risk, "limitations", "The assessment is limited by "),
        (risk, "next_steps", ""),
        (risk, "financial_alerts", ""),
        (result.get("historical", {}), "limitations", "The comparison is limited by "),
        (finance, "assumptions_to_validate", "Verify "),
        (finance, "risks", "Watch for "),
        (profile, "assumptions", "Validate "),
        (profile, "missing", "Clarify "),
    ):
        if key in record:
            record[key] = points(record[key], lead)

    for record, fields in ((profile, ("summary", "scope_reason", "value_proposition")),
                           (risk, ("summary", "risk_reason", "market_rationale", "differentiation_rationale"))):
        for key in fields:
            if record.get(key):
                record[key] = sentence(record[key])
    comparison = risk.get("differentiation_rationale", "")
    if re.search(r"\b(?:lacks?|does not (?:offer|provide|support)|but not)\b", comparison, re.I):
        risk["differentiation_rationale"] += (
            " Confirm apparent feature gaps with each vendor before relying on them as a competitive advantage."
        )
    if profile.get("features"):
        profile["features"] = features(profile["features"])
    profit = finance.get("base", {}).get("profit")
    if profit is not None and profit >= 0:
        # Runway is only defined for a loss-making scenario in this calculator.
        missing_runway = r"\brunway (?:months )?(?:(?:are|is|were|was) )?not provided\."
        if "assumptions_to_validate" in finance:
            assumptions = []
            for item in finance["assumptions_to_validate"]:
                if re.search(missing_runway, item, re.I):
                    item = (
                        "Check whether starting capital would cover a slower launch. The forecast only "
                        "calculates how long cash would last when monthly expenses exceed revenue."
                    )
                assumptions.append(item)
            finance["assumptions_to_validate"] = assumptions

        unknown_runway = r"(?i)(?:^|;\s*)runway (?:months )?(?:are|is) unknown(?:, increasing financial risk)?\."
        for record, key in ((risk, "important_risks"), (finance, "risks")):
            if key in record:
                record[key] = [re.sub(unknown_runway, runway_note, item) for item in record[key]]

    if risk.get("important_risks") and finance.get("risks"):
        def risk_key(item):
            """Ignore small wording and punctuation differences when finding duplicate risks."""
            return re.sub(r"\b(?:in|into|current|the)\b|[\W_]+", "", item.casefold())
        seen = {risk_key(item) for item in risk["important_risks"]}
        finance["risks"] = [item for item in finance["risks"] if risk_key(item) not in seen]

    history = result.get("historical", {})
    if history.get("comparisons"):
        comparisons = []
        for case in history["comparisons"]:
            comparison = dict(case)
            for key in ("similarity", "difference", "lesson"):
                comparison[key] = sentence(readable_text(case[key], links, used))
            # A missing feature in the case description does not prove the product lacks it.
            name = re.escape(case["name"])
            comparison["difference"] = re.sub(
                rf"^{name} (?:lacks|does not (?:offer|provide|support|include)|has no) ",
                lambda _: f'The case record does not confirm whether {case["name"]} supports ',
                comparison["difference"], flags=re.I,
            )
            comparisons.append(comparison)
        history["comparisons"] = comparisons
    result["reading_sources"] = list(used.values())
    return result

