"""Mask sensitive data and check that claims and scores cite evidence from the current run."""

import re

from .models import Brief

SENSITIVE = re.compile(
    r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)|"
    r"\b(?:gsk_|tvly-|sk-|lsv2_)[a-zA-Z0-9_-]{12,}|"
    r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|"
    r"\b\d{5}-\d{7}-\d\b|(?<!\d)(?:\+92[ -]?|0)3\d{2}[ -]?\d{7}(?!\d)"
)


def scrub(value: str) -> str:
    """Replace recognized contact details, ID numbers and API keys with a placeholder."""
    return SENSITIVE.sub("[redacted]", value)


def clean_brief(brief: Brief) -> dict:
    """Mask the text fields of a validated brief while preserving numeric inputs."""
    cleaned = brief.model_dump()
    for key, value in cleaned.items():
        if isinstance(value, str):
            cleaned[key] = scrub(value)
    return cleaned


DEMAND = {"Customer need", "Demand indicator"}
COMPETITION = {"Competitor"}
SOURCE_ID = re.compile(r"(?<![\w-])S-[\w-]+(?![\w-])")
LINK = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)


def supported_findings(findings, sources):
    """Keep findings whose source ID exists and whose quote appears in a saved passage."""
    accepted = []
    for finding in findings:
        source = sources.get(finding["source_id"])
        quote = " ".join(finding["excerpt"].split())
        claim = finding.get("finding", "")
        if not source or len(quote) < 8 or LINK.search(claim):
            continue
        claim_sources = set(SOURCE_ID.findall(claim))
        if not claim_sources.issubset({source["id"]}):
            continue
        # Match the quote inside one retrieved passage. Combining unrelated fragments could
        # produce a sentence the source never contained.
        passages = [source["snippet"], *source.get("other_snippets", []), source.get("page", "")]
        normalized_passages = [" ".join(text.split()).casefold() for text in passages]
        if not any(quote.casefold() in text for text in normalized_passages):
            continue

        checked = finding.copy()
        checked["excerpt"] = quote
        name = finding.get("competitor_name")
        if name:
            in_title = name.casefold() in source.get("title", "").casefold()
            in_quote = name.casefold() in quote.casefold()
            if finding.get("kind") != "Competitor" or LINK.search(name) or not (in_title or in_quote):
                checked.pop("competitor_name", None)
        accepted.append(checked)
    return accepted


def has_market_coverage(findings):
    """Check for both buyer evidence and a competitor comparison before scoring."""
    kinds = {item["kind"] for item in findings}
    has_demand = bool(kinds.intersection(DEMAND))
    has_competitor = bool(kinds.intersection(COMPETITION))
    return has_demand and has_competitor


def grounded_score(score, rationale, findings, kinds):
    """Accept a score only if its citations are known and at least one fits the category."""
    cited = set(SOURCE_ID.findall(rationale))
    known = {item["source_id"] for item in findings}
    relevant = {item["source_id"] for item in findings if item["kind"] in kinds}
    # Every cited ID must be known, and at least one must support this type of score.
    if not cited.issubset(known):
        return None
    if not cited.intersection(relevant) or LINK.search(rationale):
        return None
    return score


def public_error(exc: Exception) -> str:
    """Translate a provider or workflow exception into a message safe to display."""
    code = getattr(exc, "status_code", None)
    if type(exc).__name__ in {"GraphRecursionError", "ModelCallLimitExceededError"}:
        return "The agent reached its step limit before submitting a report. Retry to reuse saved research."
    if type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}:
        return "The model connection failed or timed out. Check the selected provider in Connections, then retry."
    if code in (401, 403):
        return "Provider rejected the credentials. Check the selected provider key."
    if code == 503:
        return "HTTP 503 · Model route unavailable. Check the gateway and selected provider, then retry."
    if code == 429:
        return "HTTP 429 · Provider rate limit or quota reached. Retry when capacity is available."
    if code == 400 and ("tool call validation" in str(exc).lower() or "tool_use_failed" in str(exc).lower()):
        return "HTTP 400 · The model called an unregistered tool or supplied invalid arguments."
    if code == 400 and "unsupported parameter" in str(exc).lower():
        return "The routed model rejected a request setting. Check the route and retry."
    if code == 400:
        return "HTTP 400 · Provider rejected the request. Check model and tool-calling support."
    return f"{type(exc).__name__}: the step could not be completed. Check connectivity, configuration and trace details."
