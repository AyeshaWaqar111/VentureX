"""Collect web evidence for the market agent with a limited number of Tavily requests."""

import os
from threading import Lock
from datetime import datetime, timezone
from hashlib import sha256
from urllib.parse import urlsplit

from langchain_core.tools import tool
from tavily import TavilyClient

from .guardrails import scrub


# Budgets apply to one market assessment. A page read has its own separate limit.
MAX_SEARCHES = 3
MAX_RESULTS = 4
MAX_READS = 2
SNIPPET_CHARS = 250
PAGE_CHARS = 900


def norm_url(value: str) -> str:
    """Canonical web link. Preserve query values and reject malformed or credentialed links."""
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if any(c.isspace() or ord(c) < 32 or c in '\\<>"' for c in value):
        return ""
    try:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
            return ""
        parts.port  # Also check for malformed ports.
    except ValueError:
        return ""
    return parts._replace(netloc=parts.netloc.lower(), path=parts.path.rstrip("/"), fragment="").geturl()


class MissingSearchKey(RuntimeError):
    """Tavily is unconfigured for this workspace."""


def _client():
    """Create a Tavily client only when a web request is needed."""
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        raise MissingSearchKey("TAVILY_API_KEY is missing.")
    return TavilyClient(api_key=key)


def search_market(query: str) -> list[dict]:
    """Request up to four web results and keep only their URLs, titles and snippets."""
    response = _client().search(query=query[:380], max_results=MAX_RESULTS, search_depth="basic",
                                include_answer=False, timeout=18)
    return [{"url": row.get("url"), "title": row.get("title"), "snippet": row.get("content")}
            for row in (response.get("results") or [])[:MAX_RESULTS] if isinstance(row, dict)]


def page_excerpt(url: str) -> str:
    """Return extracted page text only when the returned URL matches the requested source."""
    result = _client().extract(urls=[url], format="text", extract_depth="basic", timeout=15)
    for row in result.get("results") or []:
        if row.get("raw_content") and norm_url(row.get("url")) == url:
            return row["raw_content"]
    return ""


def _text(value, limit):
    """Collapse extra whitespace and shorten a passage to the allowed character count."""
    return " ".join(value.split())[:limit].strip() if isinstance(value, str) else ""


class SearchSession:
    """One Market invocation owns its search budget, evidence and tool caches."""

    def __init__(self, max_searches=MAX_SEARCHES, search_fn=None, progress=None):
        """Start a fresh budget, source list and cache for one market analysis."""
        self.max_searches = max_searches
        self.search_fn = search_fn or search_market
        self.progress = progress or (lambda event, detail: None)
        self.sources = {}
        self.seen = {}  # canonical URL -> source ID
        self.queries = {}
        self.reads = {}
        self.issues = []
        self.failures = 0
        self.lock = Lock()

    def _record(self, row, *, cached=False):
        """Save the exact evidence for citation checks and return a shorter view for the model."""
        if not isinstance(row, dict):
            return None
        url = norm_url(row.get("url"))
        snippet = _text(row.get("snippet") or row.get("content"), SNIPPET_CHARS)
        if not url or not snippet:
            return None
        # Use a short, repeatable ID for each URL so the model can cite a result by ID.
        ref = self.seen.get(url) or row.get("id")
        if not ref:
            ref = "S-" + sha256(url.encode()).hexdigest()[:10]
        if ref in self.sources and self.sources[ref]["url"] != url:
            return None
        self.seen[url] = ref
        source = self.sources.setdefault(ref, {
            "id": ref, "url": url, "title": _text(row.get("title"), 150) or urlsplit(url).hostname,
            "snippet": snippet, "retrieved": datetime.now(timezone.utc).date().isoformat(),
        })
        if snippet != source["snippet"] and snippet not in source.get("other_snippets", []):
            source.setdefault("other_snippets", []).append(snippet)
        if cached:
            for extra in row.get("other_snippets", []):
                self._record({"url": url, "snippet": extra})
            passage = _text(row.get("page"), PAGE_CHARS)
            if passage:
                source.update(page=passage, page_read=True)
        return {"id": ref, "title": source["title"], "snippet": snippet}

    def restore(self, rows):
        """Recover evidence collected today when retrying a failed model call."""
        today = datetime.now(timezone.utc).date().isoformat()
        for row in rows[:MAX_SEARCHES * MAX_RESULTS]:
            if row.get("retrieved") == today:
                self._record(row, cached=True)
        fields = {"id", "title", "snippet", "other_snippets", "page"}
        evidence = []
        for source in self.sources.values():
            evidence.append({key: value for key, value in source.items() if key in fields})
        return evidence

    def _failure(self, action, exc):
        """Record a failed request and return a safe notice to the market agent."""
        self.failures += 1
        if isinstance(exc, MissingSearchKey):
            reason = "Set TAVILY_API_KEY in .env and restart the app."
        else:
            reason = f"{type(exc).__name__}. Check Tavily access, credits and connectivity."
        note = f"Tavily {action} failed. {reason}"
        self.issues.append(note)
        self.progress("Search unavailable", note)
        return {"notice": note}

    def search(self, query):
        """Reuse identical queries and count new searches against the session limit."""
        query = scrub(_text(query, 380))
        key = query.casefold()
        # A model can request tools together. The lock keeps the budget and cache consistent.
        with self.lock:
            if not key:
                return [{"notice": "Supply a search query."}]
            if key in self.queries:
                return self.queries[key]
            if len(self.queries) >= self.max_searches:
                return [{"notice": "Search limit reached. Use the evidence already returned."}]
            # Reserve a search before contacting Tavily so a failed request also counts.
            rows = []
            self.queries[key] = rows
            self.progress("Search", f"{len(self.queries)} of {self.max_searches} · {query}")
            try:
                for row in (self.search_fn(query) or [])[:MAX_RESULTS]:
                    item = self._record(row)
                    if item and item not in rows:
                        rows.append(item)
            except Exception as exc:
                rows.append(self._failure("search", exc))
            else:
                self.progress("Sources retrieved", f"{len(rows)} usable results · {len(self.sources)} unique sources")
            return rows

    def inspect(self, source_id):
        """Read a previously found source by ID and cache the result for this session."""
        with self.lock:
            if source_id not in self.sources:
                return {"notice": "Choose a source ID returned by lookup_market."}
            if source_id in self.reads:
                return self.reads[source_id]
            if len(self.reads) >= MAX_READS:
                return {"notice": "Page reading limit reached."}
            source = self.sources[source_id]
            self.progress("Page read", f"{len(self.reads) + 1} of {MAX_READS} · {source_id}")
            try:
                passage = _text(page_excerpt(source["url"]), PAGE_CHARS)
                if passage:
                    source.update(page=passage, page_read=True)
                    result = {"id": source_id, "page": passage}
                else:
                    result = {"notice": "Page text unavailable. Use only the returned snippets."}
                    self.issues.append(f"No readable page text for {source_id}.")
            except Exception as exc:
                result = self._failure("page read", exc)
            self.reads[source_id] = result
            return result

    def make_tools(self):
        """Give the model two tools that share this session’s evidence and request limits."""
        # The tool description tells the model when to search. The session enforces the limit.
        @tool
        def lookup_market(query: str) -> list[dict]:
            """Find up to four Pakistani market, buyer or competitor snippets with source IDs."""
            return self.search(query)

        # An ID restricts page reads to URLs that this search session already found.
        @tool
        def inspect_source(source_id: str) -> dict:
            """Read a page passage by previously returned source ID to check features or prices."""
            return self.inspect(source_id)

        return lookup_market, inspect_source
