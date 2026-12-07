"""The search and browse tools: dense retrieval and query-ranked page excerpts from `serve-corpus`."""

import json
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from corpus import corpus_settings
from data import blocked_rules, blocked_source, file_sha256, json_sha256, load_json, save_json


# Each RL tool call runs in its own thread with its own counters.
tool_usage = ContextVar("tool_usage", default=None)


def count_work(key, amount=1):
    counts = tool_usage.get()
    if counts is not None:
        counts[key] += amount


MAX_QUERIES = 3  # queries per search call, stated in the tool's own description
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "search", "description": "Search the web for relevant sources.",
        "parameters": {"type": "object", "properties": {
            "queries": {"type": "array", "items": {"type": "string"},
                        "description": f"1 to {MAX_QUERIES} search queries; results contain titles, URLs, and snippets."}
        }, "required": ["queries"], "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "browse", "description": "Read a webpage and extract information relevant to a query.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"}, "query": {"type": "string"}
        }, "required": ["url", "query"], "additionalProperties": False},
    }},
]

# How `browse` picks excerpts: the page's overlapping word windows ranked by the cosine between the
# corpus retriever's embeddings of each window and of the browse query (`corpus.CorpusIndex.excerpts`).
# Recorded in `harness_sha256` and in the excerpt cache keys, so a change to passage ranking never
# reuses excerpts ranked the old way.
EXCERPT_METHOD = "embedding-ranked-windows-v1"


class InfrastructureError(RuntimeError):
    def __init__(self, service, message, attempts=None):
        super().__init__(message)
        self.details = {"service": service, "message": message, "attempts": attempts or []}


def public_url(value):
    parsed = urlparse(value)
    return parsed.scheme in ("http", "https") and bool(parsed.hostname) and not parsed.username and not parsed.password


def local_corpus_url(value):
    parsed = urlparse(value)
    return parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost") and not parsed.query


def request_with_retries(service, operation, retries):
    """Keep network and local-server failures explicit while retaining per-attempt diagnostics."""
    import httpx
    from openai import APIConnectionError, APIStatusError

    attempts = []
    for index in range(retries + 1):
        started = time.monotonic()
        try:
            count_work(f"{service}_requests")
            response = operation()
            if isinstance(response, httpx.Response):
                response.raise_for_status()
            attempts.append({"attempt": index, "seconds": time.monotonic() - started, "status": "ok"})
            return response, attempts
        except (httpx.HTTPError, APIConnectionError, APIStatusError) as error:
            status_code = getattr(error, "status_code", None)
            detail = None
            if getattr(error, "response", None) is not None:
                if status_code is None:
                    status_code = error.response.status_code
                try:
                    body = error.response.json()
                    if isinstance(body, dict):
                        detail = body.get("message") or body.get("error")
                except Exception:
                    pass
            attempt_info = {"attempt": index, "seconds": time.monotonic() - started,
                            "status": "error", "error_type": type(error).__name__, "http_status": status_code}
            if detail:
                attempt_info["detail"] = str(detail)[:200]
            attempts.append(attempt_info)
            retryable = status_code is None or status_code in (408, 429) or status_code >= 500
            if status_code == 429:
                count_work(f"{service}_429")
            if not retryable or index == retries:
                count_work(f"{service}_failures")
                suffix = f": {attempt_info['detail']}" if detail else ""
                raise InfrastructureError(service, f"{service} request failed (HTTP {status_code or 'unavailable'}){suffix}", attempts) from None
            time.sleep(min(2 ** index, 8))


def argument_error(name, arguments):
    """The observation for a call the tools reject before running it (a format error by the model), or None."""
    if not isinstance(arguments, dict):
        return {"error": "invalid_arguments", "message": "Arguments must be an object"}
    if name == "search":
        queries = arguments.get("queries")
        if (set(arguments) != {"queries"} or not isinstance(queries, list) or not 1 <= len(queries) <= MAX_QUERIES
                or not all(isinstance(query, str) and query.strip() for query in queries)):
            return {"error": "invalid_arguments", "message": f"Supply 1–{MAX_QUERIES} nonempty queries"}
        return None
    if name == "browse":
        url, query = arguments.get("url"), arguments.get("query")
        if (set(arguments) != {"url", "query"} or not isinstance(url, str) or not public_url(url)
                or not isinstance(query, str) or not query.strip()):
            return {"error": "invalid_arguments", "message": "Supply an HTTP(S) URL and a nonempty query"}
        return None
    return {"error": "unknown_tool", "name": name}


def parse_call(function):
    """(arguments, None) for a tool call the tools accept, or (None, observation) for a format error.

    `function` is a tool call's name and arguments as the server parsed them (a JSON string). The
    rollout runs a call with it, and steering checks the teacher's calls with it before running them.
    """
    try:
        arguments = json.loads(function["arguments"]) if isinstance(function["arguments"], str) else function["arguments"]
    except (ValueError, TypeError):
        return None, {"error": "invalid_arguments", "message": "Arguments must be valid JSON"}
    error = argument_error(function["name"], arguments)
    return (None, error) if error else (arguments, None)


class WebTools:
    """Client to the local `serve-corpus` server; results are cached on disk per corpus and retriever."""

    def __init__(self, settings, directory):
        import httpx

        self.settings = settings
        self.blocked = blocked_rules()
        corpus_name = settings["corpus"]
        corpus_settings(corpus_name)
        corpus_url = settings["corpus_url"].rstrip("/")
        if not local_corpus_url(corpus_url):
            raise ValueError("tools.corpus_url must be a local http://127.0.0.1:PORT URL")
        self.corpus_name = corpus_name
        self.corpus_url = corpus_url
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.http = httpx.Client(follow_redirects=True, trust_env=False)
        try:
            response, _ = request_with_retries(
                "corpus",
                lambda: self.http.get(f"{corpus_url}/corpora/{corpus_name}/info", timeout=settings["search_timeout_seconds"]),
                settings["retries"],
            )
            info = response.json()
        except BaseException as error:
            self.http.close()
            if isinstance(error, InfrastructureError):
                status = (error.details["attempts"][-1].get("http_status") if error.details.get("attempts") else None)
                hint = (f"prepare it with: python src/main.py download-corpus --corpus {corpus_name}, then index-corpus" if status == 404
                        else "start serve-embedder and serve-corpus with this config")
                raise InfrastructureError("corpus", f"{error}; {hint}", error.details["attempts"]) from None
            raise
        self.identity = {
            "excerpt_method": EXCERPT_METHOD,
            "corpus": corpus_name,
            "corpus_url": corpus_url,
            "corpus_sha256": info["index_sha256"],
            "corpus_documents": info["document_count"],
            "retriever": info["retriever"],
            "retriever_sha256": info["retriever_sha256"],
            "blocked_sha256": json_sha256(self.blocked),
        }

    def close(self):
        self.http.close()

    def cached(self, kind, request, produce):
        from filelock import FileLock

        key = json_sha256({"kind": kind, "request": request})
        path = self.directory / f"{key}.json.gz"
        with FileLock(str(path) + ".lock", timeout=self.settings["browse_timeout_seconds"] * (self.settings["retries"] + 2)):
            hit = path.is_file()
            count_work(f"{kind}_cache_hits" if hit else f"{kind}_cache_misses")
            if hit:
                entry = load_json(path)
            else:
                try:
                    result = produce()
                except InfrastructureError as error:
                    error.details.update(cache_key=key, cache_kind=kind, request=request)
                    raise
                entry = {"key": key, "kind": kind, "request": request,
                         "created_at_utc": datetime.now(timezone.utc).isoformat(), "result": result}
                save_json(path, entry)
        reference = {"kind": kind, "file": f"tool_cache/{path.name}", "sha256": file_sha256(path), "cache_hit": hit}
        return entry["result"], reference

    def search(self, queries):
        results, references, blocked = [], [], 0
        for index, query in enumerate(queries):
            # The corpus and retriever digests key the cache, so caches shared across benchmarks or
            # retrievers never collide.
            request = {"corpus": self.corpus_name, "corpus_sha256": self.identity["corpus_sha256"],
                       "retriever_sha256": self.identity["retriever_sha256"], "query": query,
                       "results": self.settings["search_results"]}

            def produce():
                response, attempts = request_with_retries(
                    "corpus_search",
                    lambda: self.http.post(
                        f"{self.corpus_url}/corpora/{self.corpus_name}/search",
                        json={"query": query, "results": request["results"]},
                        timeout=self.settings["search_timeout_seconds"],
                    ),
                    self.settings["retries"],
                )
                try:
                    raw = response.json()
                    hits = raw.get("hits", [])
                    if not isinstance(hits, list) or "error" in raw:
                        raise ValueError()
                    public = [{"title": hit.get("title", ""), "url": hit.get("url", ""),
                               "snippet": hit.get("snippet", "")} for hit in hits[:request["results"]]]
                except (ValueError, AttributeError, TypeError):
                    raise InfrastructureError("corpus_search", "Malformed corpus search response", attempts) from None
                return {"hits": public, "attempts": attempts}

            try:
                result, reference = self.cached("search", request, produce)
            except InfrastructureError as error:
                error.details.update(search_queries_attempted=index + 1, completed_cache=references)
                raise
            references.append(reference)
            hits = [hit for hit in result["hits"] if not blocked_source(self.blocked, hit["url"], f"{hit['title']}\n{hit['snippet']}")]
            blocked += len(result["hits"]) - len(hits)
            results.append({"query": query, "results": hits})
        return {"observation": results, "cache": references, "search_queries": len(queries), "blocked": blocked}

    def browse(self, url, query):
        if blocked_source(self.blocked, url):
            return {"observation": {"error": "blocked_source", "url": url}, "cache": [], "blocked": 1}
        page_request = {"corpus": self.corpus_name, "corpus_sha256": self.identity["corpus_sha256"], "url": url}

        def read_page():
            response, attempts = request_with_retries(
                "corpus_page",
                lambda: self.http.post(
                    f"{self.corpus_url}/corpora/{self.corpus_name}/page",
                    json={"url": url},
                    timeout=self.settings["browse_timeout_seconds"],
                ),
                self.settings["retries"],
            )
            payload = response.json()
            if not payload.get("found"):
                return {"text": None, "failed": "not_in_corpus", "attempts": attempts}
            return {"text": payload.get("text"), "title": payload.get("title", ""),
                    "resolved_url": payload.get("url", url), "attempts": attempts}

        page, page_reference = self.cached("page", page_request, read_page)
        if page["text"] is None:
            return {"observation": {"error": "page_unavailable", "url": url}, "cache": [page_reference], "blocked": 0}
        if blocked_source(self.blocked, url, page["text"]):
            return {"observation": {"error": "blocked_source", "url": url}, "cache": [page_reference], "blocked": 1}
        if not page["text"].strip():
            return {"observation": {"error": "empty_page", "url": url}, "cache": [page_reference], "blocked": 0}

        excerpt_request = {
            "method": EXCERPT_METHOD, "corpus": self.corpus_name, "corpus_sha256": self.identity["corpus_sha256"],
            "retriever_sha256": self.identity["retriever_sha256"], "url": url, "query": query,
            "excerpts": self.settings["browse_excerpts"], "window_words": self.settings["browse_window_words"],
            "overlap_words": self.settings["browse_overlap_words"], "max_page_words": self.settings["browse_max_page_words"],
        }

        def extract():
            count_work("excerpt_requests")
            body = {key: excerpt_request[key] for key in ("url", "query", "excerpts", "window_words", "overlap_words", "max_page_words")}
            response, attempts = request_with_retries(
                "corpus_excerpts",
                lambda: self.http.post(f"{self.corpus_url}/corpora/{self.corpus_name}/excerpts", json=body,
                                       timeout=self.settings["browse_timeout_seconds"]),
                self.settings["retries"],
            )
            payload = response.json()
            if not payload.get("found") or not isinstance(payload.get("excerpts"), list):
                raise InfrastructureError("corpus_excerpts", "Malformed corpus excerpts response", attempts)
            return {key: payload[key] for key in ("excerpts", "chunks", "truncated")} | {"attempts": attempts}

        extracted, excerpt_reference = self.cached("excerpt", excerpt_request, extract)
        excerpts = extracted["excerpts"]
        observation = {"url": url, "query": query, "excerpts": excerpts} if excerpts else {"error": "unreadable_page", "url": url}
        return {"observation": observation, "cache": [page_reference, excerpt_reference],
                "page_truncated": extracted["truncated"], "blocked": 0}

    def execute(self, name, arguments):
        """Run one tool call. Every output counts the sources withheld by the blocklist (`blocked`)."""
        error = argument_error(name, arguments)
        if error:
            return {"observation": error, "cache": [], "blocked": 0}
        return self.search(arguments["queries"]) if name == "search" else self.browse(arguments["url"], arguments["query"])


def check_tools(config, directory, dry_run=False):
    """Exercise search and browse against `serve-corpus` (and its embedder) without the model servers."""
    probe = config["tool_check"]
    if not isinstance(probe["expected_answer_contains"], str) or not probe["expected_answer_contains"].strip():
        raise ValueError("tool_check.expected_answer_contains must be a nonempty known answer")
    plan = {"corpus": config["tools"]["corpus"], "corpus_url": config["tools"]["corpus_url"],
            "search_queries": probe["search_queries"], "browse_url": probe["url"],
            "browse_query": probe["query"], "expected_answer_contains": probe["expected_answer_contains"]}
    if dry_run:
        return plan
    directory = Path(directory)
    # A new directory makes a smoke check issue fresh requests rather than reporting old cache hits as live success.
    directory.mkdir(parents=True, exist_ok=False)
    report = {"stage": "tool_check", "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "plan": plan, "tools": None, "checks": {}, "passed": False}
    save_json(directory / "config.json", config)
    web = WebTools(config["tools"], directory / "tool_cache")
    report["tools"] = web.identity
    try:
        for name, arguments in (("search", {"queries": probe["search_queries"]}),
                                ("browse", {"url": probe["url"], "query": probe["query"]})):
            try:
                result = web.execute(name, arguments)
                observation = result["observation"]
                if name == "search":
                    passed = isinstance(observation, list) and any(item["results"] for item in observation)
                else:
                    expected = probe["expected_answer_contains"].casefold()
                    pages = [load_json(directory / ref["file"]) for ref in result["cache"]]
                    source_matches = any(entry["kind"] == "page" and expected in (entry["result"]["text"] or "").casefold() for entry in pages)
                    passed = (source_matches and bool(observation.get("excerpts"))
                              and expected in "\n".join(observation["excerpts"]).casefold())
                    result["source_contains_expected"] = source_matches
                report["checks"][name] = {"passed": bool(passed), **result}
            except InfrastructureError as error:
                report["checks"][name] = {"passed": False, "error": error.details}
            save_json(directory / "report.json", report)
        report["passed"] = all(check["passed"] for check in report["checks"].values())
    finally:
        web.close()
        save_json(directory / "report.json", report)
    return report
