"""Shared-memory layer.

One interface, two backends:
- MockMemory: in-process store with TF-IDF cosine relevance. Runs anywhere,
  no API key needed — used for development, tests, the benchmark, and the
  deterministic demo. It is a faithful stand-in: same interface, same
  relevance contract (0..1 scores, best first), so agent code never knows
  which backend it is talking to.
- MekoMemory: the real context layer. Talks to Meko Cloud over MCP
  (https://mcp.mekodata.ai/mcp) for memory/search/traces and the REST API
  (https://api.mekodata.ai/api/v1) for datapack management. Hardened with
  timeouts, bounded retries with exponential backoff + jitter on transient
  failures (timeouts, 429, 5xx), no retries on permanent failures
  (auth/validation), and strict response validation.

Every agent reads and writes through this interface, so swapping the mock
for Meko changes nothing in agent code — which is exactly the hackathon's
point: context is infrastructure, not prompt stuffing.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable

from .errors import MekoError, ValidationError

MEMORY_KINDS = ("finding", "rule", "outcome", "decision", "mistake", "note")
MAX_TEXT_CHARS = 20_000


@dataclass
class Memory:
    text: str
    author: str                      # which agent wrote it
    kind: str = "finding"            # finding | rule | outcome | decision | mistake | note
    tags: list[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: float = field(default_factory=time.time)

    def validate(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValidationError("memory text must be a non-empty string")
        if len(self.text) > MAX_TEXT_CHARS:
            raise ValidationError(
                f"memory text too long: {len(self.text)} > {MAX_TEXT_CHARS} chars")
        if not isinstance(self.author, str) or not self.author.strip():
            raise ValidationError("memory author must be a non-empty string")
        if self.kind not in MEMORY_KINDS:
            raise ValidationError(
                f"unknown memory kind {self.kind!r}; expected one of {MEMORY_KINDS}")
        if not all(isinstance(t, str) for t in self.tags):
            raise ValidationError("memory tags must be strings")


@dataclass
class Retrieved:
    memory: Memory
    relevance: float                 # 0..1, scored by the backend


@dataclass
class DecisionTrace:
    """Why the desk made a call — answerable from stored context alone.

    Carries a snapshot of the exact context used (id, text, relevance) so
    the explanation survives even on search-first backends where dumping
    the whole datapack is not an option. ``outcome_id`` is filled in by the
    learning loop when the result of the call is written back.
    """
    question: str
    agent: str
    retrieved_ids: list[str]
    relevance_scores: list[float]
    reasoning: str
    answer: str
    tokens_sent: int = 0
    model: str = "extractive-stub"
    latency_ms: float = 0.0
    context_snapshot: list[dict] = field(default_factory=list)
    outcome_id: str | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DecisionTrace":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


class MemoryLayer:
    """Interface every backend implements."""

    def add(self, memory: Memory) -> str: raise NotImplementedError
    def search(self, query: str, limit: int = 5) -> list[Retrieved]: raise NotImplementedError
    def record_trace(self, trace: DecisionTrace) -> str: raise NotImplementedError
    def traces(self) -> list[DecisionTrace]: raise NotImplementedError
    def all_memories(self) -> list[Memory]: raise NotImplementedError

    def get(self, memory_id: str) -> Memory | None:
        """Fetch one memory by id, or None. Backends may override."""
        for m in self.all_memories():
            if m.id == memory_id:
                return m
        return None

    def search_kind(self, query: str, kind: str, limit: int = 5) -> list[Retrieved]:
        """Search restricted to one memory kind (rules, mistakes, ...)."""
        if kind not in MEMORY_KINDS:
            raise ValidationError(f"unknown memory kind {kind!r}")
        hits = self.search(query, limit=max(limit * 4, limit))
        return [h for h in hits if h.memory.kind == kind][:limit]


# --------------------------------------------------------------------------
# Mock backend: TF-IDF cosine retrieval, fully deterministic
# --------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9$%./]+")
_STOPWORDS = frozenset(
    "a an the and or of to in on for with is are was were be been it its this "
    "that as at by from we our you your i he she they them his her their what "
    "when where which who whom how why do does did done have has had not no "
    "yes if then than so such into over under after before about between".split())


def _stem(token: str) -> str:
    """Light suffix normalization so 'chasing' matches 'chase' and
    'outcomes' matches 'outcome'. Deliberately conservative: short tokens
    and tickers/numbers pass through untouched."""
    if len(token) <= 4 or any(ch.isdigit() for ch in token):
        return token
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    # "$3,800" and "3800" must meet: drop thousands separators first.
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return [_stem(t.lstrip("$")) for t in _WORD.findall(text)
            if t not in _STOPWORDS and t.lstrip("$")]


class MockMemory(MemoryLayer):
    """TF-IDF cosine relevance over an in-process store.

    Deterministic: identical corpus + query always yields identical ranked
    results (score desc, then created_at asc, then id asc). Tag tokens are
    weighted double — a memory tagged ``avgo`` should outrank one that merely
    mentions AVGO in passing. Duplicate ids are rejected loudly instead of
    silently shadowing an earlier memory.
    """

    def __init__(self) -> None:
        self._memories: list[Memory] = []
        self._by_id: dict[str, Memory] = {}
        self._traces: list[DecisionTrace] = []
        self._trace_by_id: dict[str, DecisionTrace] = {}
        self._index_cache: tuple[list[Counter], dict[str, float]] | None = None

    def _index(self) -> tuple[list[Counter], dict[str, float]]:
        """TF-IDF index, cached and invalidated on every add."""
        if self._index_cache is None:
            docs: list[Counter] = []
            df: Counter = Counter()
            for m in self._memories:
                counts = Counter(tokenize(m.text))
                for tag in m.tags:                  # tags weigh double
                    for tok in tokenize(tag):
                        counts[tok] += 2
                docs.append(counts)
                df.update(counts.keys())
            n = len(self._memories)
            idf = {t: math.log((n + 1) / (c + 1)) + 1.0
                   for t, c in df.items()}
            self._index_cache = (docs, idf)
        return self._index_cache

    # -- writes ------------------------------------------------------------
    def add(self, memory: Memory) -> str:
        memory.validate()
        if memory.id in self._by_id:
            raise ValidationError(f"duplicate memory id {memory.id!r}")
        self._memories.append(memory)
        self._by_id[memory.id] = memory
        self._index_cache = None
        return memory.id

    def record_trace(self, trace: DecisionTrace) -> str:
        if trace.id in self._trace_by_id:
            raise ValidationError(f"duplicate trace id {trace.id!r}")
        self._traces.append(trace)
        self._trace_by_id[trace.id] = trace
        return trace.id

    # -- reads -------------------------------------------------------------
    def get(self, memory_id: str) -> Memory | None:
        return self._by_id.get(memory_id)

    def traces(self) -> list[DecisionTrace]:
        return list(self._traces)

    def trace(self, trace_id: str) -> DecisionTrace | None:
        return self._trace_by_id.get(trace_id)

    def all_memories(self) -> list[Memory]:
        return list(self._memories)

    def __len__(self) -> int:
        return len(self._memories)

    def search(self, query: str, limit: int = 5) -> list[Retrieved]:
        if not isinstance(query, str) or not query.strip():
            raise ValidationError("search query must be a non-empty string")
        if limit < 1:
            raise ValidationError("search limit must be >= 1")
        if not self._memories:
            return []

        docs, idf = self._index()
        n = len(self._memories)

        q_counts = Counter(tokenize(query))
        if not q_counts:
            return []
        q_vec = {t: c * idf.get(t, math.log(n + 1) + 1.0)
                 for t, c in q_counts.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scored: list[Retrieved] = []
        for memory, counts in zip(self._memories, docs):
            dot = sum(q_vec[t] * counts.get(t, 0) * idf.get(t, 1.0)
                      for t in q_vec)
            if dot <= 0:
                continue
            d_norm = math.sqrt(sum((c * idf.get(t, 1.0)) ** 2
                                   for t, c in counts.items())) or 1.0
            relevance = dot / (q_norm * d_norm)
            scored.append(Retrieved(memory, round(min(relevance, 1.0), 4)))

        scored.sort(key=lambda r: (-r.relevance, r.memory.created_at, r.memory.id))
        return scored[:limit]


# --------------------------------------------------------------------------
# Meko backend: MCP + REST, hardened
# --------------------------------------------------------------------------

# Transport seam: (url, payload_bytes, headers, timeout) -> (status, body_bytes)
Transport = Callable[[str, bytes, dict, float], tuple[int, bytes]]


def _urllib_transport(url: str, payload: bytes, headers: dict,
                      timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:          # 4xx/5xx still carry a body
        return exc.code, exc.read() if exc.fp else b""


def _parse_mcp_body(body: bytes) -> dict:
    """Parse a JSON body or an SSE stream's last ``data:`` JSON object.

    Streamable-HTTP MCP servers are allowed to answer either way; the
    JSON-RPC response we want is the final data event.
    """
    if not body:
        return {}
    text = body.decode("utf-8")
    stripped = text.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)
    data_lines = [ln[5:].strip() for ln in text.splitlines()
                  if ln.startswith("data:")]
    for line in reversed(data_lines):
        if line and line != "[DONE]":
            return json.loads(line)
    raise json.JSONDecodeError("no JSON object in MCP response", text, 0)


class MekoMemory(MemoryLayer):
    """Meko Cloud backend.

    Memory add/search and decision traces go through the MCP endpoint;
    datapack management uses the REST API. Requires MEKO_API_KEY
    (mko_tkn_..., from portal Settings -> API Keys) and MEKO_DATAPACK_ID.

    Hardening: per-request timeout, bounded retries with exponential
    backoff + jitter on transient failures only (network errors, 429, 5xx),
    immediate failure on permanent errors (401/403/400), and validation of
    every response envelope before anything is trusted.

    Live-verified against mcp.mekodata.ai (2026-12-14, 49 tools):
    every memory tool requires ``conversation_id`` (from
    ``conversation_create``) — without it the server returns
    ``{"error": "conversation_id_required"}`` as ordinary content with
    ``isError: false``, so in-band errors must be checked explicitly.
    ``memory_add`` takes ``text`` (not ``content``) and ``metadata`` as a
    JSON *string*; it returns ``{"results": [{"id": ...}]}``.
    ``memory_search`` returns ``{"results": [{"memory": ..., "score": ...,
    "metadata": {...}}]}`` and metadata (author/kind/tags/local_id)
    round-trips intact.
    """

    MCP_URL = "https://mcp.mekodata.ai/mcp"
    API_URL = "https://api.mekodata.ai/api/v1"
    RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})

    def __init__(self, api_key: str | None = None, datapack_id: str | None = None,
                 *, conversation_id: str | None = None,
                 agent_id: str = "financedesk",
                 timeout: float = 30.0, max_retries: int = 3,
                 backoff_base: float = 0.5,
                 transport: Transport | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 rng: random.Random | None = None) -> None:
        self.api_key = api_key or os.environ.get("MEKO_API_KEY", "")
        self.datapack_id = datapack_id or os.environ.get("MEKO_DATAPACK_ID", "")
        # Created lazily via conversation_create on first tool call unless
        # pinned here / via MEKO_CONVERSATION_ID (stable trace nesting).
        self.conversation_id = (conversation_id
                                or os.environ.get("MEKO_CONVERSATION_ID", ""))
        self.agent_id = agent_id
        if not self.api_key:
            raise MekoError(
                "MEKO_API_KEY not set — use MockMemory or register at cloud.mekodata.ai")
        if timeout <= 0:
            raise ValidationError("timeout must be positive")
        if max_retries < 0:
            raise ValidationError("max_retries must be >= 0")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._transport = transport or _urllib_transport
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._local_traces: list[DecisionTrace] = []
        self._local_by_id: dict[str, Memory] = {}

    # -- plumbing ----------------------------------------------------------
    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "financedesk/0.2.0",
            "Content-Type": "application/json",
            # Streamable-HTTP MCP servers may answer JSON or SSE.
            "Accept": "application/json, text/event-stream",
        }

    def _post_json(self, url: str, payload_obj: dict) -> dict:
        payload = json.dumps(payload_obj).encode()
        last_error: MekoError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                status, body = self._transport(url, payload, self._headers(),
                                               self.timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = MekoError(f"Meko unreachable: {exc}", retryable=True)
            else:
                if 200 <= status < 300:
                    try:
                        data = _parse_mcp_body(body)
                    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                        raise MekoError(
                            f"Meko returned non-JSON body (HTTP {status})",
                            status=status) from exc
                    if not isinstance(data, dict):
                        raise MekoError(
                            f"Meko returned unexpected payload type "
                            f"{type(data).__name__}", status=status)
                    return data
                retryable = status in self.RETRYABLE_STATUSES
                last_error = MekoError(
                    f"Meko HTTP {status}: {body[:200].decode('utf-8', 'replace')}",
                    retryable=retryable, status=status)
                if not retryable:
                    raise last_error
            if attempt < self.max_retries:
                delay = self.backoff_base * (2 ** attempt)
                delay += self._rng.uniform(0, delay * 0.25)   # jitter
                self._sleep(delay)
        assert last_error is not None
        raise last_error

    def _mcp_call_raw(self, tool: str, arguments: dict) -> dict:
        envelope = self._post_json(self.MCP_URL, {
            "jsonrpc": "2.0", "id": uuid.uuid4().hex[:8],
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        })
        if "error" in envelope and envelope["error"]:
            err = envelope["error"]
            message = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise MekoError(f"Meko MCP error in {tool}: {message}")
        result = envelope.get("result", envelope)
        if not isinstance(result, dict):
            raise MekoError(f"Meko MCP {tool} returned non-object result")
        # MCP tools/call wraps payloads: structuredContent, or a text
        # content block carrying JSON. Unwrap either to the plain dict.
        payload: dict | None = None
        if isinstance(result.get("structuredContent"), dict):
            payload = result["structuredContent"]
        else:
            content = result.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        try:
                            parsed = json.loads(block.get("text", ""))
                        except (json.JSONDecodeError, TypeError):
                            continue
                        if isinstance(parsed, dict):
                            payload = parsed
                            break
                        if isinstance(parsed, list):
                            payload = {"results": parsed}
                            break
        if payload is None:
            payload = result
        # Meko reports tool failures in-band: {"error": "...", "detail": ...}
        # as ordinary content with isError false. Never swallow that as an
        # empty success — that silently voided a whole seed run.
        if payload.get("error") or result.get("isError"):
            detail = payload.get("detail") or payload.get("message") or ""
            raise MekoError(
                f"Meko {tool} failed: {payload.get('error', 'isError')}"
                + (f" — {detail}" if detail else ""))
        return payload

    def _ensure_conversation(self) -> str:
        """Every Meko memory tool requires a conversation_id; create once."""
        if not self.conversation_id:
            if not self.datapack_id:
                raise MekoError(
                    "MEKO_DATAPACK_ID not set — conversation_create needs it")
            created = self._mcp_call_raw(
                "conversation_create", {"datapack_id": self.datapack_id})
            cid = created.get("id") or created.get("conversation_id")
            if not cid:
                raise MekoError(
                    f"conversation_create returned no id: {str(created)[:200]}")
            self.conversation_id = str(cid)
        return self.conversation_id

    def _mcp_call(self, tool: str, arguments: dict) -> dict:
        return self._mcp_call_raw(tool, {
            "datapack_id": self.datapack_id,
            "conversation_id": self._ensure_conversation(),
            **arguments,
        })

    def list_tools(self) -> list[str]:
        """Names of tools the live MCP endpoint actually exposes."""
        envelope = self._post_json(self.MCP_URL, {
            "jsonrpc": "2.0", "id": uuid.uuid4().hex[:8],
            "method": "tools/list", "params": {}})
        result = envelope.get("result", envelope)
        tools = result.get("tools", []) if isinstance(result, dict) else []
        return [str(t["name"]) for t in tools
                if isinstance(t, dict) and t.get("name")]

    def health_check(self) -> bool:
        """True if the MCP endpoint answers a tool-list request."""
        try:
            self._post_json(self.MCP_URL, {
                "jsonrpc": "2.0", "id": uuid.uuid4().hex[:8],
                "method": "tools/list", "params": {}})
            return True
        except MekoError:
            return False

    # -- interface ---------------------------------------------------------
    def add(self, memory: Memory) -> str:
        memory.validate()
        result = self._mcp_call("memory_add", {
            "text": memory.text,
            "agent_id": self.agent_id,
            # Live schema: metadata is a JSON string, not an object.
            "metadata": json.dumps(
                {"author": memory.author, "kind": memory.kind,
                 "tags": memory.tags, "local_id": memory.id}),
        })
        # Live shape: {"results": [{"id": ..., "memory": ..., "event": "ADD"}]}
        results = result.get("results")
        first = results[0] if isinstance(results, list) and results else {}
        remote_id = str((first.get("id") if isinstance(first, dict) else None)
                        or result.get("id") or memory.id)
        self._local_by_id[remote_id] = memory
        self._local_by_id[memory.id] = memory
        return remote_id

    def search(self, query: str, limit: int = 5) -> list[Retrieved]:
        if not isinstance(query, str) or not query.strip():
            raise ValidationError("search query must be a non-empty string")
        if limit < 1:
            raise ValidationError("search limit must be >= 1")
        # memory_search: hybrid vector+keyword, flat {"results": [...]}.
        # (context_search buckets per source; memory_search is the direct
        # fit for this interface.)
        result = self._mcp_call("memory_search", {
            "query": query, "limit": limit, "agent_id": self.agent_id})
        items = result.get("results", result.get("memories", []))
        if isinstance(items, dict):      # tolerate context_search buckets
            items = items.get("memory") or []
        if not isinstance(items, list):
            raise MekoError("Meko search returned non-list results")
        out: list[Retrieved] = []
        for item in items[:limit]:
            if not isinstance(item, dict):
                continue
            meta = item.get("metadata") or {}
            if isinstance(meta, str):    # metadata may arrive JSON-encoded
                try:
                    meta = json.loads(meta)
                except json.JSONDecodeError:
                    meta = {}
            # Live item shape: {"memory": text, "score": float, ...}
            text = item.get("memory") or item.get("content") or item.get("text") or ""
            if not text:
                continue
            try:
                relevance = float(item.get("score", item.get("relevance", 0.0)))
            except (TypeError, ValueError):
                relevance = 0.0
            memory = Memory(
                text=text,
                author=str(meta.get("author", "meko")),
                kind=str(meta.get("kind", "finding"))
                     if meta.get("kind") in MEMORY_KINDS else "finding",
                tags=[str(t) for t in meta.get("tags", [])],
                # Prefer our stable local id so ground-truth benchmark
                # recall and citations survive the remote round-trip.
                id=str(meta.get("local_id") or item.get("id")
                       or uuid.uuid4().hex[:12]))
            self._local_by_id[memory.id] = memory
            out.append(Retrieved(memory, max(0.0, min(relevance, 1.0))))
        out.sort(key=lambda r: -r.relevance)
        return out

    def record_trace(self, trace: DecisionTrace) -> str:
        self._local_traces.append(trace)
        self._mcp_call("memory_add", {
            "text": json.dumps(trace.to_dict()),
            "agent_id": self.agent_id,
            "metadata": json.dumps(
                {"author": trace.agent, "kind": "decision_trace",
                 "local_id": trace.id}),
        })
        return trace.id

    def traces(self) -> list[DecisionTrace]:
        return list(self._local_traces)

    def get(self, memory_id: str) -> Memory | None:
        return self._local_by_id.get(memory_id)

    def all_memories(self) -> list[Memory]:
        raise MekoError(
            "Meko is search-first; use search() instead of dumping the datapack")


def default_memory() -> MemoryLayer:
    """Meko if a key is configured, mock otherwise."""
    if os.environ.get("MEKO_API_KEY"):
        return MekoMemory()
    return MockMemory()


def seed_memories(memory: MemoryLayer, memories: Iterable[Memory]) -> list[str]:
    return [memory.add(m) for m in memories]
