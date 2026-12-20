"""Meko client tests: retries, backoff, error mapping, response validation.

All against an injected fake transport — no network, no API key. This is
the hardening proof: transient failures retry with backoff, permanent
failures fail fast, garbage responses are rejected, never trusted.
"""

import json
import random
import sys
import unittest
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from financedesk.errors import MekoError, ValidationError
from financedesk.memory import DecisionTrace, MekoMemory, Memory


class FakeTransport:
    """Scripted transport: pops (status, body) or raises, records calls."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def __call__(self, url, payload, headers, timeout):
        self.calls.append((url, json.loads(payload), headers, timeout))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        status, body = step
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        return status, body


def make_client(script, **kwargs):
    transport = FakeTransport(script)
    sleeps = []
    kwargs.setdefault("conversation_id", "conv-1")
    client = MekoMemory(api_key="mko_tkn_test", datapack_id="dp-1",
                        transport=transport, sleep=sleeps.append,
                        rng=random.Random(7), **kwargs)
    return client, transport, sleeps


# Live-verified memory_add success shape (2026-12-14).
OK_ADD = (200, {"result": {"content": [{"type": "text", "text": json.dumps(
    {"results": [{"id": "remote-1", "memory": "fact", "event": "ADD"}]})}],
    "isError": False}})


class TestConstruction(unittest.TestCase):
    def test_missing_key_raises(self):
        with self.assertRaises(MekoError):
            MekoMemory(api_key="", datapack_id="dp")

    def test_bad_timeout_and_retries(self):
        with self.assertRaises(ValidationError):
            make_client([], timeout=0)
        with self.assertRaises(ValidationError):
            make_client([], max_retries=-1)


class TestRetries(unittest.TestCase):
    def test_transient_500_retries_then_succeeds(self):
        client, transport, sleeps = make_client(
            [(500, "boom"), (503, "boom"), OK_ADD])
        remote = client.add(Memory(text="fact", author="research"))
        self.assertEqual(remote, "remote-1")
        self.assertEqual(len(transport.calls), 3)
        self.assertEqual(len(sleeps), 2)
        # Exponential backoff: second delay >= first base.
        self.assertGreaterEqual(sleeps[1], 0.5)

    def test_429_is_retryable(self):
        client, transport, _ = make_client([(429, "slow down"), OK_ADD])
        self.assertEqual(client.add(Memory(text="f", author="r")), "remote-1")
        self.assertEqual(len(transport.calls), 2)

    def test_network_error_retries(self):
        client, transport, _ = make_client(
            [urllib.error.URLError("dns"), OK_ADD])
        self.assertEqual(client.add(Memory(text="f", author="r")), "remote-1")
        self.assertEqual(len(transport.calls), 2)

    def test_retries_exhausted_raises_retryable(self):
        client, transport, _ = make_client(
            [(500, "x")] * 4, max_retries=3)
        with self.assertRaises(MekoError) as ctx:
            client.add(Memory(text="f", author="r"))
        self.assertTrue(ctx.exception.retryable)
        self.assertEqual(ctx.exception.status, 500)
        self.assertEqual(len(transport.calls), 4)

    def test_auth_failure_fails_fast_no_retry(self):
        client, transport, sleeps = make_client([(401, "bad key")])
        with self.assertRaises(MekoError) as ctx:
            client.add(Memory(text="f", author="r"))
        self.assertFalse(ctx.exception.retryable)
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(sleeps, [])

    def test_zero_retries_means_one_attempt(self):
        client, transport, _ = make_client([(500, "x")], max_retries=0)
        with self.assertRaises(MekoError):
            client.add(Memory(text="f", author="r"))
        self.assertEqual(len(transport.calls), 1)


class TestResponseValidation(unittest.TestCase):
    def test_non_json_body_rejected(self):
        client, _, _ = make_client([(200, "<html>not json</html>")])
        with self.assertRaises(MekoError):
            client.add(Memory(text="f", author="r"))

    def test_non_object_payload_rejected(self):
        client, _, _ = make_client([(200, [1, 2, 3])])
        with self.assertRaises(MekoError):
            client.add(Memory(text="f", author="r"))

    def test_mcp_error_envelope_raises(self):
        client, _, _ = make_client(
            [(200, {"error": {"code": -32602, "message": "bad datapack"}})])
        with self.assertRaises(MekoError) as ctx:
            client.add(Memory(text="f", author="r"))
        self.assertIn("bad datapack", str(ctx.exception))

    def test_search_parses_and_clamps(self):
        # Live memory_search item shape: {"memory": text, "score": float}.
        client, _, _ = make_client([(200, {"result": {"results": [
            {"id": "m1", "memory": "AVGO outlook raised",
             "score": 1.7,
             "metadata": {"author": "research", "kind": "finding",
                          "tags": ["avgo"]}},
            {"id": "m2", "memory": "", "score": 0.9},            # skipped
            {"id": "m3", "memory": "NVDA mistake", "score": "oops",
             "metadata": {"kind": "gossip"}},                    # kind fixed
            "not-a-dict",                                        # skipped
        ]}})])
        hits = client.search("avgo outlook", limit=5)
        self.assertEqual([h.memory.id for h in hits], ["m1", "m3"])
        self.assertEqual(hits[0].relevance, 1.0)       # clamped
        self.assertEqual(hits[1].relevance, 0.0)       # bad score -> 0
        self.assertEqual(hits[1].memory.kind, "finding")

    def test_search_non_list_results_rejected(self):
        client, _, _ = make_client(
            [(200, {"result": {"results": "nope"}})])
        with self.assertRaises(MekoError):
            client.search("avgo")

    def test_search_validates_input_before_network(self):
        client, transport, _ = make_client([])
        with self.assertRaises(ValidationError):
            client.search("  ")
        with self.assertRaises(ValidationError):
            client.search("avgo", limit=0)
        self.assertEqual(transport.calls, [])

    def test_add_validates_before_network(self):
        client, transport, _ = make_client([])
        with self.assertRaises(ValidationError):
            client.add(Memory(text="", author="r"))
        self.assertEqual(transport.calls, [])


class TestInterface(unittest.TestCase):
    def test_headers_carry_auth_and_user_agent(self):
        client, transport, _ = make_client([OK_ADD])
        client.add(Memory(text="f", author="r"))
        _, _, headers, timeout = transport.calls[0]
        self.assertEqual(headers["Authorization"], "Bearer mko_tkn_test")
        self.assertIn("financedesk", headers["User-Agent"])
        self.assertEqual(timeout, 30.0)

    def test_datapack_id_sent(self):
        client, transport, _ = make_client([OK_ADD])
        client.add(Memory(text="f", author="r"))
        _, payload, _, _ = transport.calls[0]
        self.assertEqual(payload["params"]["arguments"]["datapack_id"], "dp-1")

    def test_record_trace_stores_locally_and_remotely(self):
        client, transport, _ = make_client([OK_ADD])
        trace = DecisionTrace(question="q", agent="risk", retrieved_ids=[],
                              relevance_scores=[], reasoning="r",
                              answer="VETO")
        self.assertEqual(client.record_trace(trace), trace.id)
        self.assertEqual(client.traces(), [trace])
        sent = transport.calls[0][1]["params"]["arguments"]
        # Live schema: text field, metadata as a JSON string.
        self.assertEqual(json.loads(sent["metadata"])["kind"], "decision_trace")
        self.assertEqual(json.loads(sent["text"])["answer"], "VETO")

    def test_all_memories_refused_search_first(self):
        client, _, _ = make_client([])
        with self.assertRaises(MekoError):
            client.all_memories()

    def test_health_check_true_and_false(self):
        client, _, _ = make_client([(200, {"result": {"tools": []}})])
        self.assertTrue(client.health_check())
        client, _, _ = make_client([(401, "no")])
        self.assertFalse(client.health_check())


    def test_sse_body_and_content_wrapped_result_unwrapped(self):
        body = ('event: message\n'
                'data: {"result": {"content": [{"type": "text", '
                '"text": "{\\"id\\": \\"remote-sse\\"}"}]}}\n\n')
        client, _, _ = make_client([(200, body)])
        self.assertEqual(client.add(Memory(text="f", author="r")),
                         "remote-sse")

    def test_search_prefers_local_id_for_ground_truth(self):
        payload = {"result": {"results": [{
            "id": "remote-9", "content": "fact", "relevance": 0.9,
            "metadata": {"author": "research", "kind": "rule",
                         "tags": ["nvda"], "local_id": "local-9"}}]}}
        client, _, _ = make_client([(200, payload)])
        hits = client.search("fact")
        self.assertEqual(hits[0].memory.id, "local-9")
        self.assertEqual(hits[0].memory.kind, "rule")


class TestLiveShapes(unittest.TestCase):
    """Regression tests for the 2026-12-14 silent seed failure: Meko
    requires conversation_id on every memory tool and reports failures
    in-band ({"error": ...} content, isError false)."""

    def test_in_band_error_raises_not_empty_success(self):
        body = {"result": {"content": [{"type": "text", "text": json.dumps(
            {"error": "conversation_id_required",
             "detail": "Pass conversation_id from the stored chat."})}],
            "isError": False}}
        client, _, _ = make_client([(200, body)])
        with self.assertRaises(MekoError) as ctx:
            client.add(Memory(text="f", author="r"))
        self.assertIn("conversation_id_required", str(ctx.exception))

    def test_conversation_created_lazily_once(self):
        created = (200, {"result": {"content": [{"type": "text",
                   "text": json.dumps({"id": "conv-new"})}],
                   "isError": False}})
        client, transport, _ = make_client(
            [created, OK_ADD, OK_ADD], conversation_id="")
        client.add(Memory(text="f", author="r"))
        client.add(Memory(text="g", author="r"))
        tools = [c[1]["params"]["name"] for c in transport.calls]
        self.assertEqual(tools, ["conversation_create",
                                 "memory_add", "memory_add"])
        sent = transport.calls[1][1]["params"]["arguments"]
        self.assertEqual(sent["conversation_id"], "conv-new")
        self.assertEqual(sent["datapack_id"], "dp-1")

    def test_add_sends_text_and_json_string_metadata(self):
        client, transport, _ = make_client([OK_ADD])
        client.add(Memory(text="NVDA rule", author="risk", kind="rule",
                          tags=["nvda"], id="local-1"))
        sent = transport.calls[0][1]["params"]["arguments"]
        self.assertEqual(sent["text"], "NVDA rule")
        self.assertNotIn("content", sent)
        meta = json.loads(sent["metadata"])
        self.assertEqual(meta, {"author": "risk", "kind": "rule",
                                "tags": ["nvda"], "local_id": "local-1"})

    def test_search_uses_memory_search(self):
        client, transport, _ = make_client(
            [(200, {"result": {"results": []}})])
        self.assertEqual(client.search("nvda chase"), [])
        call = transport.calls[0][1]["params"]
        self.assertEqual(call["name"], "memory_search")
        self.assertEqual(call["arguments"]["conversation_id"], "conv-1")


if __name__ == "__main__":
    unittest.main()
