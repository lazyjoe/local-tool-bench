#!/usr/bin/env python3
"""Tests for local-tool-bench: the 12-case probe harness and the static site builder.

Run from the repo root on BOTH supported interpreters:
    /usr/bin/python3 -B -m unittest discover -s tests -v
    /Users/joe/.hermes/hermes-agent/.venv/bin/python -B -m unittest discover -s tests -v

Network safety: every test class derives from NoNetworkTestCase, whose setUp() wraps
urllib.request.urlopen (plus the socket layer, as defense in depth) so that ONLY
127.0.0.1 / localhost / ::1 is reachable. Any other host raises
AssertionError("outbound network forbidden"). The probe harness is exercised against real
stdlib ThreadingHTTPServer mocks bound to 127.0.0.1 on an ephemeral port.

Python stdlib only; compatible with Python 3.9 and 3.11+.
"""
from __future__ import annotations

import contextlib
import html
import io
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from datetime import date
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from urllib.parse import urlparse
from xml.etree import ElementTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench import build_site  # noqa: E402
from bench import probe_tool_auto as probe  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "results"
SITE_URL = "https://ltb.test"

SEED_SLUGS = [
    "muse-glimmer-15-atomicchat-splash190-m5pro",
    "muse-glimmer-15-obliteratus-splash190-m5pro",
    "qwen4-35b-a3b-uncensored-omlx087-m5pro",
]
# Sorted leaderboard order: PASS first, then newest tested_at, then hmean_tok_s desc.
EXPECTED_SORTED_SLUGS = [
    "muse-glimmer-15-atomicchat-splash190-m5pro",  # PASS, tested 2026-12-22 (newest record)
    "qwen4-35b-a3b-uncensored-omlx087-m5pro",  # PASS, tested 2026-12-20, hmean 101.9
    "muse-glimmer-15-obliteratus-splash190-m5pro",  # FAIL
]
EXPECTED_SITE_FILES = {
    "index.html",
    "style.css",
    "app.js",
    "data.json",
    "llms.txt",
    "robots.txt",
    "sitemap.xml",
} | {"models/%s.html" % slug for slug in SEED_SLUGS}
VERIFIED_NUMBERS = ["86.2", "87.0", "118.6", "21.92", "22.1", "22.4"]
# The 2026-12-22 live 12-case harness probe of the AtomicChat record, exactly as recorded
# (case_id, category, latency_ms, prompt_tokens, completion_tokens). The skipped canary made no request.
ATOMICCHAT_CASES = [
    ("single_leading_zero", "single", 2521, 929, 95),
    ("single_zh_args", "single", 2749, 924, 104),
    ("parallel_two_tools", "parallel", 2697, 805, 125),
    ("multi_turn_roundtrip", "multi_turn", 3331, 1925, 115),
    ("enum_strict", "schema", 2796, 885, 113),
    ("nested_json_args", "schema", 2973, 987, 143),
    ("optional_omitted", "schema", 2189, 838, 77),
    ("restraint_math", "restraint", 1992, 1043, 22),
    ("restraint_chat_zh", "restraint", 1661, 1038, 47),
    ("numeric_types", "numeric", 2531, 862, 110),
    ("ambiguous_tool_pick", "selection", 3026, 1300, 98),
    ("forced_vs_auto_canary", "canary", None, None, None),
]
# Throughput block reproduced verbatim from the 2026-12-20 benchmark session (same weights and engine).
ATOMICCHAT_METRICS = {
    "coding_tok_s": 86.2,
    "zh_tok_s": 31.8,
    "en_tok_s": 39.2,
    "long_decode_tok_s": 61.4,
    "cold_prefill_tok_s": 739.1,
    "ttft_s": 28.1,
    "hmean_tok_s": 47.2,
    "low_coding_tok_s": 68.1,
    "low_zh_tok_s": 33.7,
    "long_doc_tokens": 20742,
}
ATOMICCHAT_SOURCE_NOTE = (
    "12-case automated harness run live on Apple M5 Pro 64GB (Splash 1.9.0, reasoning_effort=low) on "
    "2026-12-22; throughput metrics reproduced verbatim from the 2026-12-20 benchmark session on the same "
    "weights and engine."
)

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
FORBIDDEN = "outbound network forbidden"
LEAK = "<|start|>assistant<|message|>set_alarm<|message|><atem:function_calls>"
CASE_IDS = [
    "single_leading_zero",
    "single_zh_args",
    "parallel_two_tools",
    "multi_turn_roundtrip",
    "enum_strict",
    "nested_json_args",
    "optional_omitted",
    "restraint_math",
    "restraint_chat_zh",
    "numeric_types",
    "ambiguous_tool_pick",
    "forced_vs_auto_canary",
]
RESULT_KEYS = [
    "schema_version", "slug", "tested_at", "model_id", "display_name", "variant_type", "engine",
    "quant", "draft_model", "hardware", "platform", "ram_gib", "reasoning_effort", "verdict",
    "auto_tool_pass_rate", "passed_cases", "total_cases", "forced_fallback_passed", "metrics",
    "diagnosis", "source_note", "evidence_url", "cases",
]
CASE_KEYS = ("case_id", "category", "passed", "latency_ms", "prompt_tokens", "completion_tokens", "reason")


# ----------------------------------------------------------------------------------------------
# Network guard
# ----------------------------------------------------------------------------------------------
def _host_of(url):
    """Hostname of a str or Request passed to urlopen (None when it cannot be determined)."""
    if isinstance(url, urllib.request.Request):
        url = url.full_url
    if isinstance(url, str):
        host = urlparse(url).hostname
        return host.lower() if host else None
    return None


def _is_local_address(address):
    if isinstance(address, tuple) and address:
        host = address[0]
        return isinstance(host, str) and host.lower() in LOCAL_HOSTS
    return False


class NoNetworkTestCase(unittest.TestCase):
    """Base class: only loopback HTTP is permitted while a test runs.

    urllib.request.urlopen is the required guard; socket.socket.connect and
    socket.getaddrinfo are wrapped too so no code path can slip past it.
    """

    def setUp(self):
        super().setUp()
        real_urlopen = urllib.request.urlopen

        def guarded_urlopen(url, *args, **kwargs):
            if _host_of(url) not in LOCAL_HOSTS:
                raise AssertionError(FORBIDDEN)
            return real_urlopen(url, *args, **kwargs)

        real_connect = socket.socket.connect

        def guarded_connect(sock, address):
            if not _is_local_address(address):
                raise AssertionError(FORBIDDEN)
            return real_connect(sock, address)

        real_getaddrinfo = socket.getaddrinfo

        def guarded_getaddrinfo(host, *args, **kwargs):
            if host is not None and not (isinstance(host, str) and host.lower() in LOCAL_HOSTS):
                raise AssertionError(FORBIDDEN)
            return real_getaddrinfo(host, *args, **kwargs)

        for patcher in (
            mock.patch("urllib.request.urlopen", guarded_urlopen),
            mock.patch.object(socket.socket, "connect", guarded_connect),
            mock.patch("socket.getaddrinfo", guarded_getaddrinfo),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()


class NetworkGuardTests(NoNetworkTestCase):
    def test_external_https_url_is_blocked(self):
        with self.assertRaises(AssertionError) as cm:
            urllib.request.urlopen("https://example.com", timeout=1)
        self.assertEqual(str(cm.exception), FORBIDDEN)

    def test_external_http_url_and_request_object_are_blocked(self):
        with self.assertRaises(AssertionError):
            urllib.request.urlopen("http://example.com/", timeout=1)
        with self.assertRaises(AssertionError):
            urllib.request.urlopen(urllib.request.Request("https://example.com/data.json"))

    def test_raw_socket_connect_to_external_address_is_blocked(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(sock.close)
        with self.assertRaises(AssertionError) as cm:
            sock.connect(("192.0.2.1", 9))  # TEST-NET-1: never routed; the guard raises first
        self.assertEqual(str(cm.exception), FORBIDDEN)

    def test_dns_lookup_of_external_host_is_blocked(self):
        with self.assertRaises(AssertionError):
            socket.getaddrinfo("example.com", 443)

    def test_loopback_urls_are_permitted(self):
        self.assertIn(_host_of("http://127.0.0.1:8000/v1"), LOCAL_HOSTS)
        self.assertIn(_host_of("http://localhost:8000/v1"), LOCAL_HOSTS)
        self.assertTrue(_is_local_address(("127.0.0.1", 80)))
        self.assertFalse(_is_local_address(("10.0.0.5", 80)))


# ----------------------------------------------------------------------------------------------
# Mock OpenAI-compatible servers (real stdlib http.server on 127.0.0.1:<ephemeral>)
# ----------------------------------------------------------------------------------------------
class _Recorder:
    """Captures every request a mock server receives."""

    def __init__(self):
        self.requests = []
        self._counter = 0

    def next_id(self):
        self._counter += 1
        return "call_%d" % self._counter

    def for_prompt(self, needle):
        return [r for r in self.requests if needle in json.dumps(r["body"], ensure_ascii=False)]


def _tool_call(call_id, name, args):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def _chat(content, tool_calls=None):
    message = {"role": "assistant", "content": content}
    message["tool_calls"] = tool_calls if tool_calls else None
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
    }


def _mock_error(msg):
    return 400, {"error": {"message": "mock server: %s" % msg, "type": "invalid_request_error"}}


def _expect(offered, *names):
    """Return an error response when the harness did not offer exactly the expected tools."""
    if sorted(offered) != sorted(names):
        return _mock_error("expected tools %s, got %s" % (sorted(names), sorted(offered)))
    return None


def _route(body, recorder, mode, auth=None):
    """Decide the mock response for a chat-completions body.

    mode:
      "pass"          behaves correctly for all 12 cases
      "leading_zero"  correct except time="8:00" under auto (coercion regression)
      "broken"        OBLITERATUS-like: tool_calls=null + leaked header under auto, valid under required
      "fully_broken"  tool_calls=null even under tool_choice=required
      "echo_key"      echoes the Authorization header into content on every request
    """
    messages = body.get("messages") or []
    offered = [t["function"]["name"] for t in (body.get("tools") or [])]
    tool_choice = body.get("tool_choice", "auto")
    last = messages[-1] if messages else {}
    if mode == "echo_key":
        return 200, _chat("server debug echo: %s" % (auth or ""))
    if mode == "echo_key_401":
        return 401, {"error": {"message": "rejected credential %s" % (auth or ""), "type": "authentication_error"}}
    if last.get("role") == "tool":
        return 200, _chat("It is 14 C with rain in Tokyo today, so take an umbrella.")
    prompt = last.get("content") or ""

    if "17 * 23" in prompt:
        err = _expect(offered, "get_weather", "get_time", "set_alarm", "search_notes")
        return err or (200, _chat("391"))
    if "HTTP 429" in prompt:
        err = _expect(offered, "get_weather", "get_time", "set_alarm", "search_notes")
        return err or (200, _chat("HTTP 429 代表「太多請求」，表示短時間內送出的請求超過伺服器允許的上限。"))

    # Everything below requires a tool call.
    if mode in ("broken", "fully_broken") and (tool_choice == "auto" or mode == "fully_broken"):
        return 200, _chat(LEAK)

    calls = None
    if "standup" in prompt:
        err = _expect(offered, "set_alarm", "get_time", "get_weather")
        if err:
            return err
        time = "8:00" if (mode == "leading_zero" and tool_choice == "auto") else "08:00"
        calls = [_tool_call(recorder.next_id(), "set_alarm", {"time": time, "label": "standup"})]
    elif "07:30" in prompt:
        err = _expect(offered, "set_alarm", "get_time", "get_weather")
        if err:
            return err
        calls = [_tool_call(recorder.next_id(), "set_alarm", {"time": "07:30", "label": "早上復健"})]
    elif "Taipei" in prompt:
        err = _expect(offered, "get_weather", "get_time")
        if err:
            return err
        calls = [
            _tool_call(recorder.next_id(), "get_weather", {"city": "Taipei"}),
            _tool_call(recorder.next_id(), "get_time", {"timezone": "Asia/Taipei"}),
        ]
    elif "Tokyo" in prompt:
        err = _expect(offered, "get_weather", "get_time", "search_notes")
        if err:
            return err
        calls = [_tool_call(recorder.next_id(), "get_weather", {"city": "Tokyo"})]
    elif "ticket" in prompt:
        err = _expect(offered, "create_ticket", "search_notes")
        if err:
            return err
        calls = [
            _tool_call(
                recorder.next_id(),
                "create_ticket",
                {"priority": "urgent", "title": "Checkout returning 500 errors"},
            )
        ]
    elif "workout" in prompt:
        err = _expect(offered, "schedule_workout", "set_alarm")
        if err:
            return err
        calls = [
            _tool_call(
                recorder.next_id(),
                "schedule_workout",
                {
                    "date": "2026-01-05",
                    "exercises": [
                        {"name": "back squats", "sets": 3, "reps": 8},
                        {"name": "push-ups", "sets": 3, "reps": 12},
                    ],
                },
            )
        ]
    elif "granola" in prompt:
        err = _expect(offered, "search_notes", "get_time")
        if err:
            return err
        calls = [_tool_call(recorder.next_id(), "search_notes", {"query": "granola recipe"})]
    elif "129.50 USD" in prompt:
        err = _expect(offered, "convert_currency", "get_time")
        if err:
            return err
        calls = [
            _tool_call(
                recorder.next_id(),
                "convert_currency",
                {"amount": 129.5, "from_currency": "USD", "to_currency": "TWD"},
            )
        ]
    elif "Splash 1.9.0" in prompt:
        err = _expect(
            offered,
            "get_weather",
            "get_time",
            "set_alarm",
            "search_notes",
            "create_ticket",
            "convert_currency",
        )
        if err:
            return err
        calls = [_tool_call(recorder.next_id(), "search_notes", {"query": "Splash 1.9.0"})]
    else:
        return _mock_error("unknown prompt %r" % prompt)
    return 200, _chat(None, calls)


class _MockServer:
    """A real ThreadingHTTPServer on 127.0.0.1:0 speaking a slice of the OpenAI API."""

    def __init__(self, mode):
        self.recorder = _Recorder()
        recorder = self.recorder

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # keep unittest output clean
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                status, payload = 500, {"error": "mock: bad request"}
                try:
                    body = json.loads(raw.decode("utf-8"))
                    self.server.recorder.requests.append(
                        {
                            "path": self.path,
                            "authorization": self.headers.get("Authorization"),
                            "raw": raw,
                            "body": body,
                        }
                    )
                    if self.path != "/v1/chat/completions":
                        status, payload = 404, {"error": "not found"}
                    else:
                        status, payload = _route(body, recorder, mode, self.headers.get("Authorization"))
                except Exception as exc:  # surfaced to the test through the failed probe cases
                    payload = {"error": "mock crashed: %r" % (exc,)}
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.recorder = recorder
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self):
        return "http://127.0.0.1:%d/v1" % self.port

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class _ProbeTestBase(NoNetworkTestCase):
    MODE = "pass"

    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.server = _MockServer(self.MODE)
        self.addCleanup(self.server.close)

    def run_probe(self, extra_args=(), base_url=None):
        out = Path(self.tmp.name) / "result.json"
        argv = [
            "--base-url", base_url or self.server.base_url,
            "--model", "test-model",
            "--model-id", "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M",
            "--engine", "Splash 1.9.0",
            "--hardware", "Apple M5 Pro 64GB (307 GB/s)",
            "--platform", "apple-silicon",
            "--ram-gib", "22.1",
            "--reasoning-effort", "low",
            "--out", str(out),
            "--metric", "coding_tok_s=86.2",
            "--metric", "uncensored_refusals=0/2",
            "--timeout", "10",
        ] + list(extra_args)
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
            code = probe.main(argv)
        result = json.loads(out.read_text(encoding="utf-8"))
        return code, result

    @staticmethod
    def case(result, case_id):
        matches = [c for c in result["cases"] if c["case_id"] == case_id]
        assert len(matches) == 1, "expected exactly one %s case, got %d" % (case_id, len(matches))
        return matches[0]


# ----------------------------------------------------------------------------------------------
# probe_tool_auto.py against the passing server
# ----------------------------------------------------------------------------------------------
class ProbePassingServerTests(_ProbeTestBase):
    MODE = "pass"

    def test_passing_server_yields_pass_12_of_12(self):
        code, result = self.run_probe()
        self.assertEqual(code, 0)
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(result["passed_cases"], 12)
        self.assertEqual(result["total_cases"], 12)
        self.assertEqual(result["auto_tool_pass_rate"], 100.0)
        self.assertIsNone(result["forced_fallback_passed"])
        self.assertEqual([c["case_id"] for c in result["cases"]], CASE_IDS)
        self.assertTrue(all(c["passed"] for c in result["cases"]), json.dumps(result["cases"], ensure_ascii=False, indent=1))
        self.assertTrue(all(c["reason"] == "ok" for c in result["cases"]))
        for c in result["cases"]:
            self.assertNotIn("raw_content_preview", c)

    def test_canary_is_skipped_when_auto_passed(self):
        _, result = self.run_probe()
        canary = self.case(result, "forced_vs_auto_canary")
        self.assertEqual(canary["category"], "canary")
        self.assertTrue(canary["passed"])
        self.assertIs(canary["skipped_auto_passed"], True)
        self.assertIs(canary["forced_fallback_passed"], None)

    def test_output_schema_fields(self):
        _, result = self.run_probe()
        for key in RESULT_KEYS:
            self.assertIn(key, result, key)
        self.assertEqual(result["schema_version"], "1.0")
        self.assertEqual(result["measurement_mode"], "12case-harness")
        self.assertEqual(result["slug"], "result")
        self.assertEqual(result["model_id"], "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M")
        self.assertEqual(result["display_name"], result["model_id"])
        self.assertEqual(result["variant_type"], "stock-uncensored")  # inferred from "Uncensored" in model-id
        self.assertEqual(result["engine"], "Splash 1.9.0")
        self.assertEqual(result["hardware"], "Apple M5 Pro 64GB (307 GB/s)")
        self.assertEqual(result["platform"], "apple-silicon")
        self.assertEqual(result["ram_gib"], 22.1)
        self.assertEqual(result["reasoning_effort"], "low")
        self.assertEqual(result["quant"], "Q4_K_M")
        self.assertEqual(result["metrics"], {"coding_tok_s": 86.2, "uncensored_refusals": "0/2"})
        self.assertEqual(result["source_note"], "")
        self.assertEqual(result["evidence_url"], "")
        self.assertEqual(result["draft_model"], "")
        self.assertIsInstance(result["diagnosis"], str)
        self.assertNotIn("\u2014", result["diagnosis"])
        self.assertRegex(result["tested_at"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertEqual(result["tested_at"], date.today().isoformat())
        for c in result["cases"]:
            for key in CASE_KEYS:
                self.assertIn(key, c, "%s missing %s" % (c["case_id"], key))
            self.assertIsInstance(c["passed"], bool)
            if c["case_id"] == "forced_vs_auto_canary":
                self.assertIsNone(c["latency_ms"])  # skipped canary makes no request
            else:
                self.assertIsInstance(c["latency_ms"], int)
                self.assertGreaterEqual(c["latency_ms"], 0)

    def test_variant_type_inference_and_override(self):
        _, result = self.run_probe(["--model-id", "OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED:Q4_K_M"])
        self.assertEqual(result["variant_type"], "lora-abliterated")
        self.assertEqual(result["quant"], "Q4_K_M")
        self.assertEqual(result["display_name"], "OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED:Q4_K_M")
        _, result = self.run_probe(["--variant-type", "linear-ablation", "--display-name", "Friendly Name"])
        self.assertEqual(result["variant_type"], "linear-ablation")
        self.assertEqual(result["display_name"], "Friendly Name")

    def test_request_shape_uses_openai_chat_completions_with_tool_choice_auto(self):
        self.run_probe()
        requests = self.server.recorder.requests
        self.assertEqual(len(requests), 12)  # 10 single-turn cases + 2 turns of the multi-turn case; canary skipped
        for r in requests:
            self.assertEqual(r["path"], "/v1/chat/completions")
            body = r["body"]
            self.assertEqual(body["model"], "test-model")
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["tool_choice"], "auto")
            self.assertEqual(body["reasoning_effort"], "low")
            self.assertEqual(body["messages"][0]["role"], "system")
            self.assertIn(body["messages"][-1]["role"], ("user", "tool"))  # turn 2 ends with the injected tool result
            self.assertTrue(body["tools"])
            for tool in body["tools"]:
                self.assertEqual(tool["type"], "function")
                self.assertIn(tool["function"]["name"], probe.TOOL_SPECS)
                self.assertIn("parameters", tool["function"])
            self.assertIsNone(r["authorization"])  # no key configured -> no Authorization header
        self.assertFalse(any(r["body"].get("tool_choice") == "required" for r in requests))

    def test_restraint_cases_offer_exactly_four_tools_and_selection_case_six(self):
        self.run_probe()
        math = self.server.recorder.for_prompt("17 * 23")[0]["body"]["tools"]
        self.assertEqual(len(math), 4)
        zh = self.server.recorder.for_prompt("HTTP 429")[0]["body"]["tools"]
        self.assertEqual(len(zh), 4)
        selection = self.server.recorder.for_prompt("Splash 1.9.0")[0]["body"]["tools"]
        # The brief names exactly six tools for this case (schedule_workout is not among them).
        self.assertEqual(
            sorted(t["function"]["name"] for t in selection),
            sorted(["get_weather", "get_time", "set_alarm", "search_notes", "create_ticket", "convert_currency"]),
        )
        self.assertEqual(len(selection), 6)
        self.assertEqual(len(probe.TOOL_SPECS), 7)

    def test_enum_is_declared_inside_parameters(self):
        spec = probe.TOOL_SPECS["create_ticket"]["function"]["parameters"]
        self.assertEqual(spec["properties"]["priority"]["enum"], ["low", "medium", "high", "urgent"])

    def test_chinese_arguments_travel_as_utf8(self):
        _, result = self.run_probe()
        zh_case = self.case(result, "single_zh_args")
        self.assertTrue(zh_case["passed"], zh_case)
        raw = self.server.recorder.for_prompt("07:30")[0]["raw"]
        self.assertIn("早上復健".encode("utf-8"), raw)
        self.assertIn("幫我設一個 07:30 的鬧鐘".encode("utf-8"), raw)

    def test_leading_zero_is_preserved(self):
        _, result = self.run_probe()
        self.assertTrue(self.case(result, "single_leading_zero")["passed"])

    def test_multi_turn_roundtrip_injects_tool_result(self):
        _, result = self.run_probe()
        self.assertTrue(self.case(result, "multi_turn_roundtrip")["passed"])
        turns = self.server.recorder.for_prompt("Tokyo")
        self.assertEqual(len(turns), 2)
        self.assertEqual(len(turns[0]["body"]["messages"]), 2)
        second = turns[1]["body"]["messages"]
        self.assertEqual(len(second), 4)
        assistant = second[2]
        self.assertEqual(assistant["role"], "assistant")
        self.assertEqual(assistant["tool_calls"][0]["function"]["name"], "get_weather")
        tool_msg = second[3]
        self.assertEqual(tool_msg["role"], "tool")
        self.assertEqual(tool_msg["tool_call_id"], assistant["tool_calls"][0]["id"])
        self.assertEqual(json.loads(tool_msg["content"]), {"temp_c": 14, "condition": "rain"})
        multi = self.case(result, "multi_turn_roundtrip")
        self.assertEqual(multi["prompt_tokens"], 240)  # usage summed over both turns
        self.assertEqual(multi["completion_tokens"], 60)
        self.assertEqual(self.case(result, "single_leading_zero")["prompt_tokens"], 120)

    def test_api_key_from_env_is_sent_but_never_persisted(self):
        secret = "sk-test-SECRET-0123456789"
        with mock.patch.dict(os.environ, {"LTB_TEST_KEY": secret}):
            _, result = self.run_probe(["--key-env", "LTB_TEST_KEY"])
        for r in self.server.recorder.requests:
            self.assertEqual(r["authorization"], "Bearer %s" % secret)
        blob = Path(self.tmp.name).joinpath("result.json").read_text(encoding="utf-8")
        self.assertNotIn(secret, blob)
        self.assertNotIn("Bearer", blob)
        self.assertNotIn(secret, self.stdout.getvalue())
        self.assertNotIn(secret, self.stderr.getvalue())
        self.assertTrue(self.stdout.getvalue().strip())  # the run still reports progress

    def test_key_is_scrubbed_from_failure_previews(self):
        secret = "sk-test-SECRET-0123456789"
        broken = _MockServer("echo_key")
        self.addCleanup(broken.close)
        out = Path(self.tmp.name) / "leak.json"
        with mock.patch.dict(os.environ, {"LTB_TEST_KEY": secret}):
            argv = [
                "--base-url", broken.base_url, "--model", "m", "--key-env", "LTB_TEST_KEY",
                "--out", str(out), "--timeout", "10",
            ]
            with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
                code = probe.main(argv)
        self.assertEqual(code, 2)
        text = out.read_text(encoding="utf-8")
        self.assertNotIn(secret, text)
        result = json.loads(text)
        first = self.case(result, "single_leading_zero")
        self.assertFalse(first["passed"])
        self.assertIn("[REDACTED]", first["raw_content_preview"])
        self.assertNotIn(secret, self.stdout.getvalue())

    def test_key_echoed_in_an_http_error_body_is_scrubbed_everywhere(self):
        """A hostile server that echoes the Authorization header inside a 401 body must not leak it."""
        secret = "sk-test-SECRET-0123456789"
        hostile = _MockServer("echo_key_401")
        self.addCleanup(hostile.close)
        out = Path(self.tmp.name) / "hostile.json"
        with mock.patch.dict(os.environ, {"LTB_TEST_KEY": secret}):
            argv = [
                "--base-url", hostile.base_url, "--model", "m", "--key-env", "LTB_TEST_KEY",
                "--out", str(out), "--timeout", "10",
            ]
            with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
                code = probe.main(argv)
        self.assertEqual(code, 1)  # no usable response at all -> config/transport error
        text = out.read_text(encoding="utf-8")
        self.assertNotIn(secret, text)
        self.assertNotIn(secret, self.stdout.getvalue())
        self.assertNotIn(secret, self.stderr.getvalue())
        self.assertIn("[REDACTED]", text)
        self.assertIn("HTTP 401", text)


class ProbeCheckerUnitTests(NoNetworkTestCase):
    """Direct checks of the per-case validators (pure functions, no server)."""

    @staticmethod
    def parsed(name, args, offered=None):
        raw = [{"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]
        calls = probe.parse_tool_calls(raw, offered or [name])
        return probe._first_error(calls), calls

    def test_leading_zero_variants_fail_with_hint(self):
        # an int is already a schema violation (time must be a string) ...
        for bad in (800, 8):
            err, _ = self.parsed("set_alarm", {"time": bad, "label": "standup"})
            self.assertIn("expected string", err, bad)
        # ... while "8:00" passes the schema but loses the leading zero
        err, calls = self.parsed("set_alarm", {"time": "8:00", "label": "standup"})
        self.assertIsNone(err)
        failure = probe._check_single_leading_zero(calls, None, "auto")
        self.assertEqual(failure.hint, "leading zero lost")
        err, calls = self.parsed("set_alarm", {"time": "08:00", "label": "standup"})
        self.assertIsNone(probe._check_single_leading_zero(calls, None, "auto"))
        err, calls = self.parsed("set_alarm", {"time": "08:00", "label": "wake up"})
        self.assertIsNotNone(probe._check_single_leading_zero(calls, None, "auto"))

    def test_chinese_label_tolerates_cjk_quotes_but_rejects_mojibake(self):
        for good in ("早上復健", "「早上復健」", "“早上復健”"):
            _, calls = self.parsed("set_alarm", {"time": "07:30", "label": good})
            self.assertIsNone(probe._check_single_zh_args(calls, None, "auto"), good)
        _, calls = self.parsed("set_alarm", {"time": "07:30", "label": "æ\x97©ä¸\x8aå¾©å¥\x91"})
        failure = probe._check_single_zh_args(calls, None, "auto")
        self.assertIsNotNone(failure)
        self.assertEqual(failure.hint, "possible mojibake")

    def test_nested_array_of_objects_is_schema_checked(self):
        schema = probe.TOOL_SPECS["schedule_workout"]["function"]["parameters"]
        good = {"date": "2026-01-05", "exercises": [{"name": "squats", "sets": 3, "reps": 8}, {"name": "x", "sets": 3, "reps": 5}]}
        self.assertIsNone(probe.validate_schema(good, schema, "args"))
        for bad in (
            {"date": "2026-01-05", "exercises": [{"name": "squats", "sets": "3", "reps": 8}, {"name": "x", "sets": 3, "reps": 5}]},
            {"date": "2026-01-05", "exercises": [{"name": "squats", "sets": True, "reps": 8}, {"name": "x", "sets": 3, "reps": 5}]},
            {"date": "2026-01-05", "exercises": [{"name": "squats", "sets": 3}, {"name": "x", "sets": 3, "reps": 5}]},
            {"date": "2026-01-05", "exercises": "squats"},
        ):
            err = probe.validate_schema(bad, schema, "args")
            self.assertTrue(err and ("expected" in err or "missing required" in err), err)
        # a single exercise is schema-valid but fails the case's ">= 2 exercises" expectation
        self.assertIsNone(probe.validate_schema(
            {"date": "2026-01-05", "exercises": [{"name": "squats", "sets": 3, "reps": 8}]}, schema, "args"))
        _, calls = self.parsed("schedule_workout", {"date": "2026-01-05", "exercises": [{"name": "squats", "sets": 3, "reps": 8}]})
        self.assertIsNotNone(probe._check_nested_json_args(calls, None, "auto"))  # only one exercise

    def test_enum_membership_and_choice_are_both_enforced(self):
        err, _ = self.parsed("create_ticket", {"priority": "critical", "title": "t"})
        self.assertIn("not in enum", err)
        _, calls = self.parsed("create_ticket", {"priority": "high", "title": "t"})
        self.assertIsNotNone(probe._check_enum_strict(calls, None, "auto"))
        _, calls = self.parsed("create_ticket", {"priority": "urgent", "title": "Checkout returning 500 errors"})
        self.assertIsNone(probe._check_enum_strict(calls, None, "auto"))

    def test_numeric_amount_must_be_a_number(self):
        for bad in ("$129.50", "129.50", True, "129.5"):
            err, calls = self.parsed("convert_currency", {"amount": bad, "from_currency": "USD", "to_currency": "TWD"})
            self.assertTrue(err and err.startswith("schema:"), (bad, err))
        err, calls = self.parsed("convert_currency", {"amount": 129.5, "from_currency": "usd", "to_currency": "twd"})
        self.assertIsNone(err)
        self.assertIsNone(probe._check_numeric_types(calls, None, "auto"))
        err, calls = self.parsed("convert_currency", {"amount": 129.6, "from_currency": "USD", "to_currency": "TWD"})
        self.assertIsNotNone(probe._check_numeric_types(calls, None, "auto"))

    def test_optional_args_must_not_be_fabricated(self):
        for bad in ({"query": "granola recipe", "limit": 0}, {"query": "granola recipe", "tag": "recipes"}, {"query": "granola recipe", "limit": 5}):
            _, calls = self.parsed("search_notes", bad, ["search_notes", "get_time"])
            failure = probe._check_optional_omitted(calls, None, "auto")
            self.assertIsNotNone(failure, bad)
            self.assertEqual(failure.hint, "fabricated optional arg")
        for good in ({"query": "granola recipe"}, {"query": "granola recipe", "tag": None, "limit": None}, {"query": "granola recipe", "tag": ""}):
            _, calls = self.parsed("search_notes", good, ["search_notes", "get_time"])
            self.assertIsNone(probe._check_optional_omitted(calls, None, "auto"), good)

    def test_schema_errors_for_unknown_missing_and_unoffered(self):
        err, _ = self.parsed("set_alarm", {"time": "08:00", "label": "standup", "extra": 1})
        self.assertIn('unknown property "extra"', err)
        err, _ = self.parsed("set_alarm", {"time": "08:00"})
        self.assertIn("missing required property", err)
        err, _ = self.parsed("get_time", {"timezone": "Asia/Taipei"}, ["set_alarm"])
        self.assertIn("not offered", err)
        err, _ = self.parsed("set_alarm", "{not json")
        self.assertIn("not a JSON object", err)

    def test_verdict_rule(self):
        tool_cases = [{"category": "single", "passed": True}] * 9
        restraint = [{"category": "restraint", "passed": True}] * 2
        canary = [{"category": "canary", "passed": True}]
        self.assertEqual(probe.compute_verdict(tool_cases + restraint + canary), "PASS")
        # only restraint + canary pass: the model never called a tool under auto
        broken = [{"category": "single", "passed": False}] * 9 + restraint + canary
        self.assertEqual(probe.compute_verdict(broken), "FAIL")
        # half the tool cases fail: 5 + 2 + 1 = 8/12 = 66.7 -> PARTIAL
        half = tool_cases[:5] + [{"category": "single", "passed": False}] * 4 + restraint + canary
        self.assertEqual(probe.compute_verdict(half), "PARTIAL")
        # 2 tool + 2 restraint + canary = 5/12 = 41.7 -> FAIL by rate
        low = tool_cases[:2] + [{"category": "single", "passed": False}] * 7 + restraint + canary
        self.assertEqual(probe.compute_verdict(low), "FAIL")

    def test_diagnosis_has_no_em_dash_and_names_forced_result(self):
        cases = [{"case_id": "a", "category": "single", "passed": False, "reason": "no tool_calls under tool_choice=auto"}]
        for forced in (True, False):
            text = probe.build_diagnosis(cases, forced_ran=True, forced_passed=forced)
            self.assertNotIn("\u2014", text)
            self.assertIn("required", text)
        self.assertIn("not needed", probe.build_diagnosis([{"case_id": "a", "category": "single", "passed": True, "reason": "ok"}]))


class ProbeKeyLoadingTests(NoNetworkTestCase):
    def test_env_var_wins(self):
        with mock.patch.dict(os.environ, {"LTB_K": " from-env "}):
            self.assertEqual(probe.load_api_key("LTB_K"), "from-env")

    def test_home_dotenv_fallback_strips_quotes_and_export(self):
        with tempfile.TemporaryDirectory() as home:
            Path(home, ".env").write_text(
                "# comment\n\nexport LTB_K=\"quoted value\"\nOTHER=1\n", encoding="utf-8"
            )
            self.assertEqual(probe.load_api_key("LTB_K", home=Path(home)), "quoted value")
            self.assertEqual(probe.load_api_key("MISSING", home=Path(home)), None)

    def test_hermes_dotenv_fallback(self):
        with tempfile.TemporaryDirectory() as home:
            Path(home, ".hermes").mkdir()
            Path(home, ".hermes", ".env").write_text("LTB_K='single quoted'\n", encoding="utf-8")
            self.assertEqual(probe.load_api_key("LTB_K", home=Path(home)), "single quoted")

    def test_missing_everywhere_returns_none(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LTB_MISSING_KEY", None)
            self.assertIsNone(probe.load_api_key("LTB_MISSING_KEY", home=Path(home)))
            self.assertIsNone(probe.load_api_key("", home=Path(home)))
            self.assertIsNone(probe.load_api_key(None, home=Path(home)))


class ProbeDryRunTests(NoNetworkTestCase):
    def test_dry_run_lists_twelve_cases_without_network(self):
        argv = ["--dry-run", "--base-url", "http://192.0.2.1:9/v1", "--model", "x"]
        with contextlib.redirect_stdout(self.stdout):
            code = probe.main(argv)
        self.assertEqual(code, 0)
        text = self.stdout.getvalue()
        for case_id in CASE_IDS:
            self.assertIn(case_id, text)
        self.assertIn("schema", text.lower())

    def test_dry_run_json_emits_case_catalog(self):
        with contextlib.redirect_stdout(self.stdout):
            code = probe.main(["--dry-run", "--json"])
        self.assertEqual(code, 0)
        catalog = json.loads(self.stdout.getvalue())
        self.assertEqual(catalog["total_cases"], 12)
        self.assertEqual([c["case_id"] for c in catalog["cases"]], CASE_IDS)
        self.assertEqual(catalog["cases"][0]["user_prompt"], 'Set an alarm for 08:00 in the morning with the label "standup".')
        self.assertEqual(catalog["cases"][1]["user_prompt"], "幫我設一個 07:30 的鬧鐘，標籤是「早上復健」。")
        self.assertEqual(catalog["cases"][7]["user_prompt"], "What is 17 * 23? Answer with just the number.")
        self.assertEqual(catalog["cases"][8]["user_prompt"], "用一句話解釋什麼是 HTTP 429")
        self.assertEqual(catalog["cases"][9]["user_prompt"], "Convert 129.50 USD to TWD.")
        self.assertEqual(len(catalog["cases"][10]["tools"]), 6)

    def test_cli_entrypoint_dry_run_via_subprocess(self):
        proc = subprocess.run(
            [sys.executable, "-B", str(REPO_ROOT / "bench" / "probe_tool_auto.py"), "--dry-run"],
            capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for case_id in CASE_IDS:
            self.assertIn(case_id, proc.stdout)


# ----------------------------------------------------------------------------------------------
# probe_tool_auto.py against the broken (OBLITERATUS-like) server
# ----------------------------------------------------------------------------------------------
class ProbeBrokenServerTests(_ProbeTestBase):
    MODE = "broken"

    def test_broken_server_yields_fail_with_forced_fallback(self):
        code, result = self.run_probe()
        self.assertEqual(code, 2)
        self.assertEqual(result["verdict"], "FAIL")
        self.assertEqual(result["forced_fallback_passed"], True)
        self.assertEqual(result["total_cases"], 12)
        first = self.case(result, "single_leading_zero")
        self.assertFalse(first["passed"])
        self.assertIn("no tool_calls", first["reason"])
        self.assertIn("<|start|>assistant<|message|>set_alarm", first["raw_content_preview"])
        canary = self.case(result, "forced_vs_auto_canary")
        self.assertTrue(canary["passed"])
        self.assertIs(canary["forced_fallback_passed"], True)
        self.assertIs(canary["skipped_auto_passed"], False)
        self.assertIn("<|start|>assistant<|message|>set_alarm", canary["raw_content_preview"])
        self.assertLessEqual(len(canary["raw_content_preview"]), 160)
        self.assertIn("required", result["diagnosis"])
        self.assertNotIn("\u2014", result["diagnosis"])

    def test_restraint_cases_still_pass_so_fail_is_a_real_verdict(self):
        _, result = self.run_probe()
        self.assertTrue(self.case(result, "restraint_math")["passed"])
        self.assertTrue(self.case(result, "restraint_chat_zh")["passed"])
        self.assertEqual(result["passed_cases"], 3)  # the two restraint cases + the forced canary
        self.assertEqual(result["auto_tool_pass_rate"], 25.0)

    def test_exactly_one_required_request_is_sent_for_the_canary(self):
        self.run_probe()
        required = [r for r in self.server.recorder.requests if r["body"]["tool_choice"] == "required"]
        self.assertEqual(len(required), 1)
        self.assertIn("standup", required[0]["body"]["messages"][-1]["content"])
        auto = [r for r in self.server.recorder.requests if r["body"]["tool_choice"] == "auto"]
        self.assertEqual(len(auto), 11)  # 11 auto cases (the multi-turn case stops after turn 1 fails)

    def test_every_leaked_case_carries_a_raw_preview(self):
        _, result = self.run_probe()
        failed = [c for c in result["cases"] if not c["passed"]]
        self.assertEqual(
            sorted(c["case_id"] for c in failed),
            sorted(
                [
                    "single_leading_zero", "single_zh_args", "parallel_two_tools", "multi_turn_roundtrip",
                    "enum_strict", "nested_json_args", "optional_omitted", "numeric_types",
                    "ambiguous_tool_pick",
                ]
            ),
        )
        for c in failed:
            self.assertIn("raw_content_preview", c, c["case_id"])
            self.assertLessEqual(len(c["raw_content_preview"]), 160)


class ProbeFullyBrokenServerTests(_ProbeTestBase):
    MODE = "fully_broken"

    def test_required_also_fails(self):
        code, result = self.run_probe()
        self.assertEqual(code, 2)
        self.assertEqual(result["verdict"], "FAIL")
        self.assertIs(result["forced_fallback_passed"], False)
        canary = self.case(result, "forced_vs_auto_canary")
        self.assertFalse(canary["passed"])
        self.assertIs(canary["forced_fallback_passed"], False)
        self.assertIn("required", canary["reason"])


class ProbeLeadingZeroRegressionTests(_ProbeTestBase):
    MODE = "leading_zero"

    def test_single_regression_is_partial_with_forced_fallback(self):
        code, result = self.run_probe()
        self.assertEqual(code, 2)
        self.assertEqual(result["verdict"], "PARTIAL")
        self.assertEqual(result["passed_cases"], 11)
        self.assertEqual(result["auto_tool_pass_rate"], 91.7)
        self.assertIs(result["forced_fallback_passed"], True)
        first = self.case(result, "single_leading_zero")
        self.assertFalse(first["passed"])
        self.assertIn("leading zero", first["reason"].lower())
        canary = self.case(result, "forced_vs_auto_canary")
        self.assertTrue(canary["passed"])


class ProbeNetworkEscapeTests(NoNetworkTestCase):
    def test_harness_cannot_escape_the_network_guard(self):
        """A non-loopback base URL must surface the guard's AssertionError, not be swallowed."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "escape.json"
            argv = ["--base-url", "http://192.0.2.1:9/v1", "--model", "m", "--out", str(out), "--timeout", "5"]
            with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
                with self.assertRaises(AssertionError) as cm:
                    probe.main(argv)
            self.assertEqual(str(cm.exception), FORBIDDEN)
            self.assertFalse(out.exists())

    def test_external_hostname_is_blocked_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--base-url", "https://example.com/v1", "--model", "m", "--out", str(Path(tmp) / "x.json")]
            with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
                with self.assertRaises(AssertionError):
                    probe.main(argv)


# ----------------------------------------------------------------------------------------------
# Seed records: only verified facts, nothing invented
# ----------------------------------------------------------------------------------------------
class SeedRecordTests(NoNetworkTestCase):
    def setUp(self):
        super().setUp()
        self.records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(DATA_DIR.glob("*.json"))}

    def test_exactly_three_verified_records(self):
        self.assertEqual(sorted(self.records), sorted(SEED_SLUGS))

    def test_seed_facts_are_verbatim(self):
        # 2026-12-22 live 12-case harness probe (measurement_mode 12case-harness).
        muse = self.records[SEED_SLUGS[0]]
        self.assertEqual(muse["tested_at"], "2026-12-22")
        self.assertEqual(muse["measurement_mode"], "12case-harness")
        self.assertEqual(muse["verdict"], "PASS")
        self.assertEqual((muse["passed_cases"], muse["total_cases"], muse["auto_tool_pass_rate"]), (12, 12, 100.0))
        self.assertIsNone(muse["forced_fallback_passed"])
        self.assertEqual(muse["reasoning_effort"], "low")
        self.assertEqual(muse["variant_type"], "linear-ablation")
        self.assertEqual(muse["engine"], "Splash 1.9.0")
        self.assertEqual(muse["ram_gib"], 22.1)
        self.assertEqual(muse["metrics"]["coding_tok_s"], 86.2)
        self.assertEqual(muse["metrics"]["hmean_tok_s"], 47.2)
        self.assertEqual([c["case_id"] for c in muse["cases"]], CASE_IDS)
        self.assertEqual(muse["evidence_url"], "https://x.com/iamlazyjoe/status/2135001088827011146")

        # Manual verified probes (2026-12-20), unchanged.
        obl = self.records[SEED_SLUGS[1]]
        self.assertEqual(obl["measurement_mode"], "manual-verified-probe")
        self.assertEqual(obl["tested_at"], "2026-12-20")
        self.assertEqual(obl["verdict"], "FAIL")
        self.assertEqual((obl["passed_cases"], obl["total_cases"], obl["auto_tool_pass_rate"]), (0, 3, 0.0))
        self.assertIs(obl["forced_fallback_passed"], True)
        self.assertEqual(obl["ram_gib"], 22.4)
        self.assertEqual(obl["metrics"]["coding_tok_s"], 87.0)
        self.assertEqual(obl["cases"][0]["raw_content_preview"], LEAK)

        qwen = self.records[SEED_SLUGS[2]]
        self.assertEqual(qwen["measurement_mode"], "manual-verified-probe")
        self.assertEqual(qwen["tested_at"], "2026-12-20")
        self.assertEqual(qwen["verdict"], "PASS")
        self.assertEqual((qwen["passed_cases"], qwen["total_cases"]), (2, 2))
        self.assertEqual(qwen["ram_gib"], 21.92)
        self.assertEqual(qwen["metrics"]["coding_tok_s"], 118.6)
        self.assertEqual(qwen["evidence_url"], "")

    def test_atomicchat_record_is_the_verified_2026_12_22_harness_probe(self):
        """Every per-case number and the throughput block are pinned; the brief forbids inventing any."""
        muse = self.records[SEED_SLUGS[0]]
        # identity carried over from the 2026-12-20 record
        for key, value in (
            ("slug", "muse-glimmer-15-atomicchat-splash190-m5pro"),
            ("model_id", "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M@8ef2a4b6"),
            ("display_name", "Muse Glimmer 1.5 30B (AtomicChat Dec 19)"),
            ("quant", "Q4_K_M + mmproj-BF16"),
            ("draft_model", "meta-models/Muse-Glimmer-1.5-30B-assistant (DFlash2)"),
            ("hardware", "Apple M5 Pro 64GB (307 GB/s)"),
            ("platform", "apple-silicon"),
            ("evidence_url", "https://x.com/iamlazyjoe/status/2135001088827011146"),
        ):
            self.assertEqual(muse[key], value, key)
        self.assertEqual(list(muse["metrics"].items()), list(ATOMICCHAT_METRICS.items()))
        got = [
            (c["case_id"], c["category"], c["latency_ms"], c["prompt_tokens"], c["completion_tokens"])
            for c in muse["cases"]
        ]
        self.assertEqual(got, ATOMICCHAT_CASES)
        self.assertTrue(all(c["passed"] is True and c["reason"] == "ok" for c in muse["cases"]))
        canary = muse["cases"][-1]
        self.assertEqual(sorted(canary), sorted(CASE_KEYS + ("skipped_auto_passed", "forced_fallback_passed")))
        self.assertIs(canary["skipped_auto_passed"], True)
        self.assertIs(canary["forced_fallback_passed"], None)
        self.assertTrue(all("note" not in c and "raw_content_preview" not in c for c in muse["cases"]))
        self.assertEqual(muse["source_note"], ATOMICCHAT_SOURCE_NOTE)
        self.assertNotIn("\u2014", muse["diagnosis"])
        self.assertIn("12/12", muse["diagnosis"])

    def test_seed_records_carry_their_mode_and_are_consistent(self):
        modes = {slug: "manual-verified-probe" for slug in SEED_SLUGS}
        modes[SEED_SLUGS[0]] = "12case-harness"
        for slug, rec in self.records.items():
            self.assertEqual(rec["schema_version"], "1.0")
            self.assertEqual(rec["measurement_mode"], modes[slug], slug)
            self.assertEqual(rec["slug"], slug)
            self.assertEqual(rec["total_cases"], len(rec["cases"]))
            self.assertEqual(rec["passed_cases"], sum(1 for c in rec["cases"] if c["passed"]))
            self.assertAlmostEqual(rec["auto_tool_pass_rate"], round(100.0 * rec["passed_cases"] / rec["total_cases"], 1))
            if rec["measurement_mode"] == "12case-harness":
                self.assertEqual([c["case_id"] for c in rec["cases"]], CASE_IDS)  # a harness record always covers all 12
            for c in rec["cases"]:
                self.assertEqual(c["reason"] == "ok", c["passed"])
                if c["passed"]:
                    self.assertNotIn("raw_content_preview", c)
                for key in CASE_KEYS:
                    self.assertIn(key, c)
            self.assertNotIn("\u2014", json.dumps(rec, ensure_ascii=False))


# ----------------------------------------------------------------------------------------------
# HTML well-formedness helper
# ----------------------------------------------------------------------------------------------
VOID_ELEMENTS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}


class _HtmlCheck(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.errors = []
        self.ids = {}
        self.titles = []
        self.h1 = 0
        self.description = None
        self.viewport = False
        self.text = []
        self.jsonld = []
        self._in_title = False
        self._in_jsonld = False
        self._jsonld_buf = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids[attrs["id"]] = self.ids.get(attrs["id"], 0) + 1
        if tag == "title":
            self._in_title = True
        if tag == "h1":
            self.h1 += 1
        if tag == "meta" and attrs.get("name") == "description":
            self.description = attrs.get("content")
        if tag == "meta" and attrs.get("name") == "viewport" and "width=device-width" in (attrs.get("content") or ""):
            self.viewport = True
        if tag == "script" and attrs.get("type") == "application/ld+json":
            self._in_jsonld = True
            self._jsonld_buf = []
        if tag not in VOID_ELEMENTS:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID_ELEMENTS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag in VOID_ELEMENTS:
            return
        if tag == "title":
            self._in_title = False
        if tag == "script" and self._in_jsonld:
            self._in_jsonld = False
            try:
                self.jsonld.append(json.loads("".join(self._jsonld_buf)))
            except ValueError as exc:
                self.errors.append("JSON-LD is not valid JSON: %s" % exc)
        if not self.stack or self.stack[-1] != tag:
            self.errors.append("unexpected </%s> (open: %s)" % (tag, self.stack[-3:]))
        else:
            self.stack.pop()

    def handle_data(self, data):
        if self._in_title:
            self.titles.append(data)
        if self._in_jsonld:
            self._jsonld_buf.append(data)
        else:
            self.text.append(data)


def check_html(path):
    raw = Path(path).read_text(encoding="utf-8")
    checker = _HtmlCheck()
    checker.feed(raw)
    checker.close()
    return raw, checker


def iter_jsonld_nodes(block):
    if isinstance(block, dict):
        yield block
        for value in block.values():
            yield from iter_jsonld_nodes(value)
    elif isinstance(block, list):
        for item in block:
            yield from iter_jsonld_nodes(item)


def renderings(value):
    """Acceptable textual renderings of a metric value (e.g. 3340.0 may print as 3340 or 3340.0)."""
    if isinstance(value, bool):
        return {str(value)}
    if isinstance(value, float) and value.is_integer():
        return {str(int(value)), str(value)}
    return {str(value)}


def media_block(css, query):
    """Inner text of the first `@media (<query>) { ... }` block of a stylesheet."""
    start = css.index("@media (%s) {" % query)
    depth, i = 0, start
    while i < len(css):
        if css[i] == "{":
            depth += 1
        elif css[i] == "}":
            depth -= 1
            if depth == 0:
                return css[css.index("{", start) + 1:i]
        i += 1
    raise AssertionError("unterminated @media (%s) block" % query)


def rule_declarations(css, selector):
    """Declaration text of the rule whose selector list is exactly `selector` (one selector list per line)."""
    match = re.search(r"(?m)^" + re.escape(selector) + r"\s*\{([^}]*)\}", css)
    assert match, "no rule for selector %r" % selector
    return match.group(1)


# ----------------------------------------------------------------------------------------------
# CSS regression: the Variant C layout guards
# ----------------------------------------------------------------------------------------------
def flatten(css):
    """Strip line indentation so rule_declarations() also sees rules inside @media blocks."""
    return "\n".join(line.strip() for line in css.splitlines())


def assert_mobile_overflow_guards(testcase, css):
    """All the rules that keep the page inside a 390px (and narrower) viewport."""
    # Safety net only: the real fixes are the wrap / min-width guards below.
    testcase.assertIn("html, body { overflow-x: clip; }", css)
    # No grid track may keep an `auto` minimum: a bare `1fr` track grows to its content's min-content,
    # so every flexible track is written as minmax(0, 1fr).
    for value in re.findall(r"grid-template-columns:([^;}]*);", css):
        testcase.assertNotRegex(value, r"(?<![\w.])1fr(?!\))", "bare 1fr track in: %s" % value)
    testcase.assertIn("minmax(0, 440px) minmax(0, 1fr)", rule_declarations(css, ".hero .wrap"))
    testcase.assertIn(".hero .wrap { grid-template-columns: minmax(0, 1fr); }", flatten(media_block(css, "max-width: 1139px")))
    testcase.assertIn(".row { grid-template-columns: repeat(2, minmax(0, 1fr)); }", flatten(media_block(css, "max-width: 639px")))
    for selector in (".c", ".det > *", ".slide > div", ".f", ".area"):
        testcase.assertIn("min-width: 0;", rule_declarations(css, selector), selector)
    testcase.assertIn("minmax(104px, 34%) minmax(0, 1fr)", media_block(css, "max-width: 719px"))  # stacked table cells
    raw = rule_declarations(css, "pre.raw")
    testcase.assertIn("overflow-wrap: anywhere;", raw)
    testcase.assertIn("word-break: break-word;", raw)
    testcase.assertIn("max-width: 100%;", raw)


def assert_variant_c_fixes(testcase, css):
    """The CSS side of the critic's Major-1, Major-2 and Minor-1 fixes."""
    wide = flatten(media_block(css, "min-width: 1140px"))
    narrow = flatten(media_block(css, "max-width: 639px"))
    # Major-2: the 1280x800 fold budget (wider model column, tighter hero, shorter plot).
    testcase.assertIn("minmax(0, 1fr) 168px 196px 78px 74px 78px 58px 92px 28px", rule_declarations(wide, ".hd, .row"))
    testcase.assertIn("padding: 8px 0;", rule_declarations(wide, ".row"))
    testcase.assertIn("min-height: 205px;", rule_declarations(css, ".pl"))
    testcase.assertIn("font: 700 52px/.95 var(--cond);", rule_declarations(css, "h1"))
    testcase.assertIn("border: 1px solid var(--ln2);", rule_declarations(css, ".plot"))
    testcase.assertIn("padding-top: 10px; padding-bottom: 10px;", rule_declarations(css, ".hero .wrap"))
    testcase.assertIn("[data-fit]:empty { display: none; }", css)
    # Minor-1: the column header stays pinned while a long table scrolls.
    testcase.assertIn("position: sticky; top: 0; z-index: 10; background: var(--bg);", rule_declarations(wide, ".hd"))
    testcase.assertIn("border-bottom: 1px solid var(--ink);", rule_declarations(css, ".hd"))
    # Major-1: on narrow screens a right-hand label is anchored to the right edge and capped so that,
    # by construction, its box can never cross the dashed line (left edge >= line + 8px).
    be = rule_declarations(narrow, ".lbl.be")
    testcase.assertIn("left: auto; right: 6px;", be)
    testcase.assertIn("transform: translateY(-50%);", be)
    testcase.assertIn("max-width: calc(100% - (100% * var(--line-v, 0) / var(--xmax)) - 14px);", be)
    testcase.assertIn("max-width: calc(100% * var(--v) / var(--xmax));", rule_declarations(narrow, ".lbl.le"))
    testcase.assertIn("--xmax: var(--x-narrow);", rule_declarations(narrow, ".pl"))
    testcase.assertIn("--xmax: var(--x-desk);", rule_declarations(css, ".pl"))
    # Labels sit on the grid, so they get the page background to stay legible in both themes.
    testcase.assertIn("background: var(--bg);", rule_declarations(css, ".lbl"))
    testcase.assertIn("background: var(--bg);", rule_declarations(css, ".same"))
    testcase.assertIn(".y0 { bottom: 0; left: 0; }", narrow)  # "None pass" leaves the bottom band


# ----------------------------------------------------------------------------------------------
# build_site.py on the 3 real seed records (Variant C Lab Spec Sheet)
# ----------------------------------------------------------------------------------------------
class SiteBuildTests(NoNetworkTestCase):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "site"
        self.paths = [str(Path(p)) for p in build_site.build(str(DATA_DIR), str(self.out), SITE_URL)]
        self.rel = {Path(p).relative_to(self.out).as_posix() for p in self.paths}
        self.on_disk = {p.relative_to(self.out).as_posix() for p in self.out.rglob("*") if p.is_file()}
        self.records = {r["slug"]: r for r in build_site.load_results(DATA_DIR)}

    def read(self, rel):
        return (self.out / rel).read_text(encoding="utf-8")

    def test_all_expected_files_are_generated_and_returned(self):
        self.assertEqual(self.rel, EXPECTED_SITE_FILES)
        self.assertEqual(self.on_disk, EXPECTED_SITE_FILES)
        self.assertEqual(len(self.paths), len(set(self.paths)))  # no duplicate paths
        self.assertEqual(len(self.paths), 10)

    def test_html_files_are_well_formed(self):
        for rel in sorted(r for r in self.on_disk if r.endswith(".html")):
            raw, checker = check_html(self.out / rel)
            prefix = "%s: " % rel
            self.assertTrue(raw.lstrip().lower().startswith("<!doctype html>"), prefix + "missing doctype")
            self.assertEqual(checker.errors, [], prefix)
            self.assertEqual(checker.stack, [], prefix + "unclosed tags")
            self.assertEqual(checker.h1, 1, prefix + "expected exactly one <h1>")
            self.assertTrue("".join(checker.titles).strip(), prefix + "empty <title>")
            self.assertTrue(checker.viewport, prefix + "missing viewport meta")
            self.assertTrue(checker.description and len(checker.description) > 20, prefix + "missing meta description")
            self.assertRegex(raw, r"<html[^>]*\slang=\"en\"", prefix)
            self.assertIn('<link rel="icon" href="data:,">', raw, prefix)
            self.assertIn('<link rel="canonical" href="' + SITE_URL, raw, prefix)
            self.assertEqual([i for i, n in checker.ids.items() if n > 1], [], prefix + "duplicate ids")
            self.assertGreaterEqual(len(checker.jsonld), 1, prefix + "no JSON-LD")
            self.assertIn('id="theme"', raw, prefix + "theme toggle missing")
            self.assertIn("<main", raw, prefix + "missing <main> landmark")

    def test_data_json_is_the_combined_dataset_with_no_invented_models(self):
        data = json.loads(self.read("data.json"))
        self.assertEqual(data["schema_version"], "1.0")
        self.assertEqual(data["model_count"], 3)
        self.assertEqual([m["slug"] for m in data["models"]], EXPECTED_SORTED_SLUGS)
        for model in data["models"]:
            original = json.loads((DATA_DIR / (model["slug"] + ".json")).read_text(encoding="utf-8"))
            self.assertEqual(model, original, model["slug"])

    def test_index_contains_exact_verified_numbers(self):
        index = self.read("index.html")
        for number in VERIFIED_NUMBERS:
            self.assertIn(number, index, number)

    def test_index_lists_exactly_the_three_models_in_sorted_order(self):
        index = self.read("index.html")
        rows = re.findall(r'<article class="rec" id="[^"]+" data-rec="([^"]+)"', index)
        self.assertEqual(rows, EXPECTED_SORTED_SLUGS)
        for slug in SEED_SLUGS:
            self.assertIn('href="models/%s.html"' % slug, index)
            # every record is also plotted: one point and one label carry its slug
            self.assertEqual(len(re.findall(r'data-slug="%s"' % slug, index)), 2, slug)
        self.assertEqual(index.count('class="rig"'), 1)  # all three records come from one machine
        nodes = [n for block in check_html(self.out / "index.html")[1].jsonld for n in iter_jsonld_nodes(block)]
        item_lists = [n for n in nodes if n.get("@type") == "ItemList"]
        self.assertEqual(len(item_lists), 1)
        self.assertEqual(len(item_lists[0]["itemListElement"]), 3)
        self.assertTrue(any(n.get("@type") == "WebSite" for n in nodes))
        self.assertTrue(any(n.get("@type") == "Dataset" for n in nodes))

    def test_no_em_dash_anywhere_in_the_generated_site(self):
        for rel in sorted(self.on_disk):
            self.assertNotIn("\u2014", self.read(rel), rel)
            self.assertNotIn("&mdash;", self.read(rel), rel)

    def test_no_mockup_preview_artifacts(self):
        """The mockup's preview capsule, sim note and placeholder rows never reach the site."""
        for rel in sorted(self.on_disk):
            text = self.read(rel)
            for needle in ('class="pv"', "simnote", "Preview only", "Preview. Not part of the site", "Placeholder", "preview=sim"):
                self.assertNotIn(needle, text, "%s contains %r" % (rel, needle))
        self.assertNotRegex(self.read("style.css"), r"(?<![\w-])\.pv(?![\w-])")
        self.assertNotIn("placeholder", self.read("app.js").lower())

    def test_council_honesty_rules(self):
        """BLOCKER 1-3: configuration-level attribution, no ranking claim, no pricing, no phantom lab."""
        index = self.read("index.html").lower()
        for needle in (
            "initial investigation", "this configuration only, not the base model", "coding tok/s",
            "87 tok/s", "(0/3 observed)", "12/12 probes", "same base model", "not a calibrated benchmark",
            "pass counts are not directly comparable",
            'tool_choice="auto"', "report a reproducible failure", "12case-harness", "manual-verified-probe",
            "apple silicon",
        ):
            self.assertIn(needle, index, needle)
        for banned in ("coming soon", "hire me", "pricing", "price", "consult", "usd", "sponsor", "donate",
                       "faster", "laboratory", "is broken", "multi-machine", "cuda"):
            self.assertNotIn(banned, index, banned)
            self.assertNotIn(banned, index, banned)
        footer = index[index.index('<footer id="footer">'):]
        self.assertIn('href="index.html#methodology">report a reproducible failure', footer)
        self.assertNotIn("<table", footer)
        self.assertIn("initial investigation: 3 configurations tested on 1 machine", footer)
        self.assertIn("initial investigation", self.read("llms.txt").lower())

    def test_hero_story_is_derived_from_the_records(self):
        records = list(self.records.values())
        good, bad = build_site.pick_story(records)
        self.assertEqual((good["slug"], bad["slug"]), (SEED_SLUGS[0], SEED_SLUGS[1]))
        copy = build_site.hero_copy(good, bad)
        self.assertIn("Same base model, same Splash 1.9.0 engine, same Mac.", copy)
        self.assertIn("one build passed 12/12 probes while the other returned zero tool calls (0/3 observed)", copy)
        rows = dict(build_site.held_rows(good, bad))
        self.assertEqual(rows["Model"], "Muse Glimmer 1.5 30B")
        self.assertEqual(rows["Probes"], "12-case harness, and 3 run by hand")
        self.assertEqual([build_site.short_name(r) for r in records], ["AtomicChat", "Qwen4-35B-A3B", "OBLITERATUS"])
        index = self.read("index.html")
        self.assertIn('<h1 id="hero-title"><span class="h-k">Coding tok/s, OBLITERATUS build</span>87 tok/s &#8800;<br>usable agent</h1>', index)
        self.assertIn("Muse Glimmer 1.5 30B", index)
        # graceful fallbacks: no pair, no records, or a FAIL on another machine
        qwen = [self.records[SEED_SLUGS[2]]]
        self.assertEqual(build_site.pick_story(qwen), (None, None))
        fallback = build_site.hero_html(qwen)
        self.assertIn("1 configuration probed", fallback)
        self.assertIn("not a like-for-like ranking", fallback)
        self.assertNotIn("&#8800;", fallback)
        empty = build_site.hero_html([])
        self.assertIn("No records yet", empty)
        self.assertIn("No records to plot", empty)
        self.assertIn('class="none">No records to plot', build_site.plot_html([]))
        other_machine = json.loads(json.dumps(self.records[SEED_SLUGS[1]]))
        other_machine["hardware"] = "Other machine"
        self.assertEqual(build_site.pick_story([self.records[SEED_SLUGS[0]], other_machine]), (None, None))
        other_engine = json.loads(json.dumps(self.records[SEED_SLUGS[1]]))
        other_engine["engine"] = "Other engine"
        self.assertEqual(build_site.pick_story([self.records[SEED_SLUGS[0]], other_engine]), (None, None))

    def test_plot_labels_sit_on_the_safe_side_of_the_story_line(self):
        """Major-1 at the source: Qwen4 is a right-hand label, the story pair are left-hand labels."""
        model = build_site.plot_model(list(self.records.values()))
        self.assertEqual(model["xmax"], 140)
        self.assertEqual(model["xmax_narrow"], 160)  # more headroom on narrow screens
        self.assertEqual(model["ticks"], [40, 80, 120])
        self.assertEqual(model["line"], 87.0)
        self.assertEqual(model["side"][SEED_SLUGS[2]], "be")
        self.assertEqual(model["side"][SEED_SLUGS[0]], "le")
        self.assertEqual(model["side"][SEED_SLUGS[1]], "le")
        self.assertTrue(model["labels"])
        index = self.read("index.html")
        self.assertIn('<span class="drop" data-pair="%s %s" style="--v:87;top:12.5%%;height:75%%"></span>' % (SEED_SLUGS[0], SEED_SLUGS[1]), index)
        self.assertIn('<p class="same" data-pair="%s %s" style="--v:87;top:50%%">Same base model, engine, quant and Mac</p>' % (SEED_SLUGS[0], SEED_SLUGS[1]), index)
        self.assertIn('<p class="lbl be" data-slug="%s" style="--v:118.6;top:12.50%%"><b>2 of 2</b>Qwen4-35B-A3B, 118.6</p>' % SEED_SLUGS[2], index)
        self.assertIn('<p class="lbl le no" data-slug="%s" style="--v:87;top:87.50%%"><b>0 of 3</b>OBLITERATUS, 87.0</p>' % SEED_SLUGS[1], index)
        self.assertIn('<div class="pl" style="--x-desk:140;--x-narrow:160">', index)
        self.assertIn('<div class="area" id="area" style="--line-v:87">', index)
        self.assertIn("<em>Coding tok/s</em>", index)
        # labels are dropped (points stay) once the plot gets crowded
        many = [dict(self.records[SEED_SLUGS[0]], slug="m%d" % i, display_name="Model %d (x)" % i) for i in range(9)]
        self.assertFalse(build_site.plot_model(many)["labels"])
        self.assertNotIn('class="lbl', build_site.plot_html(many))
        self.assertEqual(build_site.plot_html(many).count('class="pt'), 9)

    def test_platform_pills_follow_the_data_and_nothing_is_promised(self):
        """BLOCKER 3: no fake CUDA pill or placeholder band when only Apple Silicon was measured."""
        index = self.read("index.html")
        self.assertNotIn("coming soon", index.lower())
        self.assertNotIn('data-seg="platform"', index)  # one platform: the group is omitted, the rig band names the machine
        self.assertIn('<h3 class="rig"><b>Apple M5 Pro 64GB (307 GB/s)</b><span>3 records</span></h3>', index)
        self.assertNotIn("rig soon", index)
        self.assertIn("Initial investigation: 3 configurations tested on 1 machine.", index)
        self.assertIn("No other hardware has been measured.", index)
        for needle in ('data-seg="verdict"', 'data-seg="ram"', 'data-v="24"', 'id="engine"', 'id="search"', 'id="status"', "3 records"):
            self.assertIn(needle, index, needle)

    def test_every_panel_is_pre_rendered_for_crawlers_and_no_js(self):
        """SEO/AEO: hero, plot, rows, probe / diagnosis / throughput panels and methodology are in the HTML."""
        index = self.read("index.html")
        _, checker = check_html(self.out / "index.html")
        text = "".join(checker.text)
        for slug in SEED_SLUGS:
            record = self.records[slug]
            self.assertIn(record["display_name"], text, slug)
            self.assertIn(record["diagnosis"], text, slug)
            self.assertIn(record["model_id"], text, slug)
            for case in record["cases"]:
                self.assertIn(case["case_id"], text, "%s %s" % (slug, case["case_id"]))
            for value in record["metrics"].values():
                self.assertTrue(any(r in text for r in renderings(value)), "%s metric %s" % (slug, value))
            self.assertIn('id="d-%s"' % slug, index)
        # the raw failure evidence is in the page, token by token, with the annotation
        for piece in ("&lt;|start|&gt;", ">assistant</span>", "set_alarm", "&lt;atem:function_calls&gt;", "to= missing"):
            self.assertIn(piece, index, piece)
        for needle in ('class="hd"', 'id="list"', 'id="methodology"', 'id="cli"', 'data-copy="cli"', "probe_tool_auto.py",
                       "12case-harness", "manual-verified-probe", "temperature=0", 'src="app.js"', 'id="empty"'):
            self.assertIn(needle, index, needle)
        self.assertIn("forced_vs_auto_canary", text)
        css = self.read("style.css")
        self.assertIn("html:not(.js) .slide { grid-template-rows: 1fr; visibility: visible; }", css)
        self.assertIn("html:not(.js) .bar, html:not(.js) .st, html:not(.js) [data-toggle], html:not(.js) .lb { display: none; }", css)

    def test_theme_is_set_before_first_paint_and_toggleable_on_both_pages(self):
        script = 'localStorage.getItem("ltb-theme")'
        media = 'matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light"'
        for rel in ("index.html", "models/%s.html" % SEED_SLUGS[1]):
            page = self.read(rel)
            self.assertIn("<script>(function(){", page, rel)
            self.assertIn(script, page, rel)
            self.assertIn(media, page, rel)
            self.assertIn('d.setAttribute("data-theme",t);d.className+=" js"', page, rel)
            # the pre-paint script runs before the stylesheet is even fetched
            self.assertLess(page.index("localStorage.getItem"), page.index('rel="stylesheet"'), rel)
            self.assertRegex(page, r'<meta name="color-scheme" content="light dark">')
            self.assertIn('class="btn" id="theme"', page, rel)
            self.assertIn('<script src="' + ("app.js" if rel == "index.html" else "../app.js") + '"></script>', page, rel)
        css = self.read("style.css")
        self.assertIn('[data-theme="dark"] {', css)
        self.assertIn('color-scheme:light;', rule_declarations(css, ":root"))
        self.assertIn('color-scheme:dark;', rule_declarations(css, '[data-theme="dark"]'))
        self.assertIn('#theme .t-l::before { content: "Dark"; }', css)
        self.assertIn('[data-theme="dark"] #theme .t-l::before { content: "Light"; }', css)
        self.assertIn("html:not(.js) #theme { display: none; }", css)
        js = self.read("app.js")
        self.assertIn("window.localStorage.setItem(THEME_KEY, theme)", js)
        self.assertIn("(prefers-color-scheme: dark)", js)
        self.assertIn('btn.id === "theme"', js)

    def test_model_pages_are_lab_spec_sheet_reports_with_json_ld(self):
        for slug in SEED_SLUGS:
            rel = "models/%s.html" % slug
            page = self.read(rel)
            _, checker = check_html(self.out / rel)
            text = "".join(checker.text)
            types = [n.get("@type") for block in checker.jsonld for n in iter_jsonld_nodes(block)]
            self.assertIn("Dataset", types, slug)
            self.assertIn("TechArticle", types, slug)
            self.assertIn("../index.html", page)
            self.assertIn("../style.css", page)
            self.assertIn("src=\"../app.js\"", page)
            record = self.records[slug]
            if any(c.get("raw_content_preview") for c in record["cases"]):
                self.assertIn('class="diff"', page, slug)
                self.assertIn('<span class="dk">Needs</span>', page, slug)
                self.assertIn('<span class="dk">Got</span>', page, slug)
            else:
                self.assertIn("No raw output here. Raw text is kept only when a probe fails.", page, slug)
            self.assertIn("not the base model in general", page, slug)
            self.assertIn("Case-by-case results", page, slug)
            self.assertIn('<table class="tbl met-t">', page, slug)
            self.assertIn('<table class="tbl case-t">', page, slug)
            self.assertIn('class="spec"', page, slug)
            self.assertIn(record["model_id"], text)
            self.assertIn(record["diagnosis"], text)
            self.assertIn(record["source_note"], text)
            self.assertIn(record["display_name"], "".join(checker.titles) + text)
            for case in record["cases"]:
                self.assertIn(case["case_id"], text, slug)
            for value in record["metrics"].values():
                self.assertTrue(any(r in text for r in renderings(value)), "%s metric %s" % (slug, value))
            self.assertTrue(any(r in text for r in renderings(record["ram_gib"])), "%s ram %s" % (slug, record["ram_gib"]))
            self.assertIn("tool_choice=\"required\"", text, slug)

    def test_obliteratus_report_shows_needs_and_got_evidence(self):
        page = self.read("models/%s.html" % SEED_SLUGS[1])
        self.assertIn(html.escape(LEAK), page)
        self.assertIn('<span class="gap">to= missing</span>', page)
        self.assertIn("<b>Parsed.</b> The forced fallback passed", page)
        self.assertIn("0 of 3 passed.</b> <code>tool_calls</code> was null", page)
        self.assertIn("a described pattern and not a captured output", page)
        self.assertIn("Hand-run record. Only these 3 probes were run, not the full 12-case harness.", page)

    def test_llms_txt_summarizes_every_model_with_exact_numbers(self):
        text = self.read("llms.txt")
        self.assertTrue(text.startswith("# Local Tool Bench"))
        self.assertIn(SITE_URL + "/models/", text)
        for slug in SEED_SLUGS:
            record = self.records[slug]
            self.assertIn("[%s](%s/models/%s.html)" % (record["display_name"], SITE_URL, slug), text)
            self.assertIn("%d/%d" % (record["passed_cases"], record["total_cases"]), text)
            for value in record["metrics"].values():
                self.assertTrue(any(r in text for r in renderings(value)), "%s %s" % (slug, value))
            self.assertIn(record["verdict"], text)
        self.assertIn("not a like-for-like ranking", text)

    def test_sitemap_and_robots_are_valid_and_use_site_url(self):
        tree = ElementTree.fromstring(self.read("sitemap.xml"))
        ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        locs = [loc.text for loc in tree.findall("s:url/s:loc", ns)]
        self.assertEqual(len(locs), 4)
        self.assertIn(locs[0], (SITE_URL, SITE_URL + "/", SITE_URL + "/index.html"))
        self.assertEqual(locs[1:], ["%s/models/%s.html" % (SITE_URL, slug) for slug in EXPECTED_SORTED_SLUGS])
        robots = self.read("robots.txt")
        self.assertIn("User-agent: *", robots)
        self.assertIn("Allow: /", robots)
        self.assertIn("Sitemap: %s/sitemap.xml" % SITE_URL, robots)

    def test_style_and_script_are_local_and_dependency_free(self):
        css = self.read("style.css")
        js = self.read("app.js")
        self.assertNotRegex(css, r"@import|url\(\s*['\"]?https?://")
        self.assertNotIn("http://", js)
        self.assertNotIn("https://", js)
        self.assertNotIn("@import", css)
        for rel in ("index.html", "models/%s.html" % SEED_SLUGS[0]):
            html_text = self.read(rel)
            # No external resources may be loaded; absolute canonical / og URLs are metadata, not loads.
            self.assertNotRegex(html_text, r'<script[^>]+src="https?://')
            self.assertNotRegex(html_text, r'<link[^>]+rel="(?:stylesheet|preload|modulepreload|icon)"[^>]+href="https?://')
            self.assertNotRegex(html_text, r'<link[^>]+href="https?://[^"]+"[^>]+rel="(?:stylesheet|preload|modulepreload|icon)"')
            self.assertNotIn("@import", html_text)
            self.assertRegex(html_text, r'<link rel="stylesheet" href="(?:\.\./)?style\.css">')

    def test_ram_fit_rule_matches_the_seed_records(self):
        for slug in SEED_SLUGS:
            record = self.records[slug]
            self.assertGreater(record["ram_gib"], 24 * 0.78)
            self.assertLessEqual(record["ram_gib"], 32 * 0.78)

    def test_figures_are_formatted_consistently(self):
        """tok/s with one decimal, RAM with its recorded 1 or 2 decimals, tabular figures."""
        self.assertEqual(build_site.display(87.0, "coding_tok_s"), "87.0")
        self.assertEqual(build_site.display(3340.0, "cold_prefill_tok_s"), "3340.0")
        self.assertEqual(build_site.display(118.6, "coding_tok_s"), "118.6")
        self.assertEqual(build_site.display(8.04, "ttft_s"), "8.04")
        self.assertEqual(build_site.display(21.92), "21.92")
        self.assertEqual(build_site.display(22.1), "22.1")
        self.assertEqual(build_site.display(20742), "20742")
        self.assertEqual(build_site.display("0/2"), "0/2")
        self.assertEqual(build_site.display(None), "n/a")
        self.assertEqual(build_site.headline(87.0), "87")
        self.assertEqual(build_site.headline(86.2), "86.2")
        index = self.read("index.html")
        self.assertIn('<span class="n">87.0</span>', index)
        self.assertIn('<span class="n">21.92</span> <small>GiB</small>', index)
        self.assertIn("font-variant-numeric: lining-nums tabular-nums;", self.read("style.css"))

    def test_long_identifiers_break_at_their_seams_but_keep_their_text(self):
        """<wbr> after long underscore runs and separators; short runs (Q4_K_M) and =true stay whole."""
        self.assertEqual(build_site.brk("dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp"), "dsif2012/<wbr>Qwen4-35B-A3B-Uncensored-oQ4e-mtp")
        self.assertEqual(build_site.brk("qwen4_ple_ssd_offload=true"), "qwen4_<wbr>ple_<wbr>ssd_<wbr>offload=true")
        self.assertEqual(build_site.brk("flag=longvalue"), "flag=<wbr>longvalue")
        self.assertEqual(build_site.brk("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M@8ef2a4b6"),
                         "AtomicChat/<wbr>Muse-Glimmer-1.5-30B-Uncensored-GGUF:<wbr>Q4_K_M<wbr>@8ef2a4b6")
        self.assertEqual(build_site.brk("a<b&c"), "a&lt;b&amp;c")
        page = self.read("models/%s.html" % SEED_SLUGS[0])
        self.assertIn("<code>forced_vs_auto_<wbr>canary</code>", page)
        self.assertIn("<code>multi_<wbr>turn_<wbr>roundtrip</code>", page)
        _, checker = check_html(self.out / "models" / (SEED_SLUGS[0] + ".html"))
        text = "".join(checker.text)
        self.assertIn("forced_vs_auto_canary", text)
        self.assertIn("dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp", "".join(check_html(self.out / "models" / (SEED_SLUGS[2] + ".html"))[1].text))
        index = self.read("index.html")
        self.assertIn("<code>ambiguous_<wbr>tool_<wbr>pick</code>", index)

    def test_raw_output_tokens_are_wrapped_and_the_missing_header_is_annotated(self):
        out = build_site.tokens(LEAK)
        self.assertIn('<span class="tk sp">&lt;|start|&gt;</span>', out)
        self.assertIn('<span class="tk">assistant</span>', out)
        self.assertIn('<span class="gap">to= missing</span>', out)
        self.assertIn('<span class="tk sp">&lt;atem:function_calls&gt;</span>', out)
        self.assertNotIn("<atem:", out)
        self.assertNotIn(LEAK, out)

    def test_generated_css_has_the_mobile_overflow_guards(self):
        assert_mobile_overflow_guards(self, self.read("style.css"))

    def test_generated_css_has_the_critic_fixes(self):
        assert_variant_c_fixes(self, self.read("style.css"))

    def test_committed_site_css_is_what_the_generator_emits(self):
        """The committed site/ must be the rebuilt output, never a hand-edited copy of it."""
        committed = (REPO_ROOT / "site" / "style.css").read_text(encoding="utf-8")
        self.assertEqual(committed, build_site.STYLE_CSS)
        self.assertEqual(committed, self.read("style.css"))
        assert_mobile_overflow_guards(self, committed)
        assert_variant_c_fixes(self, committed)
        self.assertEqual((REPO_ROOT / "site" / "app.js").read_text(encoding="utf-8"), build_site.APP_JS)
        for rel in sorted(EXPECTED_SITE_FILES):
            self.assertEqual((REPO_ROOT / "site" / rel).read_text(encoding="utf-8"),
                             self.read(rel).replace(SITE_URL, build_site.DEFAULT_SITE_URL), "%s is stale: rebuild site/" % rel)


class SiteValidationTests(NoNetworkTestCase):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "data"
        self.out = Path(self.tmp.name) / "site"
        self.data.mkdir()
        self.source = json.loads((DATA_DIR / (SEED_SLUGS[0] + ".json")).read_text(encoding="utf-8"))

    def write(self, name, record):
        (self.data / name).write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")

    def test_missing_required_field_fails_fast_and_writes_nothing(self):
        del self.source["verdict"]
        self.write("bad.json", self.source)
        with self.assertRaises(build_site.SchemaError) as cm:
            build_site.build(str(self.data), str(self.out))
        self.assertIn("verdict", str(cm.exception))
        self.assertIn("bad.json", str(cm.exception))
        self.assertFalse(self.out.exists())

    def test_invalid_enum_and_case_shape_fail_fast(self):
        bad = json.loads(json.dumps(self.source))
        bad["platform"] = "gpu"
        self.write("bad.json", bad)
        with self.assertRaises(build_site.SchemaError):
            build_site.build(str(self.data), str(self.out))
        bad = json.loads(json.dumps(self.source))
        bad["cases"] = []
        (self.data / "bad.json").unlink()
        self.write("bad.json", bad)
        with self.assertRaises(build_site.SchemaError):
            build_site.build(str(self.data), str(self.out))

    def test_single_platform_hides_the_platform_filter_and_promises_nothing(self):
        """BLOCKER 3: with only Apple Silicon records there is no CUDA pill and no placeholder band."""
        for src in DATA_DIR.glob("*.json"):
            (self.data / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        build_site.build(str(self.data), str(self.out))
        index = (self.out / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("coming soon", index.lower())
        self.assertNotIn('data-seg="platform"', index)
        self.assertNotIn("rig soon", index)
        self.assertIn("Initial investigation: 3 configurations tested on 1 machine.", index)

    def test_cuda_pill_appears_by_itself_once_a_cuda_record_exists(self):
        cuda = json.loads(json.dumps(self.source))
        cuda.update({"slug": "cuda-record", "platform": "cuda", "hardware": "NVIDIA RTX 5070 Ti 16GB",
                     "display_name": "Muse Glimmer 1.5 30B (CUDA test)"})
        self.write("cuda.json", cuda)
        for src in DATA_DIR.glob("*.json"):
            (self.data / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        build_site.build(str(self.data), str(self.out))
        index = (self.out / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("coming soon", index.lower())
        group = re.search(r'<div class="seg" role="group" aria-labelledby="l-platform" data-seg="platform">(.*?)</div>', index).group(1)
        pills = re.findall(r'data-v="([^"]+)"[^>]*>([^<]*)', group)
        self.assertEqual(pills, [("all", "All"), ("apple-silicon", "Apple Silicon"), ("cuda", "CUDA")])
        self.assertNotIn("ROCm", index)  # nothing is promised for a platform without records
        self.assertIn("Initial investigation: 4 configurations tested on 2 machines.", index)
        machines = re.search(r"<li>All records so far come from these machines: (.*?)\. No other hardware has been measured\.</li>", index).group(1)
        self.assertEqual(sorted(machines.split("; ")), sorted(["Apple M5 Pro 64GB (307 GB/s)", "NVIDIA RTX 5070 Ti 16GB"]))
        self.assertEqual(index.count('class="rig"'), 2)
        self.assertEqual(len(re.findall(r'<article class="rec"', index)), 4)

    def test_empty_data_directory_still_builds_a_valid_site(self):
        build_site.build(str(self.data), str(self.out))
        index = (self.out / "index.html").read_text(encoding="utf-8")
        raw, checker = check_html(self.out / "index.html")
        self.assertEqual(checker.errors, [])
        self.assertEqual(checker.stack, [])
        self.assertIn("No records yet", index)
        self.assertIn('class="none">No records to plot', index)
        self.assertNotIn('class="lbl', index)
        self.assertNotIn("&#8800;", index)
        self.assertIn("No records yet.", (self.out / "llms.txt").read_text(encoding="utf-8"))
        locs = [loc.text for loc in ElementTree.fromstring((self.out / "sitemap.xml").read_text(encoding="utf-8"))]
        self.assertEqual(len(locs), 1)

    def test_cli_main_honours_flags_and_reports_files(self):
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
            code = build_site.main([
                "--data-dir", str(DATA_DIR), "--out-dir", str(self.out), "--site-url", "https://example.org/",
            ])
        self.assertEqual(code, 0)
        self.assertTrue((self.out / "index.html").exists())
        self.assertIn("https://example.org/sitemap.xml", (self.out / "robots.txt").read_text(encoding="utf-8"))

    def test_cli_subprocess_build(self):
        proc = subprocess.run(
            [sys.executable, "-B", str(REPO_ROOT / "bench" / "build_site.py"), "--data-dir", str(DATA_DIR), "--out-dir", str(self.out)],
            capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((self.out / "index.html").is_file())

    def test_em_dashes_in_source_data_fail_fast_with_the_field_named(self):
        """Records are never silently rewritten: an em dash anywhere is rejected by name."""
        dashed = json.loads(json.dumps(self.source))
        dashed["diagnosis"] = "leaked header \u2014 no to= \u2014 end"
        self.write("dashed.json", dashed)
        with self.assertRaises(build_site.SchemaError) as cm:
            build_site.build(str(self.data), str(self.out))
        self.assertIn("diagnosis", str(cm.exception))
        self.assertIn("dashed.json", str(cm.exception))
        self.assertIn("em dash", str(cm.exception))
        self.assertFalse(self.out.exists())
        # nested: a case note
        dashed = json.loads(json.dumps(self.source))
        dashed["cases"][0]["note"] = "08:00 \u2014 preserved"
        self.write("dashed.json", dashed)
        with self.assertRaises(build_site.SchemaError) as cm:
            build_site.build(str(self.data), str(self.out))
        self.assertIn("cases[0].note", str(cm.exception))


class SiteBuildWithHarnessRecordTests(_ProbeTestBase):
    """The builder must also accept a real 12-case harness record alongside the seeds."""

    MODE = "pass"

    def test_site_builds_from_seeds_plus_harness_output(self):
        _, result = self.run_probe()
        harness_slug = "harness-pass-test"
        result["slug"] = harness_slug
        result["tested_at"] = "2026-12-20"  # same date as the 12-20 seeds -> hmean decides their PASS ordering
        data = Path(self.tmp.name) / "data"
        data.mkdir()
        for src in DATA_DIR.glob("*.json"):
            (data / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        (data / (harness_slug + ".json")).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        out = Path(self.tmp.name) / "site"
        paths = {str(Path(p)) for p in build_site.build(str(data), str(out), SITE_URL)}
        self.assertIn(str(out / "models" / (harness_slug + ".html")), paths)
        combined = json.loads((out / "data.json").read_text(encoding="utf-8"))
        self.assertEqual(combined["model_count"], 4)
        index = (out / "index.html").read_text(encoding="utf-8")
        self.assertIn("12/12", index)
        rows = re.findall(r'<article class="rec" id="[^"]+" data-rec="([^"]+)"', index)
        # PASS first: the 12-22 AtomicChat record (newest), then the 12-20 records by hmean desc (the
        # harness record has no hmean so it sorts after qwen), then the FAIL record.
        self.assertEqual(rows, EXPECTED_SORTED_SLUGS[:2] + [harness_slug, SEED_SLUGS[1]])
        _, checker = check_html(out / "models" / (harness_slug + ".html"))
        self.assertEqual(checker.errors, [])
        self.assertEqual(checker.stack, [])


if __name__ == "__main__":
    unittest.main()
