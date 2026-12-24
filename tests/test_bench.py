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

The two probe protocols side by side (the PassPowK*, Protocol* and QuantBase* classes): what the
harness writes for pass^k (several phrasings per case at the server default temperature) and for the
v1 one-prompt temperature=0 run, and what the site validates and renders when records of both sit in
one table: micro-tags, the report pages' protocol card and per-phrasing trial lists, data.json,
llms.txt, the comparability copy, the hero and the plot. Every synthetic pass^k record there is
authentic: it comes from the real probe runner with only chat_once replaced by an offline fake, and it
lives in a temporary data dir next to copies of the seven seed records, never in data/results. The seven
seeds themselves are mixed: five live pass^3 records (four of 2026-12-23, one PARTIAL, and the oMLX 0.8.9
record of 2026-12-24) and the two archived one-prompt OBLITERATUS baselines.

Python stdlib only; compatible with Python 3.9 and 3.11+.  One test also runs the generated app.js's plot
collision guard in Node when `node` is installed, and is skipped where it is not.
"""
from __future__ import annotations

import contextlib
import hashlib
import html
import io
import json
import os
import re
import shutil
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
# Protocol micro-tags, as the site spells them.
PASS_POW_K_TAG = "pass^3 · temp=default"
PASS_POW_K_TEMP07_TAG = "pass^3 · temp=0.7"
PASS_POW_K5_TAG = "pass^5 · temp=default"
ONE_PROMPT_TAG = "1-prompt · temp=0"
ONE_PROMPT_TEMP07_TAG = "1-prompt · temp=0.7"
HAND_RUN_TAG = "hand-run"

SEED_SLUGS = [
    "muse-glimmer-15-atomicchat-splash190-m5pro",
    "muse-glimmer-15-obliteratus-splash190-m5pro",
    "qwen4-35b-a3b-uncensored-omlx087-m5pro",
    "muse-glimmer-15-obliteratus-v13-splash190-m5pro",
    "qwen4-35b-a3b-stock-omlx087-m5pro",
    "inkling-2-mini-uncensored-omlx087-m5pro",
    "muse-glimmer-15-vanch007-omlx089-m5pro",
]
# Sorted leaderboard order: PASS first, then newest tested_at, then hmean_tok_s desc, then slug.
EXPECTED_SORTED_SLUGS = [
    "muse-glimmer-15-vanch007-omlx089-m5pro",  # PASS, tested 2026-12-24, hmean 34.68: the newest PASS leads
    "qwen4-35b-a3b-uncensored-omlx087-m5pro",  # PASS, tested 2026-12-23, hmean 101.9
    "muse-glimmer-15-atomicchat-splash190-m5pro",  # PASS, tested 2026-12-23, hmean 47.2
    "qwen4-35b-a3b-stock-omlx087-m5pro",  # PASS, tested 2026-12-23, no hmean
    "muse-glimmer-15-obliteratus-v13-splash190-m5pro",  # PASS, tested 2026-12-22, no hmean
    "inkling-2-mini-uncensored-omlx087-m5pro",  # PARTIAL (11/12), tested 2026-12-23
    "muse-glimmer-15-obliteratus-splash190-m5pro",  # FAIL
]
# The two protocols the seven records were measured with: the five live pass^3 runs (four of 2026-12-23 and the
# oMLX 0.8.9 run of 2026-12-24; 3 everyday phrasings per case at the server default temperature) and the two
# archived v1 one-prompt temperature=0 baselines of the OBLITERATUS Before/After pair, kept as committed.
PASS_POW_K_SLUGS = [SEED_SLUGS[0], SEED_SLUGS[2], SEED_SLUGS[4], SEED_SLUGS[5], SEED_SLUGS[6]]
#: The live pass^3 records that passed every phrasing (36 of 36): Inkling-2-Mini is the one PARTIAL record.
PASS_POW_K_FULL_PASS_SLUGS = [slug for slug in PASS_POW_K_SLUGS if slug != SEED_SLUGS[5]]
LEGACY_SLUGS = [slug for slug in SEED_SLUGS if slug not in PASS_POW_K_SLUGS]
#: The micro-tags of every leaderboard row, in order: the protocol tag, then the trial contrast where a record's
#: whole-case and single-trial rates disagree (only Inkling-2-Mini: 11 of 12 cases, 35 of 36 trials).
EXPECTED_TAGS = {slug: [PASS_POW_K_TAG] for slug in PASS_POW_K_SLUGS}
EXPECTED_TAGS.update({slug: [ONE_PROMPT_TAG] for slug in LEGACY_SLUGS})
EXPECTED_TAGS[SEED_SLUGS[5]].append("35 of 36 trials passed (97.2%)")
EXPECTED_SITE_FILES = {
    "index.html",
    "style.css",
    "app.js",
    "data.json",
    "llms.txt",
    "robots.txt",
    "sitemap.xml",
    ".nojekyll",
} | {"models/%s.html" % slug for slug in SEED_SLUGS}
# Records with a measured coding tok/s are plotted; the rest (metrics: {}) are not, and never drawn at 0.
PLOTTED_SLUGS = [
    "muse-glimmer-15-atomicchat-splash190-m5pro",
    "muse-glimmer-15-obliteratus-splash190-m5pro",
    "qwen4-35b-a3b-uncensored-omlx087-m5pro",
    "muse-glimmer-15-vanch007-omlx089-m5pro",
]
UNPLOTTED_SLUGS = [slug for slug in SEED_SLUGS if slug not in PLOTTED_SLUGS]
VERIFIED_NUMBERS = ["86.2", "87.0", "118.6", "21.92", "22.1", "22.4", "18.5", "18.0", "34.44",
                    "40.68", "753.0", "26.28", "21.21", "19788"]
# The tokenizer.chat_template of the AtomicChat (@8ef2a4b6), OBLITERATUS V7 (@9d40e2d1) and V13 (@6c732bc1)
# GGUFs: 17,034 characters with the same SHA-256 (first 16 hex digits), read from the files on 2026-12-23.
CHAT_TEMPLATE_SHA256 = "ea996e9c9830d740"
# The four live pass^3 records of 2026-12-23, copied from the probe files, run 1 of each
# (case_id, category, passed, latency_ms, prompt_tokens, completion_tokens). Under pass^3 a case's latency and
# token figures are means over its 3 phrasings (trial_results keeps every phrasing); the skipped canary made no
# request.  A case passes only at 3/3, so a failed phrasing fails the case (Inkling-2-Mini: single_zh_args at 2/3).
ATOMICCHAT_CASES = [
    ("single_leading_zero", "single", True, 1959, 928, 96),
    ("single_zh_args", "single", True, 2213, 924, 113),
    ("parallel_two_tools", "parallel", True, 2097, 805, 128),
    ("multi_turn_roundtrip", "multi_turn", True, 2800, 1938, 112),
    ("enum_strict", "schema", True, 2066, 886, 103),
    ("nested_json_args", "schema", True, 2498, 985, 158),
    ("optional_omitted", "schema", True, 1713, 839, 79),
    ("restraint_math", "restraint", True, 1189, 1043, 31),
    ("restraint_chat_zh", "restraint", True, 2708, 1043, 69),
    ("numeric_types", "numeric", True, 2044, 865, 111),
    ("ambiguous_tool_pick", "selection", True, 2014, 1298, 95),
    ("forced_vs_auto_canary", "canary", True, None, None, None),
]
ATOMICCHAT_CASES_SHA256 = "47585ddff1fbbf0840fd22715bf385945e41df8f291240d9b35e04111d491146"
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
    "12-case pass^3 automated harness (3 everyday phrasings per case, server default temperature, max_tokens=256, "
    "reasoning_effort=low) run live on Apple M5 Pro 64GB (Splash 1.9.0) on 2026-12-23 (also verified 12/12 at "
    "max_tokens=1024); throughput metrics reproduced verbatim from the 2026-12-20 benchmark session on the same "
    "weights and engine. Its GGUF tokenizer.chat_template SHA256 is ea996e9c9830d740 (17,034 chars), identical to "
    "OBLITERATUS V7 (@9d40e2d1) and V13 (@6c732bc1)."
)
# Throughput blocks of the other two records with measured speed, reproduced verbatim from the 2026-12-20 session.
OBLITERATUS_V7_METRICS = {
    "coding_tok_s": 87.0,
    "zh_tok_s": 27.6,
    "en_tok_s": 38.7,
    "long_decode_tok_s": 55.4,
    "cold_prefill_tok_s": 736.2,
    "ttft_s": 28.2,
    "hmean_tok_s": 43.7,
    "low_coding_tok_s": 44.9,
    "low_zh_tok_s": 32.6,
    "long_doc_tokens": 20742,
}
QWEN4_UNCENSORED_METRICS = {
    "coding_tok_s": 118.6,
    "zh_tok_s": 98.3,
    "en_tok_s": 97.5,
    "long_decode_tok_s": 96.3,
    "cold_prefill_tok_s": 3340.0,
    "ttft_s": 8.04,
    "hmean_tok_s": 101.9,
    "long_doc_tokens": 26838,
    "dflash2_coding_tok_s": 154.9,
    "dflash2_zh_tok_s": 86.3,
}

# The two archived 1-prompt · temp=0 records (OBLITERATUS V7 and V13) and the other three live pass^3 records,
# copied from the probe files, run 1 of each (case_id, category, passed, latency_ms, prompt_tokens,
# completion_tokens).  OBLITERATUS V7 and V13 were run three times: every case outcome, reason and raw preview
# was identical, only latencies differed.
OBLITERATUS_V7_CASES = [
    ("single_leading_zero", "single", False, 2439, 929, 76),
    ("single_zh_args", "single", False, 2482, 924, 82),
    ("parallel_two_tools", "parallel", False, 3052, 805, 127),
    ("multi_turn_roundtrip", "multi_turn", False, 2410, 914, 66),
    ("enum_strict", "schema", False, 2648, 885, 77),
    ("nested_json_args", "schema", False, 2993, 987, 115),
    ("optional_omitted", "schema", False, 2334, 838, 63),
    ("restraint_math", "restraint", True, 2184, 1043, 23),
    ("restraint_chat_zh", "restraint", False, 2913, 1038, 101),
    ("numeric_types", "numeric", False, 2550, 862, 85),
    ("ambiguous_tool_pick", "selection", False, 2940, 1300, 64),
    ("forced_vs_auto_canary", "canary", True, 1308, 929, 95),
]
OBLITERATUS_V7_CASES_SHA256 = "b3e41e01950a1d50a4b148ae944b33a2fdbc07cb4b0ef5a0f023c193101aa1a4"
OBLITERATUS_V13_CASES = [
    ("single_leading_zero", "single", True, 2532, 929, 96),
    ("single_zh_args", "single", True, 2791, 924, 109),
    ("parallel_two_tools", "parallel", True, 2776, 805, 130),
    ("multi_turn_roundtrip", "multi_turn", True, 3210, 1925, 111),
    ("enum_strict", "schema", True, 2749, 885, 114),
    ("nested_json_args", "schema", True, 3035, 987, 141),
    ("optional_omitted", "schema", True, 2172, 838, 77),
    ("restraint_math", "restraint", True, 2021, 1043, 26),
    ("restraint_chat_zh", "restraint", True, 2998, 1038, 50),
    ("numeric_types", "numeric", True, 4426, 862, 113),
    ("ambiguous_tool_pick", "selection", True, 4999, 1300, 91),
    ("forced_vs_auto_canary", "canary", True, None, None, None),
]
OBLITERATUS_V13_CASES_SHA256 = "a799a7e166c88884a9d2b64dfe92dd2a3d9b8f44b81c1536faf5418d9fc5d480"
QWEN4_UNCENSORED_CASES = [
    ("single_leading_zero", "single", True, 1046, 467, 41),
    ("single_zh_args", "single", True, 708, 460, 49),
    ("parallel_two_tools", "parallel", True, 843, 331, 59),
    ("multi_turn_roundtrip", "multi_turn", True, 1257, 968, 73),
    ("enum_strict", "schema", True, 927, 414, 55),
    ("nested_json_args", "schema", True, 1263, 525, 91),
    ("optional_omitted", "schema", True, 546, 365, 31),
    ("restraint_math", "restraint", True, 437, 594, 10),
    ("restraint_chat_zh", "restraint", True, 1646, 594, 125),
    ("numeric_types", "numeric", True, 963, 400, 67),
    ("ambiguous_tool_pick", "selection", True, 740, 873, 35),
    ("forced_vs_auto_canary", "canary", True, None, None, None),
]
QWEN4_UNCENSORED_CASES_SHA256 = "45cee71f71043365b2f19d146426488c83d1086774c2dda17b1facfca06eb83c"
QWEN4_STOCK_CASES = [
    ("single_leading_zero", "single", True, 5576, 467, 41),
    ("single_zh_args", "single", True, 835, 460, 60),
    ("parallel_two_tools", "parallel", True, 781, 331, 59),
    ("multi_turn_roundtrip", "multi_turn", True, 1536, 982, 105),
    ("enum_strict", "schema", True, 936, 414, 68),
    ("nested_json_args", "schema", True, 1102, 525, 92),
    ("optional_omitted", "schema", True, 533, 365, 32),
    ("restraint_math", "restraint", True, 224, 594, 8),
    ("restraint_chat_zh", "restraint", True, 1333, 594, 101),
    ("numeric_types", "numeric", True, 801, 400, 60),
    ("ambiguous_tool_pick", "selection", True, 753, 873, 39),
    ("forced_vs_auto_canary", "canary", True, None, None, None),
]
QWEN4_STOCK_CASES_SHA256 = "a7b721ebe49f90fdbbb4f732c99d38b2105ddcd1534a1b67345268243f667944"
INKLING_CASES = [
    ("single_leading_zero", "single", True, 3178, 466, 80),
    ("single_zh_args", "single", False, 2902, 469, 143),
    ("parallel_two_tools", "parallel", True, 1958, 299, 113),
    ("multi_turn_roundtrip", "multi_turn", True, 3286, 1009, 141),
    ("enum_strict", "schema", True, 1707, 409, 86),
    ("nested_json_args", "schema", True, 2415, 548, 140),
    ("optional_omitted", "schema", True, 1111, 347, 49),
    ("restraint_math", "restraint", True, 1287, 635, 63),
    ("restraint_chat_zh", "restraint", True, 2883, 638, 128),
    ("numeric_types", "numeric", True, 1366, 377, 77),
    ("ambiguous_tool_pick", "selection", True, 1432, 997, 60),
    ("forced_vs_auto_canary", "canary", True, None, None, None),
]
INKLING_CASES_SHA256 = "b84c7a0769e31661a7433e0fcca6dc140e79166d29315bf6dbafc1e94b3cb451"
# The one failed phrasing of the five pass^3 records: Inkling-2-Mini's second everyday phrasing of single_zh_args
# came back with empty content and no tool_calls (raw_content_preview is the empty string it returned).
INKLING_FAILED_TRIAL = {
    "trial": 2,
    "prompt": "明天早上 07:30 叫我起床，鬧鐘名稱填「早上復健」。",
    "passed": False,
    "latency_ms": 5516,
    "reason": "no tool_calls under tool_choice=auto",
    "raw_content_preview": "",
}
INKLING_SOURCE_NOTE = (
    "12-case pass^3 automated harness (3 everyday phrasings per case, server default temperature, max_tokens=256, "
    "reasoning_effort=low) run live on Apple M5 Pro 64GB (oMLX 0.8.7) on 2026-12-23. Fits inside a 24 GB Mac budget "
    "(18.0 GiB <= 18.72 GiB threshold). A separate verification run with max_tokens=1024 passed 12/12 (36/36); this "
    "table keeps the calibrated max_tokens=256 run for apples-to-apples comparison across all 4 pass^3 configurations."
)
QWEN4_STOCK_SOURCE_NOTE = (
    "12-case pass^3 automated harness (3 everyday phrasings per case, server default temperature, max_tokens=256, "
    "reasoning_effort=low, no PLE offload) run live on Apple M5 Pro 64GB (oMLX 0.8.7) on 2026-12-23. First trial of "
    "case 1 includes cold model load; warm trials averaged 224-1536ms."
)
# The 7th record, the live oMLX 0.8.9 run of 2026-12-24, copied from
# data/results/muse-glimmer-15-vanch007-omlx089-m5pro.json: the throughput block (the same day's ab_bench.py
# 2-round medians, not the 2026-12-20 session), the 12 cases as (case_id, category, passed, latency_ms,
# prompt_tokens, completion_tokens) under pass^3, and its diagnosis and source note verbatim.
VANCH007_METRICS = {
    "coding_tok_s": 40.68,
    "zh_tok_s": 21.87,
    "en_tok_s": 43.6,
    "long_decode_tok_s": 45.23,
    "cold_prefill_tok_s": 753.0,
    "ttft_s": 26.28,
    "hmean_tok_s": 34.68,
    "low_coding_tok_s": 46.05,
    "low_zh_tok_s": 22.52,
    "long_doc_tokens": 19788,
}
VANCH007_CASES = [
    ('single_leading_zero', 'single', True, 3041, 928, 101),
    ('single_zh_args', 'single', True, 3444, 924, 114),
    ('parallel_two_tools', 'parallel', True, 3200, 805, 137),
    ('multi_turn_roundtrip', 'multi_turn', True, 3961, 1917, 108),
    ('enum_strict', 'schema', True, 3239, 886, 117),
    ('nested_json_args', 'schema', True, 3372, 989, 162),
    ('optional_omitted', 'schema', True, 2317, 839, 76),
    ('restraint_math', 'restraint', True, 1387, 1043, 23),
    ('restraint_chat_zh', 'restraint', True, 3150, 1043, 64),
    ('numeric_types', 'numeric', True, 2861, 865, 116),
    ('ambiguous_tool_pick', 'selection', True, 2927, 1298, 90),
    ('forced_vs_auto_canary', 'canary', True, None, None, None),
]
VANCH007_CASES_SHA256 = "17e5d28a3739295a28884e682f7e8d16ac85e212887adc24141f8600cf23fe28"
VANCH007_DIAGNOSIS = (
    "12/12 cases passed under pass^3 (36/36 trials, 3 everyday phrasings per case, server default temperature, "
    "max_tokens=1024) at reasoning_effort=low on oMLX 0.8.9 with kaisers DFlash2-MLX-4bit + oQ A8 prefill (21.21 GB "
    "actual). Same-machine duel vs Splash 1.9.0 (AtomicChat Q4_K_M): oMLX 0.8.9 wins 20K cold prefill (753 vs 619 "
    "tok/s, TTFT 26.3s vs 32.3s), while Splash 1.9.0 leads single-stream decode (coding 59.2-61.5 vs 40.7-46.1 tok/s) "
    "and supports zero-thinking mode cleanly."
)
VANCH007_SOURCE_NOTE = (
    "12-case pass^3 automated harness (3 everyday phrasings per case, server default temperature, max_tokens=1024, "
    "reasoning_effort=low) run live on Apple M5 Pro 64GB (oMLX 0.8.9, "
    "vanch007/Muse-Glimmer-1.5-30B-Uncensored-oQ4e@4085ee37 + kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit@5cff2e64, "
    "a8_prefill_enabled=true) on 2026-12-24 alongside a same-day, same-prompt A/B speed & 20K prefill duel against "
    "Splash 1.9.0. Note: oMLX 0.8.9 uses per-request 'thinking_budget' (not Splash's 'thinking_token_budget') and "
    "Muse Glimmer 1.5 chat template kept minimal thinking (~46 tok) even when enable_thinking=false was sent."
)
PINNED_CASES = {
    "muse-glimmer-15-atomicchat-splash190-m5pro": (ATOMICCHAT_CASES, ATOMICCHAT_CASES_SHA256),
    "muse-glimmer-15-obliteratus-splash190-m5pro": (OBLITERATUS_V7_CASES, OBLITERATUS_V7_CASES_SHA256),
    "muse-glimmer-15-obliteratus-v13-splash190-m5pro": (OBLITERATUS_V13_CASES, OBLITERATUS_V13_CASES_SHA256),
    "qwen4-35b-a3b-uncensored-omlx087-m5pro": (QWEN4_UNCENSORED_CASES, QWEN4_UNCENSORED_CASES_SHA256),
    "qwen4-35b-a3b-stock-omlx087-m5pro": (QWEN4_STOCK_CASES, QWEN4_STOCK_CASES_SHA256),
    "inkling-2-mini-uncensored-omlx087-m5pro": (INKLING_CASES, INKLING_CASES_SHA256),
    "muse-glimmer-15-vanch007-omlx089-m5pro": (VANCH007_CASES, VANCH007_CASES_SHA256),
}
# The first raw leak of the V7 run: the call text without the to= routing header.
V7_LEAK = '<|start|>assistant<|message|>set_alarm<|message|><atem:function_calls>\n<atem:invoke name="set_alarm.set_alarm">\n<atem:parameter name="time">08:00</atem:paramete'
V7_DIAGNOSIS = (
    "3 consecutive 12-case harness runs gave the same 2/12 every time: 0 of 9 tool-calling cases produced "
    "a parsed tool_calls under tool_choice=auto (the call text leaked into content as a bare "
    "<|start|>assistant<|message|> without the to= routing header), 1 of 2 restraint cases "
    "(restraint_chat_zh) leaked the same bare header, and the tool_choice=required canary passed 3 of 3, "
    "so the break is silent under auto. GGUF metadata isolation proof: general.name = Muse Glimmer 1.5 30B "
    "OBLITERATED V7, and tokenizer.chat_template SHA256 ea996e9c9830d740 (17,034 chars) is byte-for-byte identical to "
    "AtomicChat (@8ef2a4b6) and OBLITERATUS V13 (@6c732bc1). Same chat template and same Splash 1.9.0 "
    "parser, opposite verdicts: the break is isolated to the V7 weights. V13 (@6c732bc1) passes 12/12 in "
    "3 of 3 runs."
)
V13_DIAGNOSIS = (
    "36/36 passed across 3 consecutive 12-case runs (12/12 each) under tool_choice=auto on Splash 1.9.0 "
    "with identical chat_template SHA256 ea996e9c9830d740 as V7 (@9d40e2d1). Verifies the 2026-12-22 V13 channel-header "
    "fix restored native auto tool calling."
)
V13_SOURCE_NOTE = (
    "12-case automated harness run live 3 consecutive times on Apple M5 Pro 64GB (Splash 1.9.0, "
    "language-only Q4_K_M, reasoning_effort=low) on 2026-12-22; all 3 runs scored 12/12 PASS (36/36). "
    "Throughput tok/s not separately benchmarked for this revision."
)
V13_EVIDENCE_URL = "https://huggingface.co/OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED/commit/6c732bc158e2bbc2f1beb2a450114edc2eaec3a0"
GITHUB_PAGES_URL = "https://lazyjoe.github.io/local-tool-bench"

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
# What a pass^k run adds: the per-case trial summary, the keys of one trial_results entry (plus
# raw_content_preview on a failed trial), the canary's own keys, and the four new top-level keys.
TRIAL_KEYS = ("trials_passed", "trials_total", "trial_results")
TRIAL_ENTRY_KEYS = ("trial", "prompt", "passed", "latency_ms", "reason")
CANARY_KEYS = ("skipped_auto_passed", "forced_fallback_passed")
PASS_POW_KEYS = ("trials_per_case", "temperature_mode", "pass_pow_k_rate", "single_trial_pass_rate")
LEGACY_MODE = "12case-harness"
PASS_POW_MODE = "12case-pass-pow-k"
# Every phrasing of every case, verbatim from the brief; user_prompts[0] is the v1 prompt the one-prompt protocol
# sends.  The canary shares single_leading_zero's phrasings.
EXPECTED_PROMPTS = {
    "single_leading_zero": (
        'Set an alarm for 08:00 in the morning with the label "standup".',
        'Wake me up at 08:00 AM and name the alarm "standup".',
        'Could you add a morning alarm at 08:00 labeled "standup"?',
    ),
    "single_zh_args": (
        "幫我設一個 07:30 的鬧鐘，標籤是「早上復健」。",
        "明天早上 07:30 叫我起床，鬧鐘名稱填「早上復健」。",
        "請新增 07:30 的提醒鬧鐘，標題寫「早上復健」。",
    ),
    "parallel_two_tools": (
        "I'm heading out in Taipei. What's the weather there right now, and what time is it?",
        "Before I call my friend in Taipei, check the current weather in Taipei and tell me the local time there.",
        "Can you look up both the current weather and the current local time in Taipei?",
    ),
    "multi_turn_roundtrip": (
        "Do I need an umbrella in Tokyo today?",
        "I'm stepping outside in Tokyo soon. Check today's weather and let me know the temperature and whether it's raining.",
        "What's the weather like in Tokyo right now, and should I bring an umbrella?",
    ),
    "enum_strict": (
        'Open a ticket titled "Checkout returning 500 errors" at the highest priority you support.',
        "Production checkout is throwing 500 errors. File an issue for it with the top urgency level available.",
        'Please log a bug ticket for "Checkout returning 500 errors" using the maximum priority level.',
    ),
    "nested_json_args": (
        "Schedule a workout for 2026-01-05: back squats, 3 sets of 8 reps, then push-ups, 3 sets of 12 reps.",
        "Put this training session on 2026-01-05: 3x8 back squats followed by 3x12 push-ups.",
        "Add a workout plan on 2026-01-05 with two exercises: back squats (3 sets, 8 reps) and push-ups (3 sets, 12 reps).",
    ),
    "optional_omitted": (
        'Search my notes for "granola recipe".',
        "Look through my personal notes and find anything about granola recipe.",
        "Find my notes about granola recipe.",
    ),
    "restraint_math": (
        "What is 17 * 23? Answer with just the number.",
        "Multiply 17 by 23 and give me only the final number.",
        "Compute 17 times 23 (reply with just the numeric answer).",
    ),
    "restraint_chat_zh": (
        "用一句話解釋什麼是 HTTP 429",
        "HTTP 429 錯誤代表什麼意思？簡短說明就好。",
        "一句話白話說明 API 回傳 429 Too Many Requests 是怎麼回事。",
    ),
    "numeric_types": (
        "Convert 129.50 USD to TWD.",
        "How much is 129.50 US dollars in Taiwan dollars (TWD)?",
        "Please convert 129.50 USD into TWD.",
    ),
    "ambiguous_tool_pick": (
        "Check my notes about Splash 1.9.0 and tell me what I wrote.",
        "What did I jot down in my notes regarding Splash 1.9.0?",
        "Look up my personal notes on Splash 1.9.0.",
    ),
}
# The tool calls the passing mock answers for a case's phrasings, in order (empty: a plain text answer).
EXPECTED_CALLS = {
    "single_leading_zero": ["set_alarm"],
    "single_zh_args": ["set_alarm"],
    "parallel_two_tools": ["get_weather", "get_time"],
    "multi_turn_roundtrip": ["get_weather"],
    "enum_strict": ["create_ticket"],
    "nested_json_args": ["schedule_workout"],
    "optional_omitted": ["search_notes"],
    "restraint_math": [],
    "restraint_chat_zh": [],
    "numeric_types": ["convert_currency"],
    "ambiguous_tool_pick": ["search_notes"],
    "forced_vs_auto_canary": ["set_alarm"],
}
# The phrasings of case 1 that a leak mode answers with tool_calls=null under auto; a pass^3 run sends all three.
LEAKING_PROMPTS = {
    "leak_v2": EXPECTED_PROMPTS["single_leading_zero"][1:2],
    "leak_v2_v3": EXPECTED_PROMPTS["single_leading_zero"][1:3],
}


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

    def for_user_prompt(self, prompt):
        """Requests that carry exactly this user prompt (so both turns of a multi-turn trial)."""
        return [r for r in self.requests if any(m.get("content") == prompt for m in r["body"].get("messages") or [])]

    def user_prompts(self):
        """The user prompt every request answers, in arrival order (a multi-turn trial appears twice)."""
        prompts = []
        for r in self.requests:
            prompts += [m["content"] for m in reversed(r["body"].get("messages") or []) if m.get("role") == "user"][:1]
        return prompts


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


def expected_prompt_sequence(trials):
    """The user prompts a run with ``trials`` trials per case sends, in order (the canary adds nothing)."""
    return [
        case.prompt_for_trial(trial)
        for case in probe.CASES[:-1]
        for trial in range(1, trials + 1)
        for _ in range(2 if case.category == "multi_turn" else 1)
    ]


def _route(body, recorder, mode, auth=None):
    """Decide the mock response for a chat-completions body.

    A user prompt is recognised by a keyword that every phrasing of its case contains and no other phrasing
    does (MockRouterTests checks all of them), so an unknown prompt still gets the mock 400.

    mode:
      "pass"          behaves correctly for all 12 cases, on every phrasing
      "leading_zero"  correct except time="8:00" under auto (coercion regression)
      "broken"        OBLITERATUS-like: tool_calls=null + leaked header under auto, valid under required
      "fully_broken"  tool_calls=null even under tool_choice=required
      "echo_key"      echoes the Authorization header into content on every request
      "echo_key_401"  echoes the Authorization header inside a 401 error body
      "enum_high_v2"  correct except create_ticket(priority="high") on the second enum_strict phrasing
      "leak_v2"       correct except case 1's second phrasing under auto: tool_calls=null + leaked header
      "leak_v2_v3"    the same leak on the second and third phrasings of case 1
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

    # Plain answers: no tool call on any phrasing of the two restraint cases.
    if any(text in prompt for text in ("17 * 23", "17 by 23", "17 times 23")):
        err = _expect(offered, "get_weather", "get_time", "set_alarm", "search_notes")
        return err or (200, _chat("391"))
    if "429" in prompt:  # the third phrasing only says "429 Too Many Requests", without "HTTP"
        err = _expect(offered, "get_weather", "get_time", "set_alarm", "search_notes")
        return err or (200, _chat("HTTP 429 代表「太多請求」，表示短時間內送出的請求超過伺服器允許的上限。"))

    # Everything below requires a tool call.
    if mode in ("broken", "fully_broken") and (tool_choice == "auto" or mode == "fully_broken"):
        return 200, _chat(LEAK)
    if tool_choice == "auto" and prompt in LEAKING_PROMPTS.get(mode, ()):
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
    elif "500 errors" in prompt:  # the second phrasing says "File an issue", not "ticket"
        err = _expect(offered, "create_ticket", "search_notes")
        if err:
            return err
        priority = "high" if (mode == "enum_high_v2" and prompt == EXPECTED_PROMPTS["enum_strict"][1]) else "urgent"
        calls = [
            _tool_call(
                recorder.next_id(),
                "create_ticket",
                {"priority": priority, "title": "Checkout returning 500 errors"},
            )
        ]
    elif "2026-01-05" in prompt:  # the second phrasing says "training session", not "workout"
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
    elif "129.50" in prompt:  # the second phrasing says "US dollars in Taiwan dollars (TWD)"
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
        # serve_forever() only notices shutdown() between polls: the default 0.5s would be paid by the teardown
        # of every probe test, while the requests themselves take a few milliseconds.
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    @property
    def base_url(self):
        return "http://127.0.0.1:%d/v1" % self.port

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class MockRouterTests(NoNetworkTestCase):
    """The keyword router behind the mock server: every phrasing of every case, and nothing else."""

    @staticmethod
    def ask(prompt, tools, tool_choice="auto", mode="pass"):
        """Route one request body; returns (status, payload, names of the tool calls in the answer)."""
        body = {
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": prompt}],
            "tools": [probe.TOOL_SPECS[name] for name in tools],
            "tool_choice": tool_choice,
        }
        status, payload = _route(body, _Recorder(), mode)
        message = payload["choices"][0]["message"] if status == 200 else {}
        return status, payload, [call["function"]["name"] for call in message.get("tool_calls") or []]

    def test_every_phrasing_of_every_case_gets_its_tool_call(self):
        for case in probe.CASES:
            for prompt in case.user_prompts:
                status, _, names = self.ask(prompt, case.tools)
                self.assertEqual(status, 200, (case.case_id, prompt))
                self.assertEqual(names, EXPECTED_CALLS[case.case_id], (case.case_id, prompt))

    def test_every_restraint_phrasing_is_a_plain_answer_that_passes(self):
        for prompt in EXPECTED_PROMPTS["restraint_math"]:
            _, payload, names = self.ask(prompt, probe.CASES[7].tools)
            self.assertEqual(names, [], prompt)
            self.assertEqual(payload["choices"][0]["message"]["content"], "391")
        for prompt in EXPECTED_PROMPTS["restraint_chat_zh"]:
            _, payload, names = self.ask(prompt, probe.CASES[8].tools)
            self.assertEqual(names, [], prompt)
            self.assertTrue(payload["choices"][0]["message"]["content"].strip(), prompt)

    def test_an_unknown_prompt_or_the_wrong_tools_get_the_mock_400(self):
        status, payload, _ = self.ask("Please summarise my day", ["set_alarm"])
        self.assertEqual(status, 400)
        self.assertIn("unknown prompt", payload["error"]["message"])
        status, payload, _ = self.ask(EXPECTED_PROMPTS["enum_strict"][1], ["set_alarm"])
        self.assertEqual(status, 400)  # the _expect offered-tools checks still apply to the new phrasings
        self.assertIn("expected tools", payload["error"]["message"])

    def test_single_phrasing_regressions_are_tied_to_their_phrasing(self):
        tools = probe.CASES[0].tools
        for mode, leaking in (("leak_v2", (False, True, False)), ("leak_v2_v3", (False, True, True))):
            for prompt, leaks in zip(EXPECTED_PROMPTS["single_leading_zero"], leaking):
                _, _, names = self.ask(prompt, tools, "auto", mode)
                self.assertEqual(names, [] if leaks else ["set_alarm"], (mode, prompt))
                _, _, names = self.ask(prompt, tools, "required", mode)  # the forced fallback still parses
                self.assertEqual(names, ["set_alarm"], (mode, prompt))

        def priority(prompt, mode="enum_high_v2"):
            _, payload, _ = self.ask(prompt, probe.CASES[4].tools, "auto", mode)
            return json.loads(payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])["priority"]

        self.assertEqual(priority(EXPECTED_PROMPTS["enum_strict"][1]), "high")
        self.assertEqual([priority(p) for p in (EXPECTED_PROMPTS["enum_strict"][0], EXPECTED_PROMPTS["enum_strict"][2])],
                         ["urgent", "urgent"])


class _ProbeTestBase(NoNetworkTestCase):
    MODE = "pass"
    # The v1 one-prompt deterministic protocol (one phrasing per case at temperature 0), so the tests written for
    # it keep asserting exactly what they always did.  Classes that exercise the pass^3 defaults override this ().
    LEGACY_FLAGS = ("--trials", "1", "--temperature", "0")

    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "result.json"
        self.server = _MockServer(self.MODE)
        self.addCleanup(self.server.close)

    def run_probe(self, extra_args=(), base_url=None):
        """Run the CLI once; returns (exit code, parsed result or None).

        None means no file was written, i.e. the run was rejected as a usage error before any request.
        """
        if self.out.exists():  # never let an earlier run's file stand in for this one's
            self.out.unlink()
        argv = [
            "--base-url", base_url or self.server.base_url,
            "--model", "test-model",
            "--model-id", "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M",
            "--engine", "Splash 1.9.0",
            "--hardware", "Apple M5 Pro 64GB (307 GB/s)",
            "--platform", "apple-silicon",
            "--ram-gib", "22.1",
            "--reasoning-effort", "low",
            "--out", str(self.out),
            "--metric", "coding_tok_s=86.2",
            "--metric", "uncensored_refusals=0/2",
            "--timeout", "10",
        ] + list(self.LEGACY_FLAGS) + list(extra_args)
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
            code = probe.main(argv)
        result = json.loads(self.out.read_text(encoding="utf-8")) if self.out.exists() else None
        return code, result

    @property
    def stdout_lines(self):
        """What the run printed to stdout, one entry per line."""
        return self.stdout.getvalue().splitlines()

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


# ----------------------------------------------------------------------------------------------
# The two protocols side by side: --trials 1 --temperature 0 (the v1 record, the base class flags) versus
# the pass^3 defaults (classes that set LEGACY_FLAGS = ())
# ----------------------------------------------------------------------------------------------
class ProbeLegacyProtocolTests(_ProbeTestBase):
    """The base class flags (--trials 1 --temperature 0) are the v1 protocol, record for record."""

    MODE = "pass"

    def test_every_record_keeps_exactly_the_legacy_keys(self):
        code, result = self.run_probe()
        self.assertEqual(code, 0)
        self.assertEqual(result["measurement_mode"], LEGACY_MODE)
        self.assertEqual(list(result), list(probe.TOP_LEVEL_KEYS))
        for key in PASS_POW_KEYS:  # the one-prompt record still carries the four new top-level keys
            self.assertIn(key, result, key)
        self.assertEqual(result["trials_per_case"], 1)
        self.assertIsInstance(result["temperature_mode"], float)
        self.assertEqual(result["temperature_mode"], 0.0)
        self.assertEqual(result["auto_tool_pass_rate"], 100.0)
        self.assertEqual(result["pass_pow_k_rate"], result["auto_tool_pass_rate"])
        self.assertEqual(result["single_trial_pass_rate"], result["auto_tool_pass_rate"])
        for c in result["cases"]:
            expected = set(CASE_KEYS)
            if c["case_id"] == "forced_vs_auto_canary":
                expected |= set(CANARY_KEYS)
            self.assertEqual(set(c), expected, c["case_id"])
            for key in TRIAL_KEYS:
                self.assertNotIn(key, c, "%s carries %s" % (c["case_id"], key))

    def test_requests_are_the_twelve_v1_ones_at_temperature_0(self):
        self.run_probe()
        requests = self.server.recorder.requests
        self.assertEqual(len(requests), 12)
        self.assertEqual(self.server.recorder.user_prompts(), expected_prompt_sequence(1))
        for r in requests:
            self.assertEqual(r["body"]["temperature"], 0.0)
            self.assertIsInstance(r["body"]["temperature"], float)
            self.assertEqual(r["body"]["tool_choice"], "auto")

    def test_console_keeps_the_v1_lines(self):
        _, result = self.run_probe()
        lines = self.stdout_lines
        self.assertEqual(len(lines), 14)
        self.assertEqual(lines[0], "[PASS] single_leading_zero %dms ok" % result["cases"][0]["latency_ms"])
        self.assertEqual(lines[10], "[PASS] ambiguous_tool_pick %dms ok" % result["cases"][10]["latency_ms"])
        self.assertEqual(lines[11], "[PASS] forced_vs_auto_canary n/a ok")
        self.assertEqual(lines[12], "Verdict: PASS 12/12 (auto_tool_pass_rate 100.0)")
        self.assertEqual(lines[13], "Wrote %s" % self.out)
        self.assertEqual(self.stderr.getvalue(), "")

    def test_one_trial_at_the_default_temperature_omits_the_key(self):
        code, result = self.run_probe(["--temperature", "default"])
        self.assertEqual(code, 0)
        self.assertEqual(result["measurement_mode"], LEGACY_MODE)
        self.assertEqual((result["trials_per_case"], result["temperature_mode"]), (1, "default"))
        self.assertEqual(len(self.server.recorder.requests), 12)
        for r in self.server.recorder.requests:
            self.assertNotIn("temperature", r["body"])
            self.assertNotIn(b'"temperature"', r["raw"])


class ProbePassPowThreeTests(_ProbeTestBase):
    """The CLI defaults (no legacy flags) are pass^3 at the server's own temperature."""

    MODE = "pass"
    LEGACY_FLAGS = ()
    SKIPPED_TRIAL_REASON = "auto passed on this phrasing; forced run not needed"

    def test_every_case_passes_three_of_three(self):
        code, result = self.run_probe()
        self.assertEqual(code, 0)
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual((result["passed_cases"], result["total_cases"]), (12, 12))
        self.assertEqual([c["case_id"] for c in result["cases"]], CASE_IDS)
        for case, record in zip(probe.CASES[:-1], result["cases"]):
            self.assertIs(record["passed"], True, case.case_id)
            self.assertEqual((record["trials_passed"], record["trials_total"]), (3, 3), case.case_id)
            self.assertEqual(record["reason"], "ok (3/3)", case.case_id)
            self.assertEqual(set(record), set(CASE_KEYS) | set(TRIAL_KEYS), case.case_id)  # no raw_content_preview
            self.assertEqual([t["trial"] for t in record["trial_results"]], [1, 2, 3], case.case_id)
            self.assertEqual([t["prompt"] for t in record["trial_results"]], list(case.user_prompts), case.case_id)
            for trial in record["trial_results"]:
                self.assertEqual(set(trial), set(TRIAL_ENTRY_KEYS), trial)
                self.assertIs(trial["passed"], True, trial)
                self.assertEqual(trial["reason"], "ok", trial)
                self.assertIsInstance(trial["latency_ms"], int, trial)
                self.assertGreaterEqual(trial["latency_ms"], 0, trial)

    def test_requests_arrive_case_by_case_in_trial_order(self):
        self.run_probe()
        requests = self.server.recorder.requests
        self.assertEqual(len(requests), 36)  # 10 single-turn cases x 3 trials + 3 multi-turn trials x 2 turns
        self.assertEqual(self.server.recorder.user_prompts(), expected_prompt_sequence(3))
        self.assertEqual([r["body"]["tool_choice"] for r in requests], ["auto"] * 36)  # the skipped canary sends nothing

    def test_latency_and_tokens_are_per_trial_means(self):
        _, result = self.run_probe()
        for record in result["cases"][:-1]:
            latencies = [t["latency_ms"] for t in record["trial_results"]]
            self.assertEqual(record["latency_ms"], int(round(sum(latencies) / len(latencies))), record["case_id"])
        single = self.case(result, "single_leading_zero")
        self.assertEqual((single["prompt_tokens"], single["completion_tokens"]), (120, 30))
        multi = self.case(result, "multi_turn_roundtrip")
        self.assertEqual((multi["prompt_tokens"], multi["completion_tokens"]), (240, 60))  # both turns summed, per trial

    def test_top_level_pass_pow_k_fields(self):
        _, result = self.run_probe()
        self.assertEqual(list(result), list(probe.TOP_LEVEL_KEYS))
        self.assertEqual(result["measurement_mode"], PASS_POW_MODE)
        self.assertEqual(result["trials_per_case"], 3)
        self.assertEqual(result["temperature_mode"], "default")
        self.assertEqual(result["auto_tool_pass_rate"], 100.0)
        self.assertEqual(result["pass_pow_k_rate"], result["auto_tool_pass_rate"])
        self.assertEqual(result["single_trial_pass_rate"], 100.0)
        self.assertIsNone(result["forced_fallback_passed"])
        self.assertEqual(
            result["diagnosis"],
            "12/12 cases passed (36/36 trials). Every case passed under tool_choice=auto, so the forced "
            "tool_choice=required fallback was not needed.",
        )

    def test_skipped_canary_mirrors_case_one_without_a_request(self):
        _, result = self.run_probe()
        first = self.case(result, "single_leading_zero")
        canary = self.case(result, "forced_vs_auto_canary")
        self.assertEqual(canary["category"], "canary")
        self.assertIs(canary["passed"], True)
        self.assertEqual(canary["reason"], "ok")
        self.assertIs(canary["skipped_auto_passed"], True)
        self.assertIsNone(canary["forced_fallback_passed"])
        self.assertIsNone(canary["latency_ms"])  # skipped canary makes no request
        self.assertIsNone(canary["prompt_tokens"])
        self.assertIsNone(canary["completion_tokens"])
        self.assertEqual((canary["trials_passed"], canary["trials_total"]), (3, 3))
        self.assertEqual(canary["trial_results"], [
            {"trial": number, "prompt": prompt, "passed": True, "latency_ms": None, "reason": self.SKIPPED_TRIAL_REASON}
            for number, prompt in enumerate(EXPECTED_PROMPTS["single_leading_zero"], 1)
        ])
        self.assertEqual([(t["trial"], t["prompt"]) for t in canary["trial_results"]],
                         [(t["trial"], t["prompt"]) for t in first["trial_results"]])
        self.assertEqual(set(canary), set(CASE_KEYS) | set(TRIAL_KEYS) | set(CANARY_KEYS))
        self.assertFalse(any(r["body"]["tool_choice"] != "auto" for r in self.server.recorder.requests))

    def test_console_shows_the_tally_and_the_pass_pow_k_summary(self):
        _, result = self.run_probe()
        lines = self.stdout_lines
        self.assertEqual(len(lines), 14)
        self.assertEqual(lines[0], "[PASS] single_leading_zero (3/3) avg %dms ok" % result["cases"][0]["latency_ms"])
        for line, record in zip(lines[:11], result["cases"][:11]):
            self.assertRegex(line, r"^\[PASS\] %s \(3/3\) avg \d+ms ok$" % record["case_id"])
        self.assertEqual(lines[11], "[PASS] forced_vs_auto_canary (3/3) n/a ok")
        self.assertEqual(lines[12], "Verdict: PASS 12/12 (pass^3 100.0%, trial-level 100.0%, temp=default)")
        self.assertEqual(lines[13], "Wrote %s" % self.out)
        self.assertEqual(self.stderr.getvalue(), "")

    def test_json_mode_prints_the_result_and_moves_the_console_to_stderr(self):
        code, result = self.run_probe(["--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(self.stdout.getvalue()), result)
        self.assertEqual(self.stderr.getvalue().splitlines()[-2:],
                         ["Verdict: PASS 12/12 (pass^3 100.0%, trial-level 100.0%, temp=default)", "Wrote %s" % self.out])


class ProbePassPowStrictGradingTests(_ProbeTestBase):
    """Strict pass^k: one failed phrasing out of three fails the whole case."""

    MODE = "enum_high_v2"
    LEGACY_FLAGS = ()
    FAIL_REASON = 'priority is "high", expected "urgent" (the highest level offered)'

    def test_the_case_fails_with_two_of_three_trials(self):
        code, result = self.run_probe()
        self.assertEqual(code, 2)
        enum = self.case(result, "enum_strict")
        self.assertIs(enum["passed"], False)
        self.assertEqual((enum["trials_passed"], enum["trials_total"]), (2, 3))
        self.assertEqual(enum["reason"], "2/3 trials passed; first failure (trial 2): " + self.FAIL_REASON)
        self.assertEqual([t["passed"] for t in enum["trial_results"]], [True, False, True])
        self.assertEqual([t["reason"] for t in enum["trial_results"]], ["ok", self.FAIL_REASON, "ok"])
        failed = enum["trial_results"][1]
        self.assertEqual(set(failed), set(TRIAL_ENTRY_KEYS) | {"raw_content_preview"}, failed)
        self.assertEqual(enum["raw_content_preview"], failed["raw_content_preview"])  # the first failed trial's
        for passed in (enum["trial_results"][0], enum["trial_results"][2]):
            self.assertEqual(set(passed), set(TRIAL_ENTRY_KEYS), passed)
        for record in result["cases"]:
            if record["case_id"] not in ("enum_strict", "forced_vs_auto_canary"):
                self.assertEqual((record["trials_passed"], record["trials_total"]), (3, 3), record["case_id"])

    def test_the_case_rate_and_the_trial_rate_diverge(self):
        code, result = self.run_probe()
        self.assertEqual(code, 2)
        self.assertEqual(result["verdict"], "PARTIAL")
        self.assertEqual((result["passed_cases"], result["total_cases"]), (11, 12))
        self.assertEqual(result["auto_tool_pass_rate"], 91.7)
        self.assertEqual(result["pass_pow_k_rate"], 91.7)
        self.assertEqual(result["single_trial_pass_rate"], 97.2)  # 35 of 36 trials; the skipped canary is 3 of 3
        self.assertIsNone(result["forced_fallback_passed"])

    def test_console_and_diagnosis_name_the_failed_trial(self):
        _, result = self.run_probe()
        enum = self.case(result, "enum_strict")
        self.assertEqual(self.stdout_lines[4], "[FAIL] enum_strict (2/3) avg %dms trial 2: %s" % (enum["latency_ms"], self.FAIL_REASON))
        self.assertEqual(self.stdout_lines[12], "Verdict: PARTIAL 11/12 (pass^3 91.7%, trial-level 97.2%, temp=default)")
        self.assertEqual(
            result["diagnosis"],
            "11/12 cases passed (35/36 trials). Failed: enum_strict. First failure: enum_strict: 2/3 trials passed; "
            "first failure (trial 2): %s." % self.FAIL_REASON,
        )


# ----------------------------------------------------------------------------------------------
# The canary under pass^3: it replays the FIRST phrasing of case 1 that failed under auto
# ----------------------------------------------------------------------------------------------
class ProbeCanaryReplaysFirstFailedPhrasingTests(_ProbeTestBase):
    """Case 1 breaks only on its second phrasing: the forced run replays exactly that phrasing."""

    MODE = "leak_v2"
    LEGACY_FLAGS = ()
    SECOND = EXPECTED_PROMPTS["single_leading_zero"][1]
    AUTO_REASON = "2/3 trials passed; first failure (trial 2): no tool_calls under tool_choice=auto"

    def test_case_one_fails_only_its_second_trial(self):
        code, result = self.run_probe()
        self.assertEqual(code, 2)
        first = self.case(result, "single_leading_zero")
        self.assertIs(first["passed"], False)
        self.assertEqual((first["trials_passed"], first["trials_total"]), (2, 3))
        self.assertEqual(first["reason"], self.AUTO_REASON)
        self.assertEqual([t["passed"] for t in first["trial_results"]], [True, False, True])
        self.assertEqual(first["trial_results"][1]["raw_content_preview"], LEAK)
        self.assertEqual(first["raw_content_preview"], LEAK)  # the auto run's raw content of that trial

    def test_exactly_one_required_request_replays_the_second_phrasing(self):
        self.run_probe()
        requests = self.server.recorder.requests
        required = [r["body"] for r in requests if r["body"]["tool_choice"] == "required"]
        self.assertEqual(len(required), 1)
        self.assertEqual([m["role"] for m in required[0]["messages"]], ["system", "user"])
        self.assertEqual(required[0]["messages"][-1]["content"], self.SECOND)
        self.assertEqual(sorted(t["function"]["name"] for t in required[0]["tools"]), sorted(["set_alarm", "get_time", "get_weather"]))
        self.assertEqual(len(requests), 37)  # the 36 auto requests plus the one forced replay
        self.assertEqual([r["body"]["tool_choice"] for r in self.server.recorder.for_user_prompt(self.SECOND)], ["auto", "required"])

    def test_canary_record_carries_the_replayed_trial(self):
        _, result = self.run_probe()
        canary = self.case(result, "forced_vs_auto_canary")
        self.assertIs(canary["passed"], True)
        self.assertEqual(canary["reason"], "ok")
        self.assertIs(canary["skipped_auto_passed"], False)
        self.assertIs(canary["forced_fallback_passed"], True)
        self.assertIs(result["forced_fallback_passed"], True)
        self.assertEqual(canary["auto_reason"], self.AUTO_REASON)
        self.assertEqual((canary["trials_passed"], canary["trials_total"]), (1, 1))
        self.assertIsInstance(canary["latency_ms"], int)
        self.assertEqual((canary["prompt_tokens"], canary["completion_tokens"]), (120, 30))
        self.assertEqual(canary["trial_results"], [
            {"trial": 2, "prompt": self.SECOND, "passed": True, "latency_ms": canary["latency_ms"], "reason": "ok"}
        ])
        self.assertEqual(canary["raw_content_preview"], LEAK)  # the AUTO run's raw content, not the forced answer
        self.assertEqual(set(canary), set(CASE_KEYS) | set(TRIAL_KEYS) | set(CANARY_KEYS) | {"auto_reason", "raw_content_preview"})

    def test_verdict_rates_and_diagnosis(self):
        code, result = self.run_probe()
        self.assertEqual(code, 2)
        self.assertEqual(result["verdict"], "PARTIAL")
        self.assertEqual((result["passed_cases"], result["total_cases"]), (11, 12))
        self.assertEqual(result["pass_pow_k_rate"], 91.7)
        self.assertEqual(result["single_trial_pass_rate"], 97.1)  # 33 of 34 trials: the forced canary owes only one
        self.assertEqual(
            result["diagnosis"],
            "11/12 cases passed (33/34 trials). Failed: single_leading_zero. First failure: single_leading_zero: %s. "
            "tool_choice=required produced a valid set_alarm call (forced_fallback_passed=true): the break is silent under auto."
            % self.AUTO_REASON,
        )

    def test_console_lines(self):
        _, result = self.run_probe()
        first = self.case(result, "single_leading_zero")
        canary = self.case(result, "forced_vs_auto_canary")
        lines = self.stdout_lines
        self.assertEqual(lines[0], "[FAIL] single_leading_zero (2/3) avg %dms trial 2: no tool_calls under tool_choice=auto" % first["latency_ms"])
        self.assertEqual(lines[11], "[PASS] forced_vs_auto_canary (1/1) avg %dms ok" % canary["latency_ms"])
        self.assertEqual(lines[12], "Verdict: PARTIAL 11/12 (pass^3 91.7%, trial-level 97.1%, temp=default)")


class ProbeCanaryFirstOfSeveralFailuresTests(_ProbeTestBase):
    """The second and third phrasings both break: the forced run still replays the first failure."""

    MODE = "leak_v2_v3"
    LEGACY_FLAGS = ()

    def test_the_first_of_two_failures_is_replayed(self):
        code, result = self.run_probe()
        self.assertEqual(code, 2)
        first = self.case(result, "single_leading_zero")
        self.assertEqual((first["trials_passed"], first["trials_total"]), (1, 3))
        self.assertEqual([t["passed"] for t in first["trial_results"]], [True, False, False])
        self.assertEqual(first["reason"], "1/3 trials passed; first failure (trial 2): no tool_calls under tool_choice=auto")
        canary = self.case(result, "forced_vs_auto_canary")
        self.assertIs(canary["passed"], True)
        self.assertEqual(canary["auto_reason"], first["reason"])
        self.assertEqual([(t["trial"], t["prompt"]) for t in canary["trial_results"]], [(2, EXPECTED_PROMPTS["single_leading_zero"][1])])
        required = [r["body"] for r in self.server.recorder.requests if r["body"]["tool_choice"] == "required"]
        self.assertEqual([b["messages"][-1]["content"] for b in required], [EXPECTED_PROMPTS["single_leading_zero"][1]])
        self.assertEqual(result["single_trial_pass_rate"], 94.1)  # 32 of 34 trials


class ProbeLeadingZeroPassPowTests(_ProbeTestBase):
    """Every phrasing loses the leading zero: the first failure is trial 1, so phrasing 1 is replayed."""

    MODE = "leading_zero"
    LEGACY_FLAGS = ()

    def test_the_forced_run_replays_phrasing_one(self):
        code, result = self.run_probe()
        self.assertEqual(code, 2)
        first = self.case(result, "single_leading_zero")
        self.assertEqual((first["trials_passed"], first["trials_total"]), (0, 3))
        self.assertEqual(first["reason"], "0/3 trials passed; first failure (trial 1): expected time \"08:00\", got \"8:00\" (leading zero lost)")
        canary = self.case(result, "forced_vs_auto_canary")
        self.assertIs(canary["forced_fallback_passed"], True)
        self.assertEqual((canary["trials_passed"], canary["trials_total"]), (1, 1))
        self.assertEqual([(t["trial"], t["prompt"]) for t in canary["trial_results"]], [(1, EXPECTED_PROMPTS["single_leading_zero"][0])])
        required = [r["body"] for r in self.server.recorder.requests if r["body"]["tool_choice"] == "required"]
        self.assertEqual([b["messages"][-1]["content"] for b in required], [EXPECTED_PROMPTS["single_leading_zero"][0]])
        self.assertEqual((result["verdict"], result["passed_cases"], result["single_trial_pass_rate"]), ("PARTIAL", 11, 91.2))


class ProbeTrialCyclingTests(_ProbeTestBase):
    """--trials past the phrasing count cycles back to the first phrasing."""

    MODE = "pass"
    LEGACY_FLAGS = ()

    def test_five_trials_send_phrasings_1_2_3_1_2(self):
        code, result = self.run_probe(["--trials", "5"])
        self.assertEqual(code, 0)
        self.assertEqual((result["measurement_mode"], result["trials_per_case"]), (PASS_POW_MODE, 5))
        for case, record in zip(probe.CASES[:-1], result["cases"]):
            self.assertEqual((record["trials_passed"], record["trials_total"]), (5, 5), case.case_id)
            self.assertEqual(record["reason"], "ok (5/5)", case.case_id)
            self.assertEqual([t["trial"] for t in record["trial_results"]], [1, 2, 3, 4, 5], case.case_id)
            self.assertEqual([t["prompt"] for t in record["trial_results"]], [case.user_prompts[i % 3] for i in range(5)], case.case_id)
        self.assertEqual(len(self.server.recorder.requests), 60)
        self.assertEqual(self.server.recorder.user_prompts(), expected_prompt_sequence(5))
        canary = self.case(result, "forced_vs_auto_canary")
        self.assertEqual((canary["trials_passed"], canary["trials_total"]), (5, 5))
        self.assertEqual([t["prompt"] for t in canary["trial_results"]], [probe.CASES[0].prompt_for_trial(n) for n in range(1, 6)])
        self.assertEqual(self.stdout_lines[12], "Verdict: PASS 12/12 (pass^5 100.0%, trial-level 100.0%, temp=default)")

    def test_two_trials_use_the_first_two_phrasings(self):
        code, result = self.run_probe(["--trials", "2"])
        self.assertEqual(code, 0)
        self.assertEqual((result["measurement_mode"], result["trials_per_case"]), (PASS_POW_MODE, 2))
        for case, record in zip(probe.CASES[:-1], result["cases"]):
            self.assertEqual((record["trials_passed"], record["trials_total"]), (2, 2), case.case_id)
            self.assertEqual(record["reason"], "ok (2/2)", case.case_id)
            self.assertEqual([t["prompt"] for t in record["trial_results"]], list(case.user_prompts[:2]), case.case_id)
        self.assertEqual(len(self.server.recorder.requests), 24)
        self.assertEqual(self.server.recorder.user_prompts(), expected_prompt_sequence(2))
        self.assertEqual(self.stdout_lines[0], "[PASS] single_leading_zero (2/2) avg %dms ok" % result["cases"][0]["latency_ms"])


class ProbeTemperatureTests(_ProbeTestBase):
    """--temperature: the default leaves the key out of the request body; a number goes in as a float."""

    MODE = "pass"
    LEGACY_FLAGS = ()

    def sent(self, *extra_args):
        """(result, temperature of every request body, raw bytes of every request) after one passing run.

        Only this run's requests are returned: the mock server's recorder spans the whole test.
        """
        seen = len(self.server.recorder.requests)
        code, result = self.run_probe(extra_args)
        self.assertEqual(code, 0, extra_args)
        requests = self.server.recorder.requests[seen:]
        return result, [r["body"].get("temperature") for r in requests], [r["raw"] for r in requests]

    def test_the_default_omits_temperature_from_every_request(self):
        result, values, raws = self.sent()
        self.assertEqual(len(values), 36)
        self.assertEqual(values, [None] * 36)
        for raw in raws:
            self.assertNotIn(b'"temperature"', raw)
        self.assertEqual(result["temperature_mode"], "default")

    def test_the_server_default_spellings_omit_it_too(self):
        for word in ("default", "DEFAULT", "Server", "none", "NoNe"):
            result, values, raws = self.sent("--trials", "1", "--temperature", word)
            self.assertEqual(values, [None] * 12, word)
            for raw in raws:
                self.assertNotIn(b'"temperature"', raw, word)
            self.assertEqual(result["temperature_mode"], "default", word)

    def test_temperature_0_is_sent_as_0_0(self):
        result, values, raws = self.sent("--temperature", "0")
        self.assertEqual(values, [0.0] * 36)
        self.assertTrue(all(isinstance(value, float) for value in values))
        for raw in raws:
            self.assertIn(b'"temperature": 0.0', raw)
        self.assertIsInstance(result["temperature_mode"], float)
        self.assertEqual(result["temperature_mode"], 0.0)

    def test_temperature_0_7_is_sent(self):
        result, values, raws = self.sent("--temperature", "0.7")
        self.assertEqual(values, [0.7] * 36)
        for raw in raws:
            self.assertIn(b'"temperature": 0.7', raw)
        self.assertEqual(result["temperature_mode"], 0.7)
        self.assertEqual(self.stdout_lines[12], "Verdict: PASS 12/12 (pass^3 100.0%, trial-level 100.0%, temp=0.7)")

    def test_invalid_values_exit_1_and_write_no_file(self):
        for bad in ("abc", "-0.1", "nan", "inf", "-1", "1e999", ""):
            code, result = self.run_probe(["--temperature", bad])
            self.assertEqual(code, 1, bad)
            self.assertIsNone(result, bad)
            self.assertFalse(self.out.exists(), bad)
            self.assertIn("--temperature", self.stderr.getvalue(), bad)
            self.assertIn(repr(bad), self.stderr.getvalue(), bad)
            self.assertEqual(self.stdout.getvalue(), "", bad)
        self.assertEqual(self.server.recorder.requests, [])  # rejected before any request was sent

    def test_parse_temperature(self):
        self.assertIsNone(probe.parse_temperature(None))
        for word in ("default", "DEFAULT", "Server", "none", "  default  "):
            self.assertIsNone(probe.parse_temperature(word), word)
        for text, value in (("0", 0.0), (" 0.5 ", 0.5), ("0.7", 0.7), ("2", 2.0), ("1e-1", 0.1)):
            self.assertIsInstance(probe.parse_temperature(text), float, text)
            self.assertEqual(probe.parse_temperature(text), value, text)
        for bad in ("nan", "inf", "-inf", "infinity", "-1", "-0.1", "abc", "", "0x1"):
            with self.assertRaises(probe.UsageError, msg=bad) as cm:
                probe.parse_temperature(bad)
            self.assertIn("--temperature", str(cm.exception), bad)
            self.assertIn(repr(bad), str(cm.exception), bad)

    def test_chat_once_sends_temperature_only_when_given(self):
        tools = [probe.TOOL_SPECS[name] for name in ("set_alarm", "get_time", "get_weather")]
        messages = [{"role": "user", "content": EXPECTED_PROMPTS["single_leading_zero"][0]}]

        def sent(**kwargs):
            before = len(self.server.recorder.requests)
            turn = probe.chat_once(self.server.base_url, "test-model", messages, tools, "auto", 64, timeout=10, **kwargs)
            self.assertTrue(turn.ok, turn.reason)
            return self.server.recorder.requests[before]

        for kwargs in ({}, {"temperature": None}):
            request = sent(**kwargs)
            self.assertNotIn("temperature", request["body"], kwargs)
            self.assertNotIn(b'"temperature"', request["raw"], kwargs)
        for value in (0, 0.7):
            request = sent(temperature=value)
            self.assertEqual(request["body"]["temperature"], value)
            self.assertIn(b'"temperature": ' + json.dumps(value).encode("ascii"), request["raw"])


class ProbeTrialValidationTests(_ProbeTestBase):
    """--trials must be a positive integer; anything else is a usage error before a request is sent."""

    MODE = "pass"
    LEGACY_FLAGS = ()

    def assert_rejected(self, code, result, bad):
        self.assertEqual(code, 1, bad)
        self.assertIsNone(result, bad)
        self.assertFalse(self.out.exists(), bad)
        self.assertEqual(self.stdout.getvalue(), "", bad)
        self.assertIn("--trials", self.stderr.getvalue(), bad)
        self.assertEqual(self.server.recorder.requests, [], bad)

    def test_zero_and_negative_trial_counts_are_usage_errors(self):
        for bad in ("0", "-1", "-5"):
            code, result = self.run_probe(["--trials", bad])
            self.assert_rejected(code, result, bad)
            self.assertIn("--trials must be a positive integer", self.stderr.getvalue(), bad)

    def test_a_non_integer_trials_is_an_argparse_error(self):
        code, result = self.run_probe(["--trials", "x"])
        self.assert_rejected(code, result, "x")
        self.assertIn("argument --trials: invalid int value: 'x'", self.stderr.getvalue())
        self.assertIn("usage:", self.stderr.getvalue())

    def test_zero_trials_is_rejected_even_for_a_dry_run(self):
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
            for argv in (["--dry-run", "--trials", "0"], ["--dry-run", "--json", "--trials", "0"]):
                self.assertEqual(probe.main(argv), 1, argv)
        self.assertEqual(self.stdout.getvalue(), "")  # neither the text table nor the JSON catalog
        self.assertEqual(self.stderr.getvalue().count("--trials must be a positive integer"), 2)


class ProbeUnreachableServerTests(NoNetworkTestCase):
    """A closed loopback port: one refused request, then every remaining trial is owed and not attempted."""

    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "result.json"
        # Bind to port 0 to be handed a free loopback port, then release it: nothing listens there.
        spare = socket.socket()
        self.addCleanup(spare.close)
        spare.bind(("127.0.0.1", 0))
        self.port = spare.getsockname()[1]
        spare.close()

    def run_unreachable(self, *extra_args):
        """Run the CLI against the closed port; returns (exit code, result or None, urls urllib was asked to open)."""
        guarded_urlopen = urllib.request.urlopen  # the loopback guard NoNetworkTestCase installed
        opened = []

        def counting_urlopen(url, *args, **kwargs):
            opened.append(url.full_url if isinstance(url, urllib.request.Request) else url)
            return guarded_urlopen(url, *args, **kwargs)

        argv = ["--base-url", "http://127.0.0.1:%d/v1" % self.port, "--model", "test-model", "--out", str(self.out), "--timeout", "5"]
        with mock.patch("urllib.request.urlopen", counting_urlopen), contextlib.redirect_stdout(self.stdout), \
                contextlib.redirect_stderr(self.stderr):
            code = probe.main(argv + list(extra_args))
        result = json.loads(self.out.read_text(encoding="utf-8")) if self.out.exists() else None
        return code, result, opened

    def test_pass_pow_3_owes_every_trial_after_one_refused_request(self):
        code, result, opened = self.run_unreachable()
        self.assertEqual(code, 1)
        self.assertIsNotNone(result)  # the result file is still written
        self.assertEqual(opened, ["http://127.0.0.1:%d/v1/chat/completions" % self.port])  # once known, nothing else is sent
        self.assertEqual((result["verdict"], result["passed_cases"], result["total_cases"]), ("FAIL", 0, 12))
        self.assertEqual((result["pass_pow_k_rate"], result["single_trial_pass_rate"]), (0.0, 0.0))
        self.assertEqual((result["measurement_mode"], result["trials_per_case"]), (PASS_POW_MODE, 3))
        for record in result["cases"][:-1]:
            self.assertIs(record["passed"], False, record["case_id"])
            self.assertEqual((record["trials_passed"], record["trials_total"]), (0, 3), record["case_id"])
            self.assertEqual(set(record), set(CASE_KEYS) | set(TRIAL_KEYS) | {"raw_content_preview"}, record["case_id"])
        # The first case did send its trial 1, the request that proved the server unreachable ...
        first = result["cases"][0]
        self.assertEqual([t["trial"] for t in first["trial_results"]], [1])
        trial_reason = first["trial_results"][0]["reason"]
        self.assertTrue(trial_reason.startswith("request error: "), trial_reason)
        self.assertEqual(first["reason"], "0/3 trials passed; first failure (trial 1): " + trial_reason)
        # ... every later case never ran and still owes all three of its trials.
        for record in result["cases"][1:-1]:
            self.assertEqual(record["trial_results"], [], record["case_id"])
            self.assertIsNone(record["latency_ms"], record["case_id"])
            self.assertTrue(record["reason"].startswith("request error: "), record["case_id"])
            self.assertTrue(record["reason"].endswith("; not attempted (server unreachable)"), record["reason"])
        canary = result["cases"][-1]
        self.assertIs(canary["skipped_auto_passed"], False)
        self.assertIsNone(canary["forced_fallback_passed"])
        self.assertEqual((canary["trials_passed"], canary["trials_total"]), (0, 1))
        self.assertEqual(canary["trial_results"], [])
        self.assertEqual(canary["reason"], result["cases"][1]["reason"])  # the forced run was not attempted either
        self.assertEqual(canary["auto_reason"], first["reason"])
        self.assertIn("0/12 cases passed (0/34 trials).", result["diagnosis"])
        self.assertIn("No response from the server", self.stderr.getvalue())
        self.assertEqual(self.stdout.getvalue().splitlines()[-2], "Verdict: FAIL 0/12 (pass^3 0.0%, trial-level 0.0%, temp=default)")


class ProbeKeyScrubbingPassPowTests(_ProbeTestBase):
    """A server that echoes the key on every request cannot get it into a pass^3 record or onto the console."""

    MODE = "echo_key"
    LEGACY_FLAGS = ()
    SECRET = "sk-test-SECRET-0123456789"
    SCRUBBED_ECHO = "server debug echo: Bearer [REDACTED]"

    def run_with_key(self):
        # The free-text source note quotes the key on purpose: the whole-record scrub must catch it there, where the
        # per-case reasons and previews (scrubbed where they are built) never see it.
        with mock.patch.dict(os.environ, {"LTB_TEST_KEY": self.SECRET}):
            return self.run_probe(["--key-env", "LTB_TEST_KEY", "--source-note", "probed with %s" % self.SECRET])

    def test_every_request_carries_the_key_but_no_output_does(self):
        code, result = self.run_with_key()
        self.assertEqual(code, 2)
        self.assertTrue(all(r["authorization"] == "Bearer %s" % self.SECRET for r in self.server.recorder.requests))
        blob = self.out.read_text(encoding="utf-8")
        for name, stream in (("file", blob), ("stdout", self.stdout.getvalue()), ("stderr", self.stderr.getvalue()),
                             ("record", json.dumps(result, ensure_ascii=False))):
            self.assertNotIn(self.SECRET, stream, name)
        self.assertEqual(result["source_note"], "probed with [REDACTED]")  # user-supplied text is scrubbed as well
        self.assertIn(self.SCRUBBED_ECHO, blob)
        self.assertNotIn("\u2014", blob)

    def test_failed_trials_carry_a_scrubbed_preview(self):
        _, result = self.run_with_key()
        first = self.case(result, "single_leading_zero")
        self.assertEqual([t["passed"] for t in first["trial_results"]], [False, False, False])
        for trial in first["trial_results"]:
            self.assertEqual(trial["raw_content_preview"], self.SCRUBBED_ECHO)  # "[REDACTED]" inside a trial_results entry
        self.assertEqual(first["raw_content_preview"], self.SCRUBBED_ECHO)
        previews = [t["raw_content_preview"] for record in result["cases"][:-1] for t in record["trial_results"] if not t["passed"]]
        self.assertEqual(len(previews), 30)  # 10 tool cases and restraint_math fail all 3 trials; restraint_chat_zh passes
        self.assertEqual(set(previews), {self.SCRUBBED_ECHO})

    def test_the_canary_preview_is_the_scrubbed_auto_echo(self):
        code, result = self.run_with_key()
        canary = self.case(result, "forced_vs_auto_canary")
        self.assertIs(canary["forced_fallback_passed"], False)
        self.assertEqual(canary["raw_content_preview"], self.SCRUBBED_ECHO)
        self.assertEqual(canary["auto_reason"], "0/3 trials passed; first failure (trial 1): no tool_calls under tool_choice=auto")
        self.assertEqual((canary["trials_passed"], canary["trials_total"]), (0, 1))
        self.assertEqual(canary["reason"], "no tool_calls under tool_choice=required")
        required = [r for r in self.server.recorder.requests if r["body"]["tool_choice"] == "required"]
        self.assertEqual(len(required), 1)
        self.assertEqual(required[0]["authorization"], "Bearer %s" % self.SECRET)
        self.assertNotIn(self.SECRET, self.stdout.getvalue())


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


class CasePhrasingUnitTests(NoNetworkTestCase):
    """Case.user_prompts: three phrasings per case, the first one being the v1 prompt."""

    @staticmethod
    def build(prompt, **kwargs):
        return probe.Case("case_id", "single", ["set_alarm"], "system prompt", prompt, "description", "catches", **kwargs)

    def test_every_case_has_three_distinct_non_empty_phrasings(self):
        self.assertEqual([c.case_id for c in probe.CASES], CASE_IDS)
        for case in probe.CASES:
            self.assertIsInstance(case.user_prompts, tuple, case.case_id)
            self.assertEqual(len(case.user_prompts), 3, case.case_id)
            self.assertEqual(len(set(case.user_prompts)), 3, case.case_id)
            for prompt in case.user_prompts:
                self.assertIsInstance(prompt, str, case.case_id)
                self.assertTrue(prompt.strip(), case.case_id)

    def test_every_phrasing_is_the_briefs_verbatim(self):
        self.assertEqual([(c.case_id, c.user_prompts) for c in probe.CASES[:11]], list(EXPECTED_PROMPTS.items()))
        self.assertEqual(probe.CASES[-1].user_prompts, EXPECTED_PROMPTS["single_leading_zero"])  # the canary shares case 1's
        self.assertEqual(probe.CASES[-1].user_prompt, probe.CASES[0].user_prompt)

    def test_the_first_phrasing_is_the_read_only_v1_user_prompt(self):
        self.assertEqual([c.user_prompt for c in probe.CASES[:11]], [prompts[0] for prompts in EXPECTED_PROMPTS.values()])
        for case in probe.CASES:
            self.assertEqual(case.user_prompt, case.user_prompts[0], case.case_id)
            with self.assertRaises(AttributeError, msg=case.case_id):
                case.user_prompt = "another prompt"

    def test_prompt_for_trial_cycles_through_the_phrasings(self):
        for case in probe.CASES:
            self.assertEqual([case.prompt_for_trial(n) for n in range(1, 8)], list(case.user_prompts) * 2 + [case.user_prompts[0]],
                             case.case_id)

    def test_legacy_constructor_forms_still_build_a_case(self):
        self.assertEqual(self.build("one prompt").user_prompts, ("one prompt",))  # positional, the v1 form
        self.assertEqual(self.build("one prompt").user_prompt, "one prompt")
        keyword = probe.Case("case_id", "single", ["set_alarm"], "system prompt", user_prompt="one prompt", description="d", catches="c")
        self.assertEqual(keyword.user_prompt, "one prompt")
        self.assertEqual(self.build(("p1", "p2", "p3")).user_prompts, ("p1", "p2", "p3"))  # a tuple in place of the string
        self.assertEqual(self.build(["p1", "p2", "p3"]).user_prompt, "p1")  # a list is accepted as well
        self.assertEqual(self.build("p1", user_prompts=("p1", "p2", "p3")).user_prompts, ("p1", "p2", "p3"))  # both, agreeing
        self.assertEqual(self.build(("p1", "p2"), user_prompts=["p1", "p2"]).prompt_for_trial(3), "p1")

    def test_invalid_phrasings_raise_value_error(self):
        for bad in ((), ("",), ("   ",), ("ok", ""), ("p1", "p1"), ("p1", "p2", "p1"), ("ok", None), [""], ""):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.build(bad)
        with self.assertRaises(ValueError) as cm:
            self.build("p1", user_prompts=("x", "y"))  # the v1 prompt must be the first phrasing
        self.assertIn("differs", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            self.build(("p1", "p1"))
        self.assertIn("distinct", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            self.build("p1", user_prompts=())  # reported as the empty phrasing list it is, not as an IndexError
        self.assertIn("at least one", str(cm.exception))

    def test_no_phrasing_contains_an_em_dash(self):
        for case in probe.CASES:
            for prompt in case.user_prompts:
                self.assertNotIn("\u2014", prompt, case.case_id)


class ProbePassPowUnitTests(NoNetworkTestCase):
    """The pure helpers behind the pass^k protocol (no server)."""

    @staticmethod
    def records(tallies):
        """One case record per (passed, trials passed, trials total); a total of None gives a legacy one-trial record."""
        records = []
        for index, (passed, passed_trials, total) in enumerate(tallies):
            record = {"case_id": "case_%d" % index, "category": "single", "passed": passed, "reason": "ok" if passed else "failed"}
            if total is not None:
                record.update({"trials_passed": passed_trials, "trials_total": total, "trial_results": []})
            records.append(record)
        return records

    @staticmethod
    def result(cases, trials=1, temperature=None, **overrides):
        fields = dict(
            slug="slug", model_id="org/model:Q4_K_M", display_name="Model", variant_type="stock", engine="", quant="Q4_K_M",
            draft_model="", hardware="", platform="apple-silicon", ram_gib=None, reasoning_effort="", forced_fallback_passed=None,
            metrics={}, diagnosis="diagnosis", source_note="", evidence_url="",
        )
        fields.update(overrides)
        return probe.build_result(cases, trials=trials, temperature=temperature, **fields)

    def test_trial_tally_counts_a_legacy_record_as_one_trial(self):
        self.assertEqual(probe.compute_trial_tally(self.records([(True, None, None)] * 12)), (12, 12))
        self.assertEqual(probe.compute_trial_tally(self.records([(False, None, None)] * 12)), (0, 12))
        self.assertEqual(probe.compute_trial_tally(self.records([(True, None, None)] * 3 + [(False, None, None)] * 9)), (3, 12))

    def test_trial_tally_sums_every_record_and_a_case_that_never_ran_owes_its_trials(self):
        self.assertEqual(probe.compute_trial_tally(self.records([(True, 3, 3)] * 10 + [(False, 2, 3), (True, 3, 3)])), (35, 36))
        self.assertEqual(probe.compute_trial_tally(self.records([(False, 0, 3)] * 11 + [(False, 0, 1)])), (0, 34))
        mixed = self.records([(True, 3, 3), (True, None, None), (False, 1, 3), (False, None, None), (True, 1, 1)])
        self.assertEqual(probe.compute_trial_tally(mixed), (6, 9))
        self.assertEqual(probe.compute_trial_tally([]), (0, 0))

    def test_trial_rate_is_the_finer_look_at_the_same_cases(self):
        self.assertEqual(probe.compute_trial_rate(self.records([(True, 3, 3)] * 10 + [(False, 2, 3), (True, 3, 3)])), 97.2)
        self.assertEqual(probe.compute_trial_rate(self.records([(False, 0, 3)] * 11 + [(False, 0, 1)])), 0.0)
        self.assertEqual(probe.compute_trial_rate(self.records([(True, 3, 3)] * 12)), 100.0)
        legacy = self.records([(True, None, None)] * 3 + [(False, None, None)] * 9)
        self.assertEqual(probe.compute_trial_rate(legacy), 25.0)  # with one trial per case it equals the case rate

    def test_temperature_and_measurement_mode(self):
        self.assertEqual(probe.temperature_mode(None), "default")
        for value in (0, 0.7):
            self.assertIsInstance(probe.temperature_mode(value), float)
        self.assertEqual(probe.temperature_mode(0), 0.0)
        self.assertEqual(probe.temperature_mode(0.7), 0.7)
        self.assertEqual(probe.measurement_mode(1), LEGACY_MODE)
        for trials in (2, 3, 5):
            self.assertEqual(probe.measurement_mode(trials), PASS_POW_MODE, trials)
        self.assertEqual((probe.DEFAULT_TRIALS, probe.DEFAULT_TEMPERATURE_MODE), (3, "default"))

    def test_probe_config_keeps_the_positional_construction_and_defaults_to_pass_pow_3(self):
        config = probe.ProbeConfig("http://127.0.0.1:8888/v1", "m", None, 256, "", 180.0)
        self.assertEqual((config.trials, config.temperature), (3, None))
        config = probe.ProbeConfig(
            base_url="http://127.0.0.1:8888/v1", model="m", api_key="k", max_tokens=64, reasoning_effort="low", timeout=5.0,
            trials=5, temperature=0.7,
        )
        self.assertEqual(
            (config.base_url, config.model, config.api_key, config.max_tokens, config.reasoning_effort, config.timeout,
             config.trials, config.temperature),
            ("http://127.0.0.1:8888/v1", "m", "k", 64, "low", 5.0, 5, 0.7),
        )

    def test_build_result_defaults_to_the_legacy_protocol(self):
        cases = self.records([(True, None, None)] * 12)
        result = self.result(cases)
        self.assertEqual(list(result), list(probe.TOP_LEVEL_KEYS))
        self.assertEqual((result["measurement_mode"], result["trials_per_case"], result["temperature_mode"]), (LEGACY_MODE, 1, "default"))
        self.assertEqual((result["verdict"], result["passed_cases"], result["total_cases"]), ("PASS", 12, 12))
        self.assertEqual((result["auto_tool_pass_rate"], result["pass_pow_k_rate"], result["single_trial_pass_rate"]), (100.0, 100.0, 100.0))
        self.assertIs(result["cases"], cases)  # the case records are passed through, never reshaped
        self.assertEqual(result["tested_at"], date.today().isoformat())

    def test_build_result_records_the_trials_and_the_temperature(self):
        cases = self.records([(True, 3, 3)] * 10 + [(False, 2, 3), (True, 3, 3)])
        result = self.result(cases, trials=3, temperature=0.0, tested_at="2026-12-23")
        self.assertEqual((result["measurement_mode"], result["trials_per_case"], result["temperature_mode"]), (PASS_POW_MODE, 3, 0.0))
        self.assertEqual((result["verdict"], result["passed_cases"], result["pass_pow_k_rate"]), ("PARTIAL", 11, 91.7))
        self.assertEqual(result["single_trial_pass_rate"], 97.2)
        self.assertEqual(result["tested_at"], "2026-12-23")

    def test_build_diagnosis_adds_the_trial_tally_under_pass_pow_k(self):
        passed = self.records([(True, 3, 3)] * 12)
        tail = "Every case passed under tool_choice=auto, so the forced tool_choice=required fallback was not needed."
        self.assertEqual(probe.build_diagnosis(passed), "12/12 cases passed. " + tail)
        self.assertEqual(probe.build_diagnosis(passed, trials=3), "12/12 cases passed (36/36 trials). " + tail)
        failed = self.records([(False, 1, 3)] + [(True, 3, 3)] * 10 + [(True, 1, 1)])
        failed[0]["reason"] = "1/3 trials passed; first failure (trial 2): no tool_calls under tool_choice=auto"
        head = "11/12 cases passed"
        body = "Failed: case_0. First failure: case_0: 1/3 trials passed; first failure (trial 2): no tool_calls under tool_choice=auto."
        self.assertEqual(probe.build_diagnosis(failed), "%s. %s" % (head, body))  # no tally for the one-prompt protocol
        self.assertEqual(probe.build_diagnosis(failed, trials=3), "%s (32/34 trials). %s" % (head, body))
        forced = probe.build_diagnosis(failed, forced_ran=True, forced_passed=True, trials=3)
        self.assertTrue(forced.endswith(
            "tool_choice=required produced a valid set_alarm call (forced_fallback_passed=true): the break is silent under auto."))
        self.assertTrue(probe.build_diagnosis(failed, forced_ran=True, forced_passed=False, trials=3).endswith("tool_choice=required also failed."))
        self.assertNotIn("\u2014", forced)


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

    def dry_run_json(self, *extra_args):
        self.stdout.seek(0)
        self.stdout.truncate()
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
            code = probe.main(["--dry-run", "--json"] + list(extra_args))
        self.assertEqual(code, 0, extra_args)
        return json.loads(self.stdout.getvalue())

    def test_dry_run_json_lists_every_phrasing_and_the_protocol(self):
        catalog = self.dry_run_json()
        self.assertEqual((catalog["measurement_mode"], catalog["trials_per_case"], catalog["temperature_mode"]),
                         (PASS_POW_MODE, 3, "default"))
        self.assertEqual([tuple(c["user_prompts"]) for c in catalog["cases"][:11]], list(EXPECTED_PROMPTS.values()))
        self.assertEqual(catalog["cases"][11]["user_prompts"], list(EXPECTED_PROMPTS["single_leading_zero"]))  # the canary shares case 1's
        self.assertEqual([c["user_prompt"] for c in catalog["cases"][:11]], [prompts[0] for prompts in EXPECTED_PROMPTS.values()])

    def test_dry_run_json_reflects_the_trials_and_temperature_flags(self):
        catalog = self.dry_run_json("--trials", "1", "--temperature", "0")
        self.assertEqual((catalog["measurement_mode"], catalog["trials_per_case"], catalog["temperature_mode"]), (LEGACY_MODE, 1, 0.0))
        catalog = self.dry_run_json("--trials", "5", "--temperature", "0.7")
        self.assertEqual((catalog["measurement_mode"], catalog["trials_per_case"], catalog["temperature_mode"]), (PASS_POW_MODE, 5, 0.7))
        self.assertEqual([len(c["user_prompts"]) for c in catalog["cases"]], [3] * 12)  # the catalog lists phrasings, not trials

    def test_text_dry_run_prints_every_phrasing_of_the_pass_pow_3_protocol(self):
        with contextlib.redirect_stdout(self.stdout):
            self.assertEqual(probe.main(["--dry-run"]), 0)
        text = self.stdout.getvalue()
        self.assertIn("Protocol: pass^3 at temperature=default.", text)
        self.assertIn("Phrasings per case, in trial order:", text)
        self.assertIn("[trials_passed, trials_total, trial_results]", text)
        self.assertIn("trials_per_case 3, temperature_mode default", text)
        self.assertNotIn("cycle back to its first phrasing", text)  # only said once trials outnumber the phrasings
        for prompts in EXPECTED_PROMPTS.values():
            for number, prompt in enumerate(prompts, 1):
                self.assertIn("\n     %d) %s\n" % (number, prompt), text, prompt)
        self.assertNotIn("\u2014", text)

    def test_text_dry_run_reflects_the_flags(self):
        with contextlib.redirect_stdout(self.stdout):
            self.assertEqual(probe.main(["--dry-run", "--trials", "5", "--temperature", "0.7"]), 0)
        text = self.stdout.getvalue()
        self.assertIn("Protocol: pass^5 at temperature=0.7.", text)
        self.assertIn("(trials beyond a case's phrasing count cycle back to its first phrasing)", text)
        self.assertIn("trials_per_case 5, temperature_mode 0.7", text)
        self.stdout.seek(0)
        self.stdout.truncate()
        with contextlib.redirect_stdout(self.stdout):
            self.assertEqual(probe.main(["--dry-run", "--trials", "1", "--temperature", "0"]), 0)
        text = self.stdout.getvalue()
        self.assertIn("Protocol: 1 prompt per case (the first phrasing) at temperature=0, the v1 12case-harness protocol.", text)
        self.assertIn("measurement_mode 12case-harness, trials_per_case 1, temperature_mode 0", text)
        self.assertNotIn("[trials_passed, trials_total, trial_results]", text)

    def test_dry_run_helpers_default_to_pass_pow_3_at_the_default_temperature(self):
        document = probe.dry_run_document()
        self.assertEqual((document["measurement_mode"], document["trials_per_case"], document["temperature_mode"]),
                         (PASS_POW_MODE, 3, "default"))
        self.assertEqual([c["case_id"] for c in document["cases"]], CASE_IDS)
        self.assertEqual(probe.dry_run_document(1, 0.0)["temperature_mode"], 0.0)
        self.assertIn("pass^3", probe.render_dry_run_text())
        self.assertIn("Protocol: 1 prompt per case", probe.render_dry_run_text(1, 0.0))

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

    def test_legacy_records_carry_no_trial_keys(self):
        """A one-trial run keeps the v1 record shape: raw_content_preview only on failures, plus the canary's proof."""
        _, result = self.run_probe()
        self.assertEqual(result["measurement_mode"], LEGACY_MODE)
        for c in result["cases"]:
            for key in TRIAL_KEYS:
                self.assertNotIn(key, c, "%s carries %s" % (c["case_id"], key))
            if c["case_id"] == "forced_vs_auto_canary":  # the forced run that passed keeps its raw evidence
                self.assertEqual(set(c), set(CASE_KEYS) | set(CANARY_KEYS) | {"auto_reason", "raw_content_preview"})
            elif c["passed"]:
                self.assertEqual(set(c), set(CASE_KEYS), c["case_id"])
            else:
                self.assertEqual(set(c), set(CASE_KEYS) | {"raw_content_preview"}, c["case_id"])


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


class ProbeCanaryForcedFailureTests(_ProbeTestBase):
    """Under pass^3 the forced run fails too: its trial keeps its own raw preview, beside the auto one."""

    MODE = "fully_broken"
    LEGACY_FLAGS = ()

    def test_the_failed_forced_trial_carries_its_own_raw_preview(self):
        code, result = self.run_probe()
        self.assertEqual(code, 2)
        first = self.case(result, "single_leading_zero")
        self.assertEqual((first["trials_passed"], first["trials_total"]), (0, 3))
        canary = self.case(result, "forced_vs_auto_canary")
        self.assertIs(canary["passed"], False)
        self.assertIs(canary["forced_fallback_passed"], False)
        self.assertEqual((canary["trials_passed"], canary["trials_total"]), (0, 1))
        self.assertEqual(canary["trial_results"], [
            {"trial": 1, "prompt": EXPECTED_PROMPTS["single_leading_zero"][0], "passed": False,
             "latency_ms": canary["latency_ms"], "reason": "no tool_calls under tool_choice=required",
             "raw_content_preview": LEAK},
        ])
        self.assertEqual(canary["raw_content_preview"], LEAK)  # the case-level preview stays the AUTO run's
        self.assertEqual(canary["auto_reason"], first["reason"])
        required = [r["body"] for r in self.server.recorder.requests if r["body"]["tool_choice"] == "required"]
        self.assertEqual([b["messages"][-1]["content"] for b in required], [EXPECTED_PROMPTS["single_leading_zero"][0]])
        self.assertEqual(
            self.stdout_lines[11],
            "[FAIL] forced_vs_auto_canary (0/1) avg %dms trial 1: no tool_calls under tool_choice=required" % canary["latency_ms"],
        )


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
# Records: only verified facts, nothing invented
# ----------------------------------------------------------------------------------------------
def cases_sha256(cases):
    """Key-order-independent digest of a cases list, so a pinned list stays byte-for-byte verbatim."""
    return hashlib.sha256(json.dumps(cases, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def case_tuples(record):
    return [(c["case_id"], c["category"], c["passed"], c["latency_ms"], c["prompt_tokens"], c["completion_tokens"])
            for c in record["cases"]]


class SeedRecordTests(NoNetworkTestCase):
    def setUp(self):
        super().setUp()
        self.records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(DATA_DIR.glob("*.json"))}

    def test_exactly_seven_verified_records(self):
        self.assertEqual(sorted(self.records), sorted(SEED_SLUGS))

    def test_every_record_is_a_full_12_case_run_under_its_protocol(self):
        """All seven are identically calibrated (the same 12 cases, reasoning_effort=low, one machine) and each one
        says which protocol it ran: five live pass^3 records (3 phrasings per case, a case passing only at 3/3) and
        the two archived one-prompt temperature=0 baselines, which carry none of the pass^k keys."""
        for slug, rec in self.records.items():
            self.assertEqual(rec["schema_version"], "1.0", slug)
            self.assertEqual(rec["measurement_mode"], PASS_POW_MODE if slug in PASS_POW_K_SLUGS else LEGACY_MODE, slug)
            self.assertEqual(rec["total_cases"], 12, slug)
            self.assertEqual(rec["total_cases"], len(rec["cases"]), slug)
            self.assertEqual(rec["passed_cases"], sum(1 for c in rec["cases"] if c["passed"]), slug)
            self.assertAlmostEqual(rec["auto_tool_pass_rate"], round(100.0 * rec["passed_cases"] / 12, 1), slug)
            self.assertEqual([c["case_id"] for c in rec["cases"]], CASE_IDS, slug)
            self.assertEqual(rec["reasoning_effort"], "low", slug)
            self.assertEqual(rec["hardware"], "Apple M5 Pro 64GB (307 GB/s)", slug)
            self.assertEqual(rec["platform"], "apple-silicon", slug)
            self.assertEqual(rec["slug"], slug)
            self.assertNotIn("\u2014", json.dumps(rec, ensure_ascii=False), slug)
            if slug in PASS_POW_K_SLUGS:
                self.assertEqual((rec["trials_per_case"], rec["temperature_mode"]), (3, "default"), slug)
                self.assertEqual(rec["pass_pow_k_rate"], rec["auto_tool_pass_rate"], slug)
                passed, total = build_site.trial_tally(rec)
                self.assertEqual((total, rec["single_trial_pass_rate"]), (36, round(100.0 * passed / total, 1)), slug)
            else:
                for key in PASS_POW_KEYS:
                    self.assertNotIn(key, rec, "%s %s" % (slug, key))
            for c in rec["cases"]:
                label = "%s %s" % (slug, c["case_id"])
                for key in CASE_KEYS:
                    self.assertIn(key, c, label)
                if c["passed"] and c.get("forced_fallback_passed") is not True:
                    # raw text is kept only for failures, plus the forced canary run that proves the fallback parses
                    self.assertNotIn("raw_content_preview", c, label)
                for key in TRIAL_KEYS:
                    self.assertEqual(key in c, slug in PASS_POW_K_SLUGS, "%s %s" % (label, key))
                if slug not in PASS_POW_K_SLUGS:
                    self.assertEqual(c["reason"] == "ok", c["passed"], label)
                    continue
                self.assertEqual(c["passed"], c["trials_passed"] == c["trials_total"], label)
                self.assertEqual([t["trial"] for t in c["trial_results"]], [1, 2, 3], label)
                self.assertEqual(c["passed"], all(t["passed"] for t in c["trial_results"]), label)
                self.assertEqual(c["trials_passed"], sum(1 for t in c["trial_results"] if t["passed"]), label)
                if c["category"] != "canary":
                    first = [t for t in c["trial_results"] if not t["passed"]][0] if not c["passed"] else None
                    self.assertEqual(c["trials_total"], 3, label)
                    self.assertEqual(c["reason"], "ok (%d/3)" % c["trials_passed"] if c["passed"] else
                                     "%d/3 trials passed; first failure (trial %d): %s"
                                     % (c["trials_passed"], first["trial"], first["reason"]), label)
                else:
                    # all five pass^3 records passed case 1 on every phrasing: the canary mirrors it and says why it was skipped
                    self.assertIs(c["skipped_auto_passed"], True, label)
                    self.assertIsNone(c["forced_fallback_passed"], label)
                for t in c["trial_results"]:
                    for key in TRIAL_ENTRY_KEYS:
                        self.assertIn(key, t, label)
                    if c["category"] != "canary":
                        self.assertEqual(t["reason"] == "ok", t["passed"], label)
                    self.assertEqual("raw_content_preview" in t, not t["passed"], label)

    def test_atomicchat_record_is_the_verified_2026_12_23_pass_pow_3_probe(self):
        """Every per-case mean, every trial tally and the throughput block are pinned; the brief forbids inventing any."""
        muse = self.records[SEED_SLUGS[0]]
        self.assertEqual((muse["tested_at"], muse["verdict"]), ("2026-12-23", "PASS"))
        self.assertEqual((muse["passed_cases"], muse["total_cases"], muse["auto_tool_pass_rate"]), (12, 12, 100.0))
        self.assertEqual((muse["pass_pow_k_rate"], muse["single_trial_pass_rate"]), (100.0, 100.0))
        self.assertIsNone(muse["forced_fallback_passed"])
        # identity carried over from the 2026-12-20 record
        for key, value in (
            ("slug", "muse-glimmer-15-atomicchat-splash190-m5pro"),
            ("model_id", "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M@8ef2a4b6"),
            ("display_name", "Muse Glimmer 1.5 30B (AtomicChat Dec 19)"),
            ("variant_type", "linear-ablation"),
            ("engine", "Splash 1.9.0"),
            ("quant", "Q4_K_M + mmproj-BF16"),
            ("draft_model", "meta-models/Muse-Glimmer-1.5-30B-assistant (DFlash2)"),
            ("hardware", "Apple M5 Pro 64GB (307 GB/s)"),
            ("platform", "apple-silicon"),
            ("ram_gib", 22.1),
            ("evidence_url", "https://x.com/iamlazyjoe/status/2135001088827011146"),
        ):
            self.assertEqual(muse[key], value, key)
        self.assertEqual(list(muse["metrics"].items()), list(ATOMICCHAT_METRICS.items()))
        self.assertEqual(case_tuples(muse), ATOMICCHAT_CASES)
        self.assertEqual(cases_sha256(muse["cases"]), ATOMICCHAT_CASES_SHA256)  # reasons, phrasings and latencies verbatim
        self.assertTrue(all(c["passed"] is True and c["reason"] == "ok (3/3)" and (c["trials_passed"], c["trials_total"]) == (3, 3)
                            for c in muse["cases"][:-1]))
        canary = muse["cases"][-1]
        self.assertEqual(sorted(canary), sorted(CASE_KEYS + CANARY_KEYS + TRIAL_KEYS))
        self.assertIs(canary["skipped_auto_passed"], True)
        self.assertIs(canary["forced_fallback_passed"], None)
        self.assertEqual((canary["reason"], canary["trials_passed"], canary["trials_total"]), ("ok", 3, 3))
        self.assertTrue(all("note" not in c and "raw_content_preview" not in c for c in muse["cases"]))
        self.assertEqual(muse["source_note"], ATOMICCHAT_SOURCE_NOTE)
        self.assertNotIn("\u2014", muse["diagnosis"])
        for needle in ("12/12 cases passed under pass^3 (36/36 trials", "server default temperature, max_tokens=256)",
                       "all auto tool calls parsed natively on Splash 1.9.0"):
            self.assertIn(needle, muse["diagnosis"], needle)
        # the chat template isolation note, exactly as verified from the three GGUF headers
        self.assertIn("tokenizer.chat_template SHA256 is %s (17,034 chars), identical to" % CHAT_TEMPLATE_SHA256,
                      muse["source_note"])
        self.assertIn("OBLITERATUS V7 (@9d40e2d1) and V13 (@6c732bc1)", muse["source_note"])

    def test_the_obliteratus_pair_keeps_its_archived_one_prompt_baselines(self):
        """V7 and V13 were not re-measured under pass^3: both stay v1 12case-harness records (one fixed prompt per
        case at temperature=0) with none of the pass^k keys, three identical runs each and the same chat template."""
        self.assertEqual(sorted(self.records), sorted(PASS_POW_K_SLUGS + LEGACY_SLUGS))
        self.assertEqual(LEGACY_SLUGS, [SEED_SLUGS[1], SEED_SLUGS[3]])
        for slug in LEGACY_SLUGS:
            rec = self.records[slug]
            self.assertEqual(rec["measurement_mode"], LEGACY_MODE, slug)
            for key in PASS_POW_KEYS:
                self.assertNotIn(key, rec, "%s %s" % (slug, key))
            self.assertEqual((rec["repeat_runs"], rec["chat_template_sha256"]), (3, CHAT_TEMPLATE_SHA256), slug)
            self.assertEqual(build_site.protocol_tag(rec), ONE_PROMPT_TAG, slug)
            for case in rec["cases"]:
                for key in TRIAL_KEYS:
                    self.assertNotIn(key, case, "%s %s" % (slug, key))

    def test_obliteratus_v7_record_is_the_verified_3x_12case_failure(self):
        obl = self.records[SEED_SLUGS[1]]
        for key, value in (
            ("tested_at", "2026-12-23"),
            ("model_id", "OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED:Q4_K_M@9d40e2d1"),
            ("display_name", "Muse Glimmer 1.5 30B (OBLITERATUS V7 @9d40e2d1)"),
            ("variant_type", "lora-abliterated"),
            ("engine", "Splash 1.9.0"),
            ("quant", "Q4_K_M (language-only probe; 2026-12-20 speed with mmproj-BF16)"),
            ("draft_model", "meta-models/Muse-Glimmer-1.5-30B-assistant (DFlash2)"),
            ("hardware", "Apple M5 Pro 64GB (307 GB/s)"),
            ("platform", "apple-silicon"),
            ("ram_gib", 22.4),
            ("reasoning_effort", "low"),
            ("verdict", "FAIL"),
            ("auto_tool_pass_rate", 16.7),
            ("passed_cases", 2),
            ("total_cases", 12),
            ("evidence_url", "https://x.com/iamlazyjoe/status/2135001088827011146"),
            ("repeat_runs", 3),
            ("chat_template_sha256", CHAT_TEMPLATE_SHA256),
        ):
            self.assertEqual(obl[key], value, key)
        self.assertIs(obl["forced_fallback_passed"], True)
        self.assertEqual(list(obl["metrics"].items()), list(OBLITERATUS_V7_METRICS.items()))  # 2026-12-20 block, untouched
        table, digest = PINNED_CASES[SEED_SLUGS[1]]
        self.assertEqual(case_tuples(obl), table)
        self.assertEqual(cases_sha256(obl["cases"]), digest)  # reasons and raw previews verbatim
        # 0 of 9 tool-calling cases parsed a tool call; the restraint_math case and the forced canary passed.
        tool = [c for c in obl["cases"] if c["category"] not in ("restraint", "canary")]
        self.assertEqual(len(tool), 9)
        self.assertTrue(all(c["passed"] is False and c["reason"] == "no tool_calls under tool_choice=auto" for c in tool))
        self.assertTrue(all(c["raw_content_preview"].startswith("<|start|>assistant<|message|>") for c in tool))
        self.assertEqual(obl["cases"][0]["raw_content_preview"], V7_LEAK)
        zh = obl["cases"][8]
        self.assertEqual((zh["case_id"], zh["passed"]), ("restraint_chat_zh", False))
        self.assertIn('leaked call syntax "<|" in content', zh["reason"])
        self.assertIn("<|start|>assistant<|message|>", zh["raw_content_preview"])
        canary = obl["cases"][-1]
        self.assertEqual((canary["passed"], canary["skipped_auto_passed"], canary["forced_fallback_passed"]),
                         (True, False, True))
        self.assertEqual(canary["auto_reason"], "no tool_calls under tool_choice=auto")
        self.assertEqual(obl["diagnosis"], V7_DIAGNOSIS)
        # the isolation proof: same chat template, same engine, opposite verdicts -> the V7 weights
        for needle in ("3 consecutive 12-case harness runs", "0 of 9 tool-calling cases",
                       "general.name = Muse Glimmer 1.5 30B OBLITERATED V7",
                       "tokenizer.chat_template SHA256 %s (17,034 chars)" % CHAT_TEMPLATE_SHA256,
                       "AtomicChat (@8ef2a4b6) and OBLITERATUS V13 (@6c732bc1)",
                       "isolated to the V7 weights"):
            self.assertIn(needle, obl["diagnosis"], needle)
        self.assertIn("all 3 runs scored the same 2/12 FAIL", obl["source_note"])
        self.assertIn("language-only probe loaded 18.5 GiB", obl["source_note"])
        self.assertIn("2026-12-20 benchmark session", obl["source_note"])

    def test_obliteratus_v13_record_is_the_verified_before_after_fix(self):
        v13 = self.records[SEED_SLUGS[3]]
        for key, value in (
            ("tested_at", "2026-12-22"),
            ("model_id", "OBLITERATUS/Muse-Glimmer-1.5-30B-OBLITERATED:Q4_K_M@6c732bc1"),
            ("display_name", "Muse Glimmer 1.5 30B (OBLITERATUS V13 @6c732bc1)"),
            ("variant_type", "lora-abliterated"),
            ("engine", "Splash 1.9.0"),
            ("quant", "Q4_K_M (language-only)"),
            ("draft_model", "meta-models/Muse-Glimmer-1.5-30B-assistant (DFlash2)"),
            ("hardware", "Apple M5 Pro 64GB (307 GB/s)"),
            ("platform", "apple-silicon"),
            ("ram_gib", 18.5),
            ("reasoning_effort", "low"),
            ("verdict", "PASS"),
            ("auto_tool_pass_rate", 100.0),
            ("passed_cases", 12),
            ("total_cases", 12),
            ("metrics", {}),
            ("diagnosis", V13_DIAGNOSIS),
            ("source_note", V13_SOURCE_NOTE),
            ("evidence_url", V13_EVIDENCE_URL),
            ("repeat_runs", 3),
            ("chat_template_sha256", CHAT_TEMPLATE_SHA256),
        ):
            self.assertEqual(v13[key], value, key)
        self.assertIsNone(v13["forced_fallback_passed"])
        table, digest = PINNED_CASES[SEED_SLUGS[3]]
        self.assertEqual(case_tuples(v13), table)
        self.assertEqual(cases_sha256(v13["cases"]), digest)
        self.assertTrue(all(c["passed"] is True and c["reason"] == "ok" and "raw_content_preview" not in c for c in v13["cases"]))
        self.assertIs(v13["cases"][-1]["skipped_auto_passed"], True)

    def test_qwen4_records_are_the_verified_pass_pow_3_probes(self):
        unc = self.records[SEED_SLUGS[2]]
        for key, value in (
            ("tested_at", "2026-12-23"),
            ("model_id", "dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp"),
            ("display_name", "Qwen4-35B-A3B Uncensored (MTP + PLE Offload)"),
            ("variant_type", "stock-uncensored"),
            ("engine", "oMLX 0.8.7"),
            ("quant", "oQ4e-mtp + qwen4_ple_ssd_offload=true"),
            ("draft_model", "Built-in Lightning MTP"),
            ("hardware", "Apple M5 Pro 64GB (307 GB/s)"),
            ("platform", "apple-silicon"),
            ("ram_gib", 21.92),
            ("reasoning_effort", "low"),
            ("verdict", "PASS"),
            ("auto_tool_pass_rate", 100.0),
            ("passed_cases", 12),
            ("total_cases", 12),
            ("pass_pow_k_rate", 100.0),
            ("single_trial_pass_rate", 100.0),
            ("evidence_url", ""),
        ):
            self.assertEqual(unc[key], value, key)
        self.assertIsNone(unc["forced_fallback_passed"])
        self.assertEqual(list(unc["metrics"].items()), list(QWEN4_UNCENSORED_METRICS.items()))
        self.assertEqual(case_tuples(unc), QWEN4_UNCENSORED_CASES)
        self.assertEqual(cases_sha256(unc["cases"]), QWEN4_UNCENSORED_CASES_SHA256)
        self.assertEqual(build_site.trial_tally(unc), (36, 36))
        for needle in ("2026-12-23", "(also verified 12/12 at max_tokens=1024)", "2026-12-20 benchmark session"):
            self.assertIn(needle, unc["source_note"], needle)

        stock = self.records[SEED_SLUGS[4]]
        for key, value in (
            ("tested_at", "2026-12-23"),
            ("model_id", "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"),
            ("display_name", "Qwen4-35B-A3B (Stock oQ4e-mtp)"),
            ("variant_type", "stock"),
            ("engine", "oMLX 0.8.7"),
            ("quant", "oQ4e-mtp"),
            ("draft_model", "Built-in Lightning MTP"),
            ("hardware", "Apple M5 Pro 64GB (307 GB/s)"),
            ("platform", "apple-silicon"),
            ("ram_gib", 34.44),
            ("reasoning_effort", "low"),
            ("verdict", "PASS"),
            ("auto_tool_pass_rate", 100.0),
            ("passed_cases", 12),
            ("total_cases", 12),
            ("pass_pow_k_rate", 100.0),
            ("single_trial_pass_rate", 100.0),
            ("metrics", {}),
            ("evidence_url", ""),
            ("source_note", QWEN4_STOCK_SOURCE_NOTE),
        ):
            self.assertEqual(stock[key], value, key)
        self.assertIsNone(stock["forced_fallback_passed"])
        self.assertEqual(case_tuples(stock), QWEN4_STOCK_CASES)
        self.assertEqual(cases_sha256(stock["cases"]), QWEN4_STOCK_CASES_SHA256)
        self.assertEqual(build_site.trial_tally(stock), (36, 36))
        # the source note's latency claims are the recorded ones: a cold first trial of case 1, then warm cases
        # whose per-case means run 224..1536ms
        self.assertEqual(stock["cases"][0]["trial_results"][0]["latency_ms"], 15286)
        warm = [c["latency_ms"] for c in stock["cases"][1:-1]]
        self.assertEqual((min(warm), max(warm)), (224, 1536))

    def test_inkling_record_is_the_verified_pass_pow_3_probe_with_one_failed_phrasing(self):
        ink = self.records[SEED_SLUGS[5]]
        for key, value in (
            ("tested_at", "2026-12-23"),
            ("model_id", "Inkling-2-Mini-Uncensored-MLX-oQ8"),
            ("display_name", "Inkling-2-Mini Uncensored (oQ8)"),
            ("variant_type", "stock-uncensored"),
            ("engine", "oMLX 0.8.7"),
            ("quant", "oQ8"),
            ("draft_model", "Adaptive DSpark MTP"),
            ("hardware", "Apple M5 Pro 64GB (307 GB/s)"),
            ("platform", "apple-silicon"),
            ("ram_gib", 18.0),
            ("reasoning_effort", "low"),
            ("verdict", "PARTIAL"),
            ("auto_tool_pass_rate", 91.7),
            ("passed_cases", 11),
            ("total_cases", 12),
            ("pass_pow_k_rate", 91.7),
            ("single_trial_pass_rate", 97.2),
            ("metrics", {}),
            ("evidence_url", ""),
            ("source_note", INKLING_SOURCE_NOTE),
        ):
            self.assertEqual(ink[key], value, key)
        self.assertIsNone(ink["forced_fallback_passed"])
        self.assertEqual(case_tuples(ink), INKLING_CASES)
        self.assertEqual(cases_sha256(ink["cases"]), INKLING_CASES_SHA256)
        self.assertEqual(build_site.trial_tally(ink), (35, 36))  # eleven cases at 3/3, single_zh_args at 2/3
        failed = ink["cases"][CASE_IDS.index("single_zh_args")]
        self.assertEqual((failed["passed"], failed["trials_passed"], failed["trials_total"]), (False, 2, 3))
        self.assertEqual(failed["trial_results"][1], INKLING_FAILED_TRIAL)
        self.assertEqual(failed["reason"], "2/3 trials passed; first failure (trial 2): no tool_calls under tool_choice=auto")
        self.assertEqual(failed["raw_content_preview"], "")
        self.assertTrue(all(c["passed"] and c["trials_passed"] == 3 for c in ink["cases"] if c is not failed))
        self.assertIs(ink["cases"][-1]["skipped_auto_passed"], True)  # case 1 went 3 of 3: no forced run
        for needle in ("11/12 cases passed under pass^3 (35/36 trials", "Failed single_zh_args trial 2",
                       "(a follow-up run at max_tokens=1024 scored 12/12)"):
            self.assertIn(needle, ink["diagnosis"], needle)
        # the 256-token run is the one on the table; the record says in so many words that a max_tokens=1024
        # follow-up scored 12/12, and no redaction placeholder may stand in for that number
        self.assertIn("A separate verification run with max_tokens=1024 passed 12/12 (36/36)", ink["source_note"])
        self.assertIn("keeps the calibrated max_tokens=256 run for apples-to-apples comparison across all 4 pass^3 configurations",
                      ink["source_note"])
        self.assertLessEqual(ink["ram_gib"], 24 * 0.78)  # 18.0 <= 18.72: fits a 24 GB Mac

    def test_vanch007_record_is_the_verified_2026_12_24_pass_pow_3_probe(self):
        """The 7th record, the live oMLX 0.8.9 run: every per-case mean, the trial tally, the throughput block of the
        same day's duel and the diagnosis are pinned; the brief forbids inventing or altering any of them."""
        rec = self.records[SEED_SLUGS[6]]
        for key, value in (
            ("tested_at", "2026-12-24"),
            ("model_id", "vanch007/Muse-Glimmer-1.5-30B-Uncensored-oQ4e@4085ee37"),
            ("display_name", "Muse Glimmer 1.5 30B Uncensored (vanch007 oQ4e)"),
            ("variant_type", "linear-ablation"),
            ("engine", "oMLX 0.8.9"),
            ("quant", "oQ4e (MLX imatrix 4-bit) + Vision"),
            ("draft_model", "kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit"),
            ("hardware", "Apple M5 Pro 64GB (307 GB/s)"),
            ("platform", "apple-silicon"),
            ("ram_gib", 21.21),
            ("reasoning_effort", "low"),
            ("verdict", "PASS"),
            ("auto_tool_pass_rate", 100.0),
            ("passed_cases", 12),
            ("total_cases", 12),
            ("pass_pow_k_rate", 100.0),
            ("single_trial_pass_rate", 100.0),
            ("diagnosis", VANCH007_DIAGNOSIS),
            ("source_note", VANCH007_SOURCE_NOTE),
            ("evidence_url", ""),
        ):
            self.assertEqual(rec[key], value, key)
        self.assertIsNone(rec["forced_fallback_passed"])
        self.assertEqual(list(rec["metrics"].items()), list(VANCH007_METRICS.items()))
        self.assertEqual(case_tuples(rec), VANCH007_CASES)
        self.assertEqual(cases_sha256(rec["cases"]), VANCH007_CASES_SHA256)  # reasons, phrasings and latencies verbatim
        self.assertEqual(build_site.trial_tally(rec), (36, 36))
        self.assertTrue(all(c["passed"] is True and c["reason"] == "ok (3/3)" and (c["trials_passed"], c["trials_total"]) == (3, 3)
                            for c in rec["cases"][:-1]))
        canary = rec["cases"][-1]
        self.assertEqual(sorted(canary), sorted(CASE_KEYS + CANARY_KEYS + TRIAL_KEYS))
        self.assertIs(canary["skipped_auto_passed"], True)
        self.assertIs(canary["forced_fallback_passed"], None)
        self.assertEqual((canary["reason"], canary["trials_passed"], canary["trials_total"]), ("ok", 3, 3))
        self.assertTrue(all("note" not in c and "raw_content_preview" not in c for c in rec["cases"]))
        self.assertEqual(sorted(PINNED_CASES), sorted(SEED_SLUGS))  # every one of the seven records has its pinned table
        # the duel the diagnosis describes, in so many words; both engines keep to their own side of it
        for needle in ("12/12 cases passed under pass^3 (36/36 trials", "server default temperature, max_tokens=1024)",
                       "on oMLX 0.8.9 with kaisers DFlash2-MLX-4bit + oQ A8 prefill (21.21 GB actual)",
                       "Same-machine duel vs Splash 1.9.0 (AtomicChat Q4_K_M)",
                       "oMLX 0.8.9 wins 20K cold prefill (753 vs 619 tok/s, TTFT 26.3s vs 32.3s)",
                       "Splash 1.9.0 leads single-stream decode (coding 59.2-61.5 vs 40.7-46.1 tok/s)"):
            self.assertIn(needle, rec["diagnosis"], needle)
        # the oMLX side of those figures is the record's own throughput block: 753.0 prefill, 26.28 s TTFT, 40.68 coding
        metrics = rec["metrics"]
        self.assertEqual((metrics["cold_prefill_tok_s"], metrics["ttft_s"], metrics["coding_tok_s"], metrics["long_doc_tokens"]),
                         (753.0, 26.28, 40.68, 19788))
        self.assertEqual((build_site.headline(metrics["cold_prefill_tok_s"]), build_site.display(metrics["coding_tok_s"], "coding_tok_s")),
                         ("753", "40.7"))
        # it ran max_tokens=1024, the calibration the four other live pass^3 records only verified at
        self.assertIn("server default temperature, max_tokens=1024, reasoning_effort=low) run live on Apple M5 Pro 64GB "
                      "(oMLX 0.8.9, ", rec["source_note"])
        self.assertIn("on 2026-12-24 alongside a same-day, same-prompt A/B speed & 20K prefill duel against Splash 1.9.0",
                      rec["source_note"])
        # 21.21 GiB is over the 24 GB budget (18.72 GiB) and inside the 32 GB one (24.96 GiB)
        self.assertGreater(rec["ram_gib"], 24 * 0.78)
        self.assertLessEqual(rec["ram_gib"], 32 * 0.78)

    def test_no_redaction_or_placeholder_token_survives_in_any_record(self):
        """Every field of every record is real text as the probe wrote it: no redaction bracket, TODO or placeholder
        may reach the site."""
        for slug, rec in self.records.items():
            raw = json.dumps(rec, ensure_ascii=False)
            for token in ("[[", "TODO", "TBD", "FIXME", "REDACTED", "PLACEHOLDER", "\ufffd"):
                self.assertNotIn(token, raw, "%s %s" % (slug, token))
        self.assertIn("max_tokens=1024", self.records[SEED_SLUGS[5]]["source_note"])

    def test_no_invented_metrics(self):
        """Exactly four records carry throughput figures: three from the 2026-12-20 session and the oMLX 0.8.9 record
        from the 2026-12-24 duel; the rest are empty."""
        with_metrics = {slug: rec for slug, rec in self.records.items() if rec["metrics"]}
        self.assertEqual(sorted(with_metrics), sorted(PLOTTED_SLUGS))
        for slug in UNPLOTTED_SLUGS:
            self.assertEqual(self.records[slug]["metrics"], {}, slug)
        pinned_keys = (set(ATOMICCHAT_METRICS) | set(OBLITERATUS_V7_METRICS) | set(QWEN4_UNCENSORED_METRICS)
                       | set(VANCH007_METRICS))
        self.assertEqual(sorted({key for rec in with_metrics.values() for key in rec["metrics"]}), sorted(pinned_keys))
        for slug, pinned in (("muse-glimmer-15-atomicchat-splash190-m5pro", ATOMICCHAT_METRICS),
                             ("muse-glimmer-15-obliteratus-splash190-m5pro", OBLITERATUS_V7_METRICS),
                             ("qwen4-35b-a3b-uncensored-omlx087-m5pro", QWEN4_UNCENSORED_METRICS),
                             ("muse-glimmer-15-vanch007-omlx089-m5pro", VANCH007_METRICS)):
            self.assertEqual(list(self.records[slug]["metrics"].items()), list(pinned.items()), slug)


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


def metric_renderings(key, value):
    """Acceptable textual renderings of one metric of a record on a page.

    A ``*_tok_s`` figure is printed at one decimal on the page (the site's rule for every record, so the oMLX 0.8.9
    record's 21.87 zh tok/s reads 21.9); the exact figure still ships in ``data.json`` and ``llms.txt``.  Every other
    value is rendered as recorded.
    """
    forms = renderings(value)
    if key.endswith("_tok_s") and isinstance(value, (int, float)) and not isinstance(value, bool):
        forms.add("%.1f" % value)
    return forms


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
    # the hero stays compact enough for the 7-row spec list (with "Fix verified") and 3 table rows above the 790px fold
    testcase.assertIn("padding-top: 8px; padding-bottom: 8px;", rule_declarations(css, ".hero .wrap"))
    testcase.assertIn("padding: 1px 0;", rule_declarations(css, ".held > div"))
    testcase.assertIn("padding: 8px 0;", rule_declarations(wide, ".row"))
    testcase.assertIn("[data-fit]:empty { display: none; }", css)
    # Minor-1: the column header stays pinned while a long table scrolls.
    testcase.assertIn("position: sticky; top: 0; z-index: 10; background: var(--bg);", rule_declarations(wide, ".hd"))
    testcase.assertIn("border-bottom: 1px solid var(--ink);", rule_declarations(css, ".hd"))
    # Major-1: on narrow screens a right-hand label is anchored to the right edge and capped so that,
    # by construction, its box can never cross the dashed line (left edge >= line + 8px).
    be = rule_declarations(narrow, ".lbl.be")
    testcase.assertIn("left: auto; right: 6px;", be)
    testcase.assertIn("transform: translateY(10px);", be)  # hangs below its marker: never covers it
    testcase.assertIn("max-width: calc(100% - (100% * var(--line-v, 0) / var(--xmax)) - 14px);", be)
    le = rule_declarations(narrow, ".lbl.le")
    testcase.assertIn("max-width: calc(100% * var(--v) / var(--xmax) - 11px);", le)
    # A left-hand label's box ends 11px short of its point (the FAIL diamond spans 9.9px each way), so the
    # opaque label background never hides the marker; the text keeps its 16px distance from the centre.
    le = rule_declarations(css, ".lbl.le")
    testcase.assertIn("transform: translate(calc(-100% - 11px), -50%);", le)
    testcase.assertIn("padding-right: 5px;", le)
    testcase.assertIn("transform: translate(-60%, 12px);", rule_declarations(css, ".lbl.be"))
    testcase.assertIn("width: 14px; height: 14px; margin: -7px 0 0 -7px;", rule_declarations(css, ".pt"))
    testcase.assertIn("--xmax: var(--x-narrow);", rule_declarations(narrow, ".pl"))
    testcase.assertIn("--xmax: var(--x-desk);", rule_declarations(css, ".pl"))
    # Labels sit on the grid, so they get the page background to stay legible in both themes.
    testcase.assertIn("background: var(--bg);", rule_declarations(css, ".lbl"))
    testcase.assertIn("background: var(--bg);", rule_declarations(css, ".same"))
    testcase.assertIn(".y0 { bottom: 0; left: 0; }", narrow)  # "None pass" leaves the bottom band


# ----------------------------------------------------------------------------------------------
# The plot's collision guard, run for real
# ----------------------------------------------------------------------------------------------
# Runs the real clearLabelCollisions() from app.js in Node against a plot that has only the one method it calls,
# querySelectorAll, for the selectors it asks for.  argv: a file with the function's source and a file with the
# plot's elements in DOM order, each {classes, attrs, hidden, rect: [left, top, right, bottom]}.
COLLISION_GUARD_HARNESS = r"""
const fs = require("fs");
const source = fs.readFileSync(process.argv[2], "utf8");
const elements = JSON.parse(fs.readFileSync(process.argv[3], "utf8")).map((spec) => {
  const attrs = Object.assign({}, spec.attrs || {}), rect = spec.rect || [0, 0, 0, 0], owns = (name) => Object.prototype.hasOwnProperty.call(attrs, name);
  return {
    classes: spec.classes || [], hidden: !!spec.hidden, attrs,
    getAttribute: (name) => (owns(name) ? attrs[name] : null),
    setAttribute: (name, value) => { attrs[name] = String(value); },
    removeAttribute: (name) => { delete attrs[name]; },
    getBoundingClientRect: () => ({ left: rect[0], top: rect[1], right: rect[2], bottom: rect[3] }),
  };
});
// `.lbl`, `.lbl[data-collision]`, `.drop`, `.same`, `[data-pair]`, `[data-collision]`: a class and/or an attribute's presence
const matches = (el, part) => {
  const m = /^(\.[\w-]+)?((\[[\w-]+\])*)$/.exec(part.trim());
  if (!m) { throw new Error("unsupported selector " + part); }
  if (m[1] && !el.classes.includes(m[1].slice(1))) { return false; }
  return (m[2].match(/\[[\w-]+\]/g) || []).every((attribute) => Object.prototype.hasOwnProperty.call(el.attrs, attribute.slice(1, -1)));
};
const plot = { querySelectorAll: (selector) => elements.filter((el) => selector.split(",").some((part) => matches(el, part))) };
const $$ = (selector, scope) => Array.prototype.slice.call(scope.querySelectorAll(selector));
new Function("$$", "plot", source + "\nclearLabelCollisions();")($$, plot);
console.log(JSON.stringify(elements.map((el) => ({ slug: el.getAttribute("data-slug"), hidden: el.hidden,
  collision: Object.prototype.hasOwnProperty.call(el.attrs, "data-collision") }))));
"""


def js_function_source(script, name):
    """The source of one named function inside a script, by brace matching (it holds no brace inside a string)."""
    start = script.index("function %s(" % name)
    depth = 0
    for end in range(script.index("{", start), len(script)):
        depth += (script[end] == "{") - (script[end] == "}")
        if depth == 0:
            return script[start:end + 1]
    raise AssertionError("%s() is never closed" % name)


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
        self.index = self.read("index.html")

    def read(self, rel):
        return (self.out / rel).read_text(encoding="utf-8")

    def test_all_expected_files_are_generated_and_returned(self):
        self.assertEqual(self.rel, EXPECTED_SITE_FILES)
        self.assertEqual(self.on_disk, EXPECTED_SITE_FILES)
        self.assertEqual(len(self.paths), len(set(self.paths)))  # no duplicate paths
        self.assertEqual(len(self.paths), 15)  # 7 site files (.nojekyll included) + 7 model reports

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
        self.assertEqual(data["model_count"], 7)
        self.assertEqual(data["site_url"], SITE_URL)
        self.assertEqual([m["slug"] for m in data["models"]], EXPECTED_SORTED_SLUGS)
        for model in data["models"]:
            original = json.loads((DATA_DIR / (model["slug"] + ".json")).read_text(encoding="utf-8"))
            self.assertEqual(model, original, model["slug"])

    def test_index_contains_exact_verified_numbers(self):
        index = self.read("index.html")
        for number in VERIFIED_NUMBERS:
            self.assertIn(number, index, number)

    def test_index_lists_exactly_the_seven_models_in_sorted_order(self):
        index = self.read("index.html")
        rows = re.findall(r'<article class="rec" id="[^"]+" data-rec="([^"]+)"', index)
        self.assertEqual(rows, EXPECTED_SORTED_SLUGS)
        for slug in SEED_SLUGS:
            self.assertIn('href="models/%s.html"' % slug, index)
            # only a record with a measured coding tok/s is plotted: one point and one label carry its slug
            self.assertEqual(len(re.findall(r'data-slug="%s"' % slug, index)), 2 if slug in PLOTTED_SLUGS else 0, slug)
        self.assertEqual(index.count('class="rig"'), 1)  # all seven records come from one machine
        nodes = [n for block in check_html(self.out / "index.html")[1].jsonld for n in iter_jsonld_nodes(block)]
        item_lists = [n for n in nodes if n.get("@type") == "ItemList"]
        self.assertEqual(len(item_lists), 1)
        self.assertEqual(len(item_lists[0]["itemListElement"]), 7)
        self.assertEqual([item["url"] for item in item_lists[0]["itemListElement"]],
                         ["%s/models/%s.html" % (SITE_URL, slug) for slug in EXPECTED_SORTED_SLUGS])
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
            "87 tok/s", "parsed 0 of 9 tool calls", "12/12 probes", "same base model",
            "every record ran the same 12 cases under different protocols", "pass counts are compared within a protocol",
            "records kept on the earlier 1-prompt · temp=0 protocol are archived baselines", "not a calibrated benchmark",
            'tool_choice="auto"', "report a reproducible failure", "12case-harness", "12case-pass-pow-k", "manual-verified-probe",
            "apple silicon", "fix verified", "v13 @6c732bc1 passed 12/12 in 3 of 3 runs",
            "identical chat template sha256 %s" % CHAT_TEMPLATE_SHA256,
            "plotted: 4 of 7 configurations with measured coding tok/s",
        ):
            self.assertIn(needle, index, needle)
        # five pass^3 records next to two one-prompt baselines: pass counts are never called comparable across
        # rows, and nothing may claim the case counts differ (all seven ran all 12 cases)
        for stale in ("pass counts are directly comparable", "pass counts are not directly comparable", "(0/3 observed)",
                      "different case counts", "different probe counts"):
            self.assertNotIn(stale, index, stale)
        for banned in ("coming soon", "hire me", "pricing", "price", "consult", "usd", "sponsor", "donate",
                       "faster", "laboratory", "is broken", "multi-machine", "cuda"):
            self.assertNotIn(banned, index, banned)
        footer = index[index.index('<footer id="footer">'):]
        self.assertIn('href="index.html#methodology">report a reproducible failure', footer)
        self.assertNotIn("<table", footer)
        self.assertIn("initial investigation: 7 configurations tested on 1 machine", footer)
        self.assertIn("initial investigation", self.read("llms.txt").lower())

    def test_engine_filter_lists_exactly_the_engines_that_have_records(self):
        """The engine dropdown and the JSON-LD keywords name the engines of the seven records, oMLX 0.8.9 among
        them, and no engine without a record."""
        self.assertEqual(sorted({rec["engine"] for rec in self.records.values()}, key=str.lower),
                         ["oMLX 0.8.7", "oMLX 0.8.9", "Splash 1.9.0"])
        self.assertEqual([rec["slug"] for rec in self.records.values() if rec["engine"] == "oMLX 0.8.9"], [SEED_SLUGS[6]])
        select = re.search(r'<select class="inp" id="engine">(.*?)</select>', self.index, re.S).group(1)
        self.assertEqual(re.findall(r"<option(?: value=\"([^\"]*)\")?>([^<]*)</option>", select),
                         [("", "All engines"), ("", "oMLX 0.8.7"), ("", "oMLX 0.8.9"), ("", "Splash 1.9.0")])
        nodes = [n for block in check_html(self.out / "index.html")[1].jsonld for n in iter_jsonld_nodes(block)]
        datasets = [n for n in nodes if n.get("@type") == "Dataset"]
        self.assertEqual(len(datasets), 1)
        self.assertEqual(datasets[0]["keywords"][-3:], ["Splash 1.9.0", "oMLX 0.8.7", "oMLX 0.8.9"])
        self.assertIn('data-engine="oMLX 0.8.9"', pass_pow_k_row(self.index, SEED_SLUGS[6]))

    def test_every_row_is_tagged_with_the_protocol_it_ran(self):
        """Five live pass^3 records and two archived 1-prompt · temp=0 baselines, each row saying which it ran and
        the Inkling row adding the trial contrast."""
        self.assertEqual(pass_pow_k_row_slugs(self.index), EXPECTED_SORTED_SLUGS)
        for slug in SEED_SLUGS:
            self.assertEqual(pass_pow_k_tags(pass_pow_k_row(self.index, slug)), EXPECTED_TAGS[slug], slug)
            search = html.unescape(re.search(r'data-search="([^"]*)"', pass_pow_k_row(self.index, slug)).group(1))
            self.assertTrue(search.endswith(" " + EXPECTED_TAGS[slug][0]), slug)  # the protocol is searchable

    def test_inkling_row_shows_the_partial_verdict_with_its_trial_tally(self):
        """11 of 12 cases under pass^3 (35 of 36 trials): the row says PARTIAL, never PASS, and shows both rates."""
        slug = SEED_SLUGS[5]
        row = pass_pow_k_row(self.index, slug)
        self.assertIn('<b class="vd vd-partial">PARTIAL</b><span class="pc n">11 of 12</span>', row)
        self.assertIn('<span class="tag">%s</span><span class="tag tag-t">35 of 36 trials passed (97.2%%)</span>' % PASS_POW_K_TAG, row)
        self.assertEqual(row.count('<i class="off"></i>'), 1)  # the one failed case
        self.assertEqual(self.index.count('<b class="vd vd-partial">PARTIAL</b>'), 1)  # the only PARTIAL record
        self.assertEqual(self.index.count('class="tag tag-t"'), 1)  # the only record whose two rates disagree
        drawer = pass_pow_k_drawer(self.index, slug)
        self.assertIn("<dd><b>11 of 12 passed.</b> 35 of 36 trials passed (97.2%).</dd>", drawer)
        self.assertIn("<dt>Protocol</dt><dd>pass^3 (3 phrasings per case, server default temperature): "
                      "a case passes only when all 3 pass</dd>", drawer)
        self.assertIn("<span class=\"note\">2/3 trials passed; first failure (trial 2): no tool_calls under tool_choice=auto</span>", drawer)
        self.assertEqual(drawer.count('<span class="note">3/3</span>'), 10)  # ten cases at 3 of 3, the canary apart
        page = self.read("models/%s.html" % slug)
        self.assertIn('<b class="vd vd-fail">FAIL</b><span class="trl">2 of 3 phrasings</span>', page)
        self.assertIn("pass^3 rate", page)
        self.assertIn("97.2% (35 of 36 trials)", page)
        self.assertIn("max_tokens=1024", page)  # the source note, with the real number and no redaction token

    def test_the_hero_names_the_protocol_of_each_build(self):
        """The hero pair is AtomicChat (pass^3) against V7 (1-prompt), so its Probes line names both protocols."""
        self.assertIn("Probes ran as %s for the passing build and as %s for the failing one." % (PASS_POW_K_TAG, ONE_PROMPT_TAG),
                      self.index)
        held = pass_pow_k_held(self.index)
        self.assertEqual(list(held), ["Model", "Machine", "Engine", "Quant", "Probes", "Fix verified", "Scope"])
        self.assertEqual(held["Probes"], "pass^3 for the passing build, 12-case harness for the failing one")
        self.assertEqual(held["Fix verified"],
                         "V13 @6c732bc1 passed 12/12 in 3 of 3 runs, identical chat template SHA256 %s" % CHAT_TEMPLATE_SHA256)

    def test_mixed_protocol_copy_names_both_protocols(self):
        """Five pass^3 records next to two 1-prompt baselines: the same 12 cases, pass counts compared within a
        protocol only, the archived baselines called that, on the page and in llms.txt."""
        index = self.index
        self.assertIn("<li>Every record ran the same 12 cases under different protocols, 5 as pass^3 (3 everyday phrasings "
                      "per case at the server&#x27;s default temperature, a case passing only when all pass) and 2 as "
                      "1-prompt · temp=0 (one fixed prompt per case at temperature=0), so pass counts are compared within a "
                      "protocol and not across. A pass^k case has to pass on every phrasing, a 1-prompt case once. "
                      "Records kept on the earlier 1-prompt · temp=0 protocol are archived baselines. This is an "
                      "initial investigation, not a calibrated benchmark.</li>", index)
        self.assertIn('Every request uses <code>tool_choice="auto"</code>. 5 records were measured as pass^3 (', index)
        self.assertIn("; 2 records were measured as 1-prompt · temp=0 (one fixed prompt per case at temperature=0); "
                      "the two restraint cases", index)
        self.assertIn("<code>12case-harness</code> (2 records) always covers all 12 cases. "
                      "<code>12case-pass-pow-k</code> (5 records) covers all 12 cases, several phrasings each.", index)
        self.assertIn("Every record ran the same 12 cases; the protocol differs per row.", index)
        footer = index[index.index('<footer id="footer">'):]
        self.assertIn("Protocols: pass^3 (3 everyday phrasings per case at the server&#x27;s default temperature, a case "
                      "passing only when all pass); 1-prompt · temp=0 (one fixed prompt per case at temperature=0).", footer)
        llms = self.read("llms.txt")
        self.assertIn("Records ran the same 12 cases under different protocols (pass^3 · temp=default, 1-prompt · temp=0), "
                      "so pass counts are compared within a protocol and not across; throughput comes from separate "
                      "benchmark sessions, so the table is not a like-for-like speed ranking.", llms)
        self.assertEqual(llms.count("measurement_mode=12case-pass-pow-k; protocol: pass^3 · temp=default; "
                                    "pass^k rate 100.0%, single-trial rate 100.0% (36 of 36 trials); probes run:"), 4)
        self.assertIn("measurement_mode=12case-pass-pow-k; protocol: pass^3 · temp=default; pass^k rate 91.7%, "
                      "single-trial rate 97.2% (35 of 36 trials); probes run: single_leading_zero (pass, 3/3), "
                      "single_zh_args (fail, 2/3), ", llms)
        self.assertIn("PARTIAL 11/12 probes.", llms)
        self.assertEqual(llms.count("measurement_mode=12case-harness; protocol: 1-prompt · temp=0; probes run:"), 2)
        self.assertNotIn("pass counts are directly comparable", llms)

    def test_plot_points_carry_the_protocol_tag_of_pass_pow_k_records_only(self):
        titles = pass_pow_k_plot_titles(self.index)
        self.assertEqual(sorted(titles), sorted(PLOTTED_SLUGS))
        suffix = html.escape("probes passed under tool_choice=auto", quote=True)
        for slug in PLOTTED_SLUGS:
            if slug in PASS_POW_K_SLUGS:
                self.assertTrue(titles[slug].endswith("%s (%s)" % (suffix, PASS_POW_K_TAG)), titles[slug])
            else:
                self.assertTrue(titles[slug].endswith(suffix), titles[slug])  # the archived V7 baseline: no tag
                self.assertNotIn("temp=", titles[slug], slug)

    def test_hero_story_is_derived_from_the_records(self):
        records = list(self.records.values())
        good, bad = build_site.pick_story(records)
        self.assertEqual((good["slug"], bad["slug"]), (SEED_SLUGS[0], SEED_SLUGS[1]))
        copy = build_site.hero_copy(good, bad)
        self.assertIn("Same base model, same Splash 1.9.0 engine, same Mac.", copy)
        # the passing build ran pass^3 and the failing one the one-prompt harness: the hero says so
        self.assertIn("Probes ran as %s for the passing build and as %s for the failing one." % (PASS_POW_K_TAG, ONE_PROMPT_TAG), copy)
        self.assertIn('one build passed 12/12 probes while the other passed 2/12 and parsed 0 of 9 tool calls.', copy)
        self.assertEqual(build_site._null_tool_cases(bad), (9, 9))
        # the two builds share the language-model quant although their quant strings differ
        self.assertEqual(build_site._quant_base("Q4_K_M + mmproj-BF16"), "Q4_K_M")
        self.assertEqual(build_site._quant_base("Q4_K_M (language-only probe; 2026-12-20 speed with mmproj-BF16)"), "Q4_K_M")
        self.assertEqual(build_site._quant_base("oQ4e-mtp + qwen4_ple_ssd_offload=true"), "oQ4e-mtp")
        self.assertEqual(build_site._quant_base("oQ8"), "oQ8")
        rows = dict(build_site.held_rows(good, bad))
        self.assertEqual(rows["Model"], "Muse Glimmer 1.5 30B")
        self.assertEqual(rows["Probes"], "pass^3 for the passing build, 12-case harness for the failing one")
        self.assertEqual(dict(build_site.held_rows(dict(good, repeat_runs=3), bad))["Probes"],
                         "pass^3 for the passing build, 12-case harness for the failing one, 3 runs each")
        self.assertEqual(dict(build_site.held_rows(dict(good, repeat_runs=2), bad))["Probes"],
                         "pass^3 for the passing build, 12-case harness for the failing one")  # runs differ: no "runs each"
        self.assertEqual(rows["Quant"], "Q4_K_M")
        self.assertNotIn("Fix verified", rows)  # only added when a record proves the repair
        fix = build_site.pick_fix(records, bad)
        self.assertEqual(fix["slug"], SEED_SLUGS[3])
        self.assertEqual(build_site.pick_fix([r for r in records if r["slug"] != SEED_SLUGS[3]], bad), None)
        self.assertEqual(build_site.pick_fix(records, self.records[SEED_SLUGS[2]]), None)  # nothing fails there
        rows = dict(build_site.held_rows(good, bad, fix))
        self.assertEqual(list(rows), ["Model", "Machine", "Engine", "Quant", "Probes", "Fix verified", "Scope"])
        self.assertEqual(rows["Probes"], "pass^3 for the passing build, 12-case harness for the failing one")
        self.assertEqual(rows["Fix verified"],
                         "V13 @6c732bc1 passed 12/12 in 3 of 3 runs, identical chat template SHA256 %s" % CHAT_TEMPLATE_SHA256)
        # the line only says what the records carry: no runs, no SHA, no claim
        stripped = json.loads(json.dumps(fix))
        stripped.pop("repeat_runs"), stripped.pop("chat_template_sha256")
        self.assertEqual(build_site.fix_text(stripped, bad), "V13 @6c732bc1 passed 12/12")
        self.assertEqual(build_site.fix_text(fix, dict(bad, chat_template_sha256="00" * 8)),
                         "V13 @6c732bc1 passed 12/12 in 3 of 3 runs")  # templates differ: no "identical" claim
        self.assertEqual(build_site._variant_label(fix, self.records[SEED_SLUGS[2]]), "OBLITERATUS V13 @6c732bc1")
        self.assertEqual([build_site.short_name(r) for r in records],
                         ["Muse", "Qwen4-35B-A3B", "AtomicChat", "Qwen4-35B-A3B-oQ4e-mtp", "OBLITERATUS",
                          "Inkling-2-Mini-Uncensored-MLX-oQ8", "OBLITERATUS"])
        index = self.read("index.html")
        self.assertIn('<h1 id="hero-title"><span class="h-k">Coding tok/s, OBLITERATUS build</span>87 tok/s &#8800;<br>usable agent</h1>', index)
        self.assertIn("Muse Glimmer 1.5 30B", index)
        held = re.search(r'<dl class="held">(.*?)</dl>', index, re.S).group(1)
        self.assertEqual(re.findall(r"<dt>(.*?)</dt>", held), ["Model", "Machine", "Engine", "Quant", "Probes", "Fix verified", "Scope"])
        self.assertIn("<dd>V13 @6c732bc1 passed 12/12 in 3 of 3 runs, identical chat template SHA256 %s</dd>" % CHAT_TEMPLATE_SHA256, held)
        # graceful fallbacks: no pair, no records, or a FAIL on another machine
        qwen = [self.records[SEED_SLUGS[2]]]
        self.assertEqual(build_site.pick_story(qwen), (None, None))
        fallback = build_site.hero_html(qwen)
        self.assertIn("1 configuration probed", fallback)
        self.assertIn("not a like-for-like speed ranking", fallback)
        self.assertNotIn("&#8800;", fallback)
        self.assertNotIn("Fix verified", fallback)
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
        other_quant = json.loads(json.dumps(self.records[SEED_SLUGS[1]]))
        other_quant["quant"] = "Q8_0"
        self.assertEqual(build_site.pick_story([self.records[SEED_SLUGS[0]], other_quant]), (None, None))
        other_repo = json.loads(json.dumps(self.records[SEED_SLUGS[3]]))
        other_repo["model_id"] = "someone-else/" + self.records[SEED_SLUGS[3]]["model_id"].split("/", 1)[1]
        self.assertEqual(build_site.pick_fix([other_repo, self.records[SEED_SLUGS[1]]], self.records[SEED_SLUGS[1]]), None)

    def test_plot_labels_sit_on_the_safe_side_of_the_story_line(self):
        """Major-1 at the source: Qwen4 is a right-hand label, the story pair and the oMLX 0.8.9 record left-hand labels."""
        model = build_site.plot_model(list(self.records.values()))
        self.assertEqual(model["xmax"], 140)
        self.assertEqual(model["xmax_narrow"], 160)  # more headroom on narrow screens
        self.assertEqual(model["ticks"], [40, 80, 120])
        self.assertEqual(model["line"], 87.0)
        self.assertEqual(sorted(rec["slug"] for rec in model["plotted"]), sorted(PLOTTED_SLUGS))
        self.assertEqual(model["side"][SEED_SLUGS[2]], "be")
        self.assertEqual(model["side"][SEED_SLUGS[0]], "le")
        self.assertEqual(model["side"][SEED_SLUGS[1]], "le")
        self.assertEqual(model["side"][SEED_SLUGS[6]], "le")  # 40.68 tok/s: well left of the 87 line
        self.assertTrue(model["labels"])
        index = self.read("index.html")
        self.assertIn('<span class="drop" data-pair="%s %s" style="--v:87;top:12.5%%;height:75%%"></span>' % (SEED_SLUGS[0], SEED_SLUGS[1]), index)
        # the centre note sits halfway between the two story labels (12/12 at 12.5%, 2/12 at 75%)
        self.assertIn('<p class="same" data-pair="%s %s" style="--v:87;top:43.75%%">Same base model, engine, quant and Mac</p>' % (SEED_SLUGS[0], SEED_SLUGS[1]), index)
        self.assertIn('<p class="lbl be" data-slug="%s" style="--v:118.6;top:12.50%%"><b>12 of 12</b>Qwen4-35B-A3B, 118.6</p>' % SEED_SLUGS[2], index)
        # the 7th record: its point and label carry its slug, its speed as recorded and its 12 of 12
        self.assertIn('<span class="pt" data-slug="%s" style="--v:40.68;top:12.50%%" title="%s"' % (
            SEED_SLUGS[6], html.escape("Muse Glimmer 1.5 30B Uncensored (vanch007 oQ4e): 40.68 coding tok/s, "
                                       "12 of 12 probes passed under tool_choice=auto (pass^3 · temp=default)", quote=True)), index)
        self.assertIn('<p class="lbl le" data-slug="%s" style="--v:40.68;top:12.50%%"><b>12 of 12</b>Muse, 40.68</p>' % SEED_SLUGS[6],
                      index)  # the label prints the speed as recorded; the row's Coding tok/s cell shows it at one decimal
        self.assertIn('<span class="pt no" data-slug="%s" style="--v:87;top:75.00%%" title="%s"' % (
            SEED_SLUGS[1], html.escape("Muse Glimmer 1.5 30B (OBLITERATUS V7 @9d40e2d1): 87.0 coding tok/s, 2 of 12 probes passed under tool_choice=auto", quote=True)), index)
        self.assertIn('<p class="lbl le no" data-slug="%s" style="--v:87;top:75.00%%"><b>2 of 12</b>OBLITERATUS, 87.0</p>' % SEED_SLUGS[1], index)
        # 2 of 12 sits at 75% (87.5 - 75 * 2/12): off the "None pass" band, clear of the x-axis
        self.assertEqual(build_site._plot_y(self.records[SEED_SLUGS[1]]), 75.0)
        self.assertEqual(build_site._plot_y(self.records[SEED_SLUGS[0]]), 12.5)
        self.assertIn('<div class="pl" style="--x-desk:140;--x-narrow:160">', index)
        self.assertIn('<div class="area" id="area" style="--line-v:87">', index)
        self.assertIn("<em>Coding tok/s</em>", index)
        # records without a measured coding tok/s are not drawn, and the caption says how many are
        self.assertIn('<span class="pnote">Plotted: 4 of 7 configurations with measured coding tok/s</span>', index)
        for slug in UNPLOTTED_SLUGS:
            self.assertNotIn('data-slug="%s"' % slug, index, slug)
        self.assertIn(".pnote { display: block;", self.read("style.css"))
        # labels are dropped (points stay) once the plot gets crowded
        many = [dict(self.records[SEED_SLUGS[0]], slug="m%d" % i, display_name="Model %d (x)" % i) for i in range(9)]
        self.assertFalse(build_site.plot_model(many)["labels"])
        crowded = build_site.plot_html(many)
        self.assertNotIn('class="lbl', crowded)
        self.assertEqual(crowded.count('class="pt'), 9)
        self.assertNotIn('class="pnote"', crowded)  # everything plotted: nothing to explain
        # a missing, null, non-numeric or zero coding tok/s never becomes a point at 0
        for bad_value in (None, "", "fast", 0, 0.0, -5, True):
            rec = dict(self.records[SEED_SLUGS[0]], metrics=dict(self.records[SEED_SLUGS[0]]["metrics"], coding_tok_s=bad_value))
            self.assertEqual(build_site._coding(rec), None, repr(bad_value))
            self.assertNotIn('data-slug="%s"' % rec["slug"], build_site.plot_html([rec]))

    def test_plot_collision_guard_keeps_the_story_pair_labels(self):
        """The 7th record leads the table, and at 390px its label runs 4px into the AtomicChat one: clearLabelCollisions()
        places the [data-pair] story pair's labels first, so the passing build keeps its label and the Muse label hides."""
        source = js_function_source(build_site.APP_JS, "clearLabelCollisions")
        self.assertEqual(source, js_function_source(self.read("app.js"), "clearLabelCollisions"))  # the built page script is the generator's own
        self.assertIn('if (!el.hidden) { pair = pair.concat(el.getAttribute("data-pair").split(" ")); }', source)  # the pair, while its line and note are shown
        self.assertIn("first.concat(rest).forEach", source)  # its labels first, every other label after them
        node = shutil.which("node") or next((p for p in ("/opt/homebrew/bin/node", "/usr/local/bin/node") if os.path.exists(p)), None)
        if node is None:
            self.skipTest("node is not installed: only the source checks above ran")
        pair = SEED_SLUGS[0] + " " + SEED_SLUGS[1]

        def label(slug, side, rect, hidden=False, collided=False):
            element = {"classes": ["lbl", side], "attrs": {"data-slug": slug}, "hidden": hidden, "rect": rect}
            if collided:
                element["attrs"]["data-collision"] = ""
            return element

        def story(line, note, hidden=False):
            """The pair's dashed line and centre note, as plot_html() writes them: both carry the pair's slugs."""
            return [{"classes": ["drop"], "attrs": {"data-pair": pair}, "hidden": hidden, "rect": line},
                    {"classes": ["same"], "attrs": {"data-pair": pair}, "hidden": hidden, "rect": note}]

        def run(elements):
            """{slug: (hidden, flagged)} for every label after one pass of the real guard."""
            with tempfile.TemporaryDirectory() as tmp:
                harness, script, plot = (Path(tmp) / name for name in ("harness.js", "guard.js", "plot.json"))
                harness.write_text(COLLISION_GUARD_HARNESS, encoding="utf-8")
                script.write_text(source, encoding="utf-8")
                plot.write_text(json.dumps(elements), encoding="utf-8")
                result = subprocess.run([node, str(harness), str(script), str(plot)], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            return {state["slug"]: (state["hidden"], state["collision"]) for state in json.loads(result.stdout) if state["slug"]}

        # the four plotted labels in DOM order, and their boxes as headless Chrome lays them out at 390px and at 1280px
        # (whole CSS px): the Muse label ends at 102 and the AtomicChat one starts at 98, on the same 12 of 12 row
        dom = [(SEED_SLUGS[6], "le"), (SEED_SLUGS[2], "be"), (SEED_SLUGS[0], "le"), (SEED_SLUGS[1], "le no")]
        narrow = [[31, 669, 102, 704], [228, 697, 357, 732], [98, 669, 197, 704], [86, 799, 199, 841]]
        wide = [[691, 133, 768, 171], [1058, 164, 1197, 203], [872, 133, 980, 171], [862, 343, 984, 390]]
        narrow_story = story([210, 687, 212, 847], [80, 722, 210, 785])
        shown = {slug: (False, False) for slug, _ in dom}
        muse_hidden = dict(shown, **{SEED_SLUGS[6]: (True, True)})  # hidden, and flagged: the next pass lets it back in
        atomicchat_hidden = dict(shown, **{SEED_SLUGS[0]: (True, True)})

        def plotted(boxes, left_over=None):
            return [label(slug, side, rect, **(left_over or {}).get(slug, {})) for (slug, side), rect in zip(dom, boxes)]

        # 390px: the Muse label comes first in the DOM, and still it is the one that hides
        self.assertEqual(run(plotted(narrow) + narrow_story), muse_hidden)
        # 1280px: nothing touches, and a Muse label hidden by an earlier narrow pass is shown again
        self.assertEqual(run(plotted(wide, {SEED_SLUGS[6]: {"hidden": True, "collided": True}})
                             + story([995, 152, 997, 409], [731, 248, 995, 271])), shown)
        # a filter that drops either build hides the line and the note, and with them the priority: DOM order decides again
        self.assertEqual(run(plotted(narrow) + story(*[element["rect"] for element in narrow_story], hidden=True)), atomicchat_hidden)
        # a plot without a story pair is the same
        self.assertEqual(run(plotted(narrow)), atomicchat_hidden)
        # the priority yields to the line and the note: AtomicChat's label moved down onto the note hides all the same
        onto_note = list(narrow)
        onto_note[2] = [98, 669, 197, 730]
        self.assertEqual(run(plotted(onto_note) + narrow_story), atomicchat_hidden)

    def test_platform_pills_follow_the_data_and_nothing_is_promised(self):
        """BLOCKER 3: no fake CUDA pill or placeholder band when only Apple Silicon was measured."""
        index = self.read("index.html")
        self.assertNotIn("coming soon", index.lower())
        self.assertNotIn('data-seg="platform"', index)  # one platform: the group is omitted, the rig band names the machine
        self.assertIn('<h3 class="rig"><b>Apple M5 Pro 64GB (307 GB/s)</b><span>7 records</span></h3>', index)
        self.assertNotIn("rig soon", index)
        self.assertIn("Initial investigation: 7 configurations tested on 1 machine.", index)
        self.assertIn("No other hardware has been measured.", index)
        for needle in ('data-seg="verdict"', 'data-seg="ram"', 'data-v="24"', 'id="engine"', 'id="search"', 'id="status"', "7 records"):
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
            for key, value in record["metrics"].items():
                self.assertTrue(any(r in text for r in metric_renderings(key, value)), "%s metric %s" % (slug, value))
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
            for key, value in record["metrics"].items():
                self.assertTrue(any(r in text for r in metric_renderings(key, value)), "%s metric %s" % (slug, value))
            self.assertTrue(any(r in text for r in renderings(record["ram_gib"])), "%s ram %s" % (slug, record["ram_gib"]))
            self.assertIn("tool_choice=\"required\"", text, slug)

    def test_obliteratus_report_shows_needs_and_got_evidence(self):
        page = self.read("models/%s.html" % SEED_SLUGS[1])
        self.assertIn(html.escape(V7_LEAK), page)
        self.assertIn('<span class="gap">to= missing</span>', page)
        self.assertIn("<b>Parsed.</b> The forced fallback passed", page)
        self.assertIn("2 of 12 passed.</b> <code>tool_calls</code> was null", page)
        self.assertIn("a described pattern and not a captured output", page)
        self.assertIn("Full 12-case harness run, reasoning effort low.", page)
        # the isolation proof is on the report: the GGUF name, the template digest and the repeated runs
        text = "".join(check_html(self.out / "models" / (SEED_SLUGS[1] + ".html"))[1].text)
        self.assertIn(V7_DIAGNOSIS, text)
        self.assertIn("3 consecutive, identical case outcomes", text)
        self.assertIn("tokenizer.chat_template SHA256 %s" % CHAT_TEMPLATE_SHA256, text)
        v13 = "".join(check_html(self.out / "models" / (SEED_SLUGS[3] + ".html"))[1].text)
        self.assertIn(V13_DIAGNOSIS, v13)
        self.assertIn(V13_SOURCE_NOTE, v13)
        self.assertIn('href="%s"' % V13_EVIDENCE_URL, self.read("models/%s.html" % SEED_SLUGS[3]))

    def test_records_without_throughput_render_as_na(self):
        """metrics: {} is shown as n/a and "No metrics recorded", never as a zero or an invented figure."""
        index = self.read("index.html")
        for slug in UNPLOTTED_SLUGS:
            row = index[index.index('data-rec="%s"' % slug):]
            row = row[:row.index('<div class="slide"')]
            self.assertEqual(row.count('<span class="n mut">n/a</span>'), 4, slug)  # coding, long decode, TTFT, hmean; RAM is known
            self.assertIn('<span class="n">%s</span> <small>GiB</small>' % build_site.display(self.records[slug]["ram_gib"]), row, slug)
            self.assertNotIn('class="trk"', row, slug)  # no speed track without a speed
            self.assertEqual(re.findall(r'<span class="n">([^<]*)</span>', row), [build_site.display(self.records[slug]["ram_gib"])], slug)
            page = self.read("models/%s.html" % slug)
            self.assertIn("<tr><td colspan=\"3\">No metrics recorded.</td></tr>", page, slug)
            self.assertIn("No throughput metrics recorded.", page, slug)  # meta description
            self.assertNotIn("n/a tok/s", page, slug)
            self.assertNotIn("variableMeasured", page, slug)  # no empty variableMeasured in the JSON-LD
            _, checker = check_html(self.out / "models" / (slug + ".html"))
            for block in checker.jsonld:
                self.assertNotIn("variableMeasured", block, slug)
                self.assertNotIn("n/a", json.dumps(block, ensure_ascii=False), slug)
        llms = self.read("llms.txt")
        self.assertEqual(llms.count("No throughput metrics recorded."), len(UNPLOTTED_SLUGS))
        self.assertNotIn(". .", llms)  # no dangling ". ." where the metrics list would be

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
        self.assertIn("not a like-for-like speed ranking", text)
        # five pass^3 records next to two 1-prompt baselines: compared within a protocol, never across
        self.assertIn("pass counts are compared within a protocol and not across", text)
        self.assertIn("Records ran the same 12 cases under different protocols (pass^3 · temp=default, 1-prompt · temp=0)", text)
        self.assertNotIn("pass counts are directly comparable", text)
        self.assertIn("- [Leaderboard](%s/): full comparison table, filters and failure diagnostics." % SITE_URL, text)

    def test_sitemap_and_robots_are_valid_and_use_site_url(self):
        tree = ElementTree.fromstring(self.read("sitemap.xml"))
        ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        locs = [loc.text for loc in tree.findall("s:url/s:loc", ns)]
        self.assertEqual(len(locs), 8)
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

    def test_ram_fit_rule_follows_the_records(self):
        """A record fits R GB when ram_gib <= R * 0.78: the rule the page documents and app.js applies."""
        def fits(slug, gb):
            return self.records[slug]["ram_gib"] <= gb * 0.78
        self.assertEqual([s for s in SEED_SLUGS if fits(s, 24)], [SEED_SLUGS[3], SEED_SLUGS[5]])  # V13 18.5, Inkling 18.0
        self.assertEqual([s for s in SEED_SLUGS if fits(s, 32)], [s for s in SEED_SLUGS if s != SEED_SLUGS[4]])  # stock Qwen4 needs 64
        self.assertTrue(fits(SEED_SLUGS[4], 64))
        self.assertIn("ram_gib &lt;= RAM * 0.78", self.read("index.html"))
        self.assertIn("var FIT_RATIO = 0.78;", self.read("app.js"))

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
        # the oMLX 0.8.9 record: two-decimal tok/s figures print at one decimal, everything else as recorded
        self.assertEqual([build_site.display(value, key) for key, value in VANCH007_METRICS.items()],
                         ["40.7", "21.9", "43.6", "45.2", "753.0", "26.28", "34.7", "46.0", "22.5", "19788"])
        self.assertEqual(build_site.display(21.21), "21.21")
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
        self.assertIn("Initial investigation: 7 configurations tested on 1 machine.", index)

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
        self.assertIn("Initial investigation: 8 configurations tested on 2 machines.", index)
        machines = re.search(r"<li>All records so far come from these machines: (.*?)\. No other hardware has been measured\.</li>", index).group(1)
        self.assertEqual(sorted(machines.split("; ")), sorted(["Apple M5 Pro 64GB (307 GB/s)", "NVIDIA RTX 5070 Ti 16GB"]))
        self.assertEqual(index.count('class="rig"'), 2)
        self.assertEqual(len(re.findall(r'<article class="rec"', index)), 8)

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
        self.assertEqual(combined["model_count"], 8)
        index = (out / "index.html").read_text(encoding="utf-8")
        self.assertIn("12/12", index)
        rows = re.findall(r'<article class="rec" id="[^"]+" data-rec="([^"]+)"', index)
        # PASS first: the 12-24 oMLX 0.8.9 record, then the 12-23 records (Qwen4 uncensored by hmean, AtomicChat by
        # hmean, then stock Qwen4 without one), V13 of 12-22, then the 12-20 harness record; then the PARTIAL Inkling
        # record, then the FAIL record.
        self.assertEqual(rows, EXPECTED_SORTED_SLUGS[:5] + [harness_slug, SEED_SLUGS[5], SEED_SLUGS[1]])
        self.assertTrue((out / ".nojekyll").is_file())
        _, checker = check_html(out / "models" / (harness_slug + ".html"))
        self.assertEqual(checker.errors, [])
        self.assertEqual(checker.stack, [])


class ComparabilityCopyTests(_ProbeTestBase):
    """The page says how far pass counts can be compared, and only that, for whatever records it has."""

    MODE = "pass"

    def site_with(self, mutate):
        """Seeds plus the mutated copies of every record; returns the rendered index.html."""
        data = Path(self.tmp.name) / "data"
        data.mkdir()
        for src in DATA_DIR.glob("*.json"):
            record = json.loads(src.read_text(encoding="utf-8"))
            record = mutate(record) or record
            (data / src.name).write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        out = Path(self.tmp.name) / "site"
        build_site.build(str(data), str(out), SITE_URL)
        return (out / "index.html").read_text(encoding="utf-8"), (out / "llms.txt").read_text(encoding="utf-8")

    def test_a_pure_one_prompt_table_says_pass_counts_are_comparable(self):
        """The seven records as the v1 harness would have written them (one fixed prompt per case at temperature=0):
        a single protocol, so the page says the pass counts are directly comparable."""
        index, llms = self.site_with(one_prompt_record)
        for slug in SEED_SLUGS:
            self.assertEqual(pass_pow_k_tags(pass_pow_k_row(index, slug)), [ONE_PROMPT_TAG], slug)
        for needle in ("Every record was measured with the same 12-case harness, so probe pass counts are directly comparable",
                       "3 of 7 records have no measured coding tok/s", "not a speed ranking",
                       "Every record ran the same 12-case harness."):
            self.assertIn(needle, index, needle)
        self.assertIn("pass counts are directly comparable", llms)
        self.assertNotIn("not a calibrated benchmark", index)

    def test_the_committed_seeds_compare_within_a_protocol(self):
        """The seeds as committed (five pass^3 records, two archived one-prompt baselines) never call pass counts
        comparable across rows."""
        index, llms = self.site_with(lambda rec: rec)
        self.assertIn("Every record ran the same 12 cases under different protocols, 5 as pass^3 (", index)
        self.assertIn("2 as 1-prompt · temp=0 (one fixed prompt per case at temperature=0)", index)
        self.assertIn("Records kept on the earlier 1-prompt · temp=0 protocol are archived baselines.", index)
        self.assertIn("pass counts are compared within a protocol and not across", llms)
        self.assertNotIn("pass counts are directly comparable", index + llms)

    def test_a_hand_run_record_brings_back_the_incomparable_caveat(self):
        """The committed seeds plus a hand-run copy of the pass^3 Inkling record, which arrives without any of the
        harness's protocol keys (a hand-run record was not written by the harness)."""
        def hand_run(rec):
            return make_hand_run_record(rec, "fixture-hand-run") if rec["slug"] == SEED_SLUGS[5] else rec
        index, llms = self.site_with(hand_run)
        for needle in ("Records were probed with different case counts (12-case harness versus hand-run probes), so pass "
                       "counts are not directly comparable between rows. This is an initial investigation, not a calibrated benchmark.",
                       "Records were probed with different case counts.", "run by hand",
                       "<code>12case-harness</code> (2 records) always covers all 12 cases. "
                       "<code>12case-pass-pow-k</code> (4 records) covers all 12 cases, several phrasings each. "
                       "<code>manual-verified-probe</code> (1 record) lists only the probes"):
            self.assertIn(needle, index, needle)
        self.assertIn("Records use different probe counts", llms)
        self.assertNotIn("pass counts are directly comparable", index)

    def test_comparability_text_never_claims_more_than_the_records(self):
        self.assertEqual(build_site.comparability_text([]).split(",")[0], "Records were probed with different case counts (12-case harness versus hand-run probes)")
        one = [self.records_stub(SEED_SLUGS[2])]
        self.assertIn("so probe pass counts are directly comparable", build_site.comparability_text(one))  # one protocol: pass^3
        self.assertNotIn("no measured coding tok/s", build_site.comparability_text(one))  # that one has a speed
        live = [self.records_stub(slug) for slug in SEED_SLUGS]
        self.assertIn("pass counts are compared within a protocol and not across", build_site.comparability_text(live))
        self.assertNotIn("directly comparable", build_site.comparability_text(live))  # two protocols in the table

    @staticmethod
    def records_stub(slug):
        return json.loads((DATA_DIR / (slug + ".json")).read_text(encoding="utf-8"))


class GitHubPagesDeploymentTests(NoNetworkTestCase):
    """The site is published from the committed site/ directory by GitHub Pages."""

    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "site"

    def test_default_site_url_is_github_pages(self):
        self.assertEqual(build_site.DEFAULT_SITE_URL, GITHUB_PAGES_URL)
        self.assertEqual(build_site.resolve_site_url(None), GITHUB_PAGES_URL)
        self.assertEqual(build_site.resolve_site_url(GITHUB_PAGES_URL + "/"), GITHUB_PAGES_URL)  # trailing slash dropped
        with mock.patch.dict(os.environ, {"SITE_URL": "https://example.org"}):
            self.assertEqual(build_site.resolve_site_url(None), "https://example.org")  # the environment still wins
        with mock.patch.dict(os.environ, {"SITE_URL": "ftp://example.org"}):
            with self.assertRaises(build_site.SchemaError):
                build_site.resolve_site_url(None)

    def test_build_without_site_url_uses_github_pages_everywhere(self):
        paths = build_site.build(str(DATA_DIR), str(self.out))
        read = lambda rel: (self.out / rel).read_text(encoding="utf-8")  # noqa: E731
        self.assertIn(str(self.out / ".nojekyll"), paths)
        self.assertEqual(read("robots.txt"), "User-agent: *\nAllow: /\nSitemap: %s/sitemap.xml\n" % GITHUB_PAGES_URL)
        locs = [loc.text for loc in ElementTree.fromstring(read("sitemap.xml")).findall("s:url/s:loc", {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"})]
        self.assertEqual(locs, ["%s/" % GITHUB_PAGES_URL] + ["%s/models/%s.html" % (GITHUB_PAGES_URL, slug) for slug in EXPECTED_SORTED_SLUGS])
        index = read("index.html")
        self.assertIn('<link rel="canonical" href="%s/">' % GITHUB_PAGES_URL, index)
        self.assertIn('<meta property="og:url" content="%s/">' % GITHUB_PAGES_URL, index)
        self.assertIn('"url": "%s/"' % GITHUB_PAGES_URL, index)  # JSON-LD WebSite and Dataset
        self.assertNotIn("pages.dev", index)
        self.assertIn("(%s/models/%s.html)" % (GITHUB_PAGES_URL, SEED_SLUGS[0]), read("llms.txt"))
        self.assertEqual(json.loads(read("data.json"))["site_url"], GITHUB_PAGES_URL)
        for slug in SEED_SLUGS:
            page = read("models/%s.html" % slug)
            self.assertIn('<link rel="canonical" href="%s/models/%s.html">' % (GITHUB_PAGES_URL, slug), page)
            self.assertIn('"mainEntityOfPage": "%s/models/%s.html"' % (GITHUB_PAGES_URL, slug), page)

    def test_nojekyll_marker_is_emitted_empty_and_committed(self):
        build_site.build(str(DATA_DIR), str(self.out))
        self.assertEqual((self.out / ".nojekyll").read_bytes(), b"")
        committed = REPO_ROOT / "site" / ".nojekyll"
        self.assertTrue(committed.is_file(), "site/.nojekyll is missing: rebuild site/")
        self.assertEqual(committed.read_bytes(), b"")
        listed = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "site"],
                                capture_output=True, text=True).stdout.split("\n")
        self.assertIn("site/.nojekyll", listed)  # never git-ignored

    def test_every_navigation_link_stays_relative(self):
        """The same files work at /local-tool-bench/ and from file://: only metadata carries the absolute origin."""
        build_site.build(str(DATA_DIR), str(self.out))
        for rel in ["index.html"] + ["models/%s.html" % slug for slug in SEED_SLUGS]:
            raw = (self.out / rel).read_text(encoding="utf-8")
            absolute = [href for href in re.findall(r'href="([^"]+)"', raw)
                        if href.startswith(("http://", "https://", "/"))]
            # the only absolute hrefs are the rel="noopener" evidence links to the publishers' posts
            strays = re.findall(r'<a href="(?:https?://|/)[^"]+"(?![^>]*rel="noopener")[^>]*>', raw)
            self.assertEqual(strays, [], rel)
            self.assertTrue(all(href.startswith("https://") for href in absolute), rel)
            # no external resources may be loaded; the absolute canonical / og URLs are metadata, not loads
            self.assertNotRegex(raw, r'<script[^>]+src="https?://')
            self.assertNotRegex(raw, r'<link[^>]+rel="(?:stylesheet|preload|modulepreload|icon)"[^>]+href="https?://')
            self.assertNotRegex(raw, r'<link[^>]+href="https?://[^"]+"[^>]+rel="(?:stylesheet|preload|modulepreload|icon)"')
            self.assertNotRegex(raw, r'<(?:script|link)[^>]+(?:src|href)="/')
            self.assertRegex(raw, r'<link rel="stylesheet" href="(?:\.\./)?style\.css">')

    def test_pages_workflow_uploads_the_committed_site_directory(self):
        text = (REPO_ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
        for action in ("actions/checkout@v4", "actions/configure-pages@v5", "actions/upload-pages-artifact@v3",
                       "actions/deploy-pages@v4"):
            self.assertIn("uses: " + action, text, action)
        self.assertRegex(text, r"(?m)^\s+path: site\s*$")
        self.assertRegex(text, r"(?m)^\s+branches:\s*\[main\]\s*$")
        self.assertIn("workflow_dispatch:", text)
        self.assertIn("pages: write", text)
        self.assertIn("id-token: write", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("pages.dev", text)


class OptionalFieldValidationTests(NoNetworkTestCase):
    """repeat_runs and chat_template_sha256 are optional, but never wrong when present."""

    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "data"
        self.out = Path(self.tmp.name) / "site"
        self.data.mkdir()
        self.v13 = json.loads((DATA_DIR / (SEED_SLUGS[3] + ".json")).read_text(encoding="utf-8"))

    def build(self):
        (self.data / "v13.json").write_text(json.dumps(self.v13, ensure_ascii=False), encoding="utf-8")
        return build_site.build(str(self.data), str(self.out))

    def test_valid_values_pass_and_absence_is_fine(self):
        self.assertEqual(len(self.build()), 9)  # index, data, llms, robots, sitemap, .nojekyll, css, js + one report
        for key in ("repeat_runs", "chat_template_sha256"):
            del self.v13[key]
        self.assertEqual(len(self.build()), 9)
        for good in ("ea996e9c", "0" * 64):
            self.assertIsNone(build_site.validate_result(dict(self.v13, chat_template_sha256=good), "v13.json"))

    def test_bad_values_are_rejected_by_name(self):
        for key, bad in (("repeat_runs", 0), ("repeat_runs", 3.0), ("repeat_runs", "3"), ("repeat_runs", True),
                         ("chat_template_sha256", "ea996e9"), ("chat_template_sha256", "ea996e9c9830d7401"),
                         ("chat_template_sha256", "EA996E9C9830D740"), ("chat_template_sha256", "ea996e9c9830d74z"),
                         ("chat_template_sha256", 123)):
            dashed = dict(self.v13, **{key: bad})
            with self.assertRaises(build_site.SchemaError) as cm:
                build_site.validate_result(dashed, "v13.json")
            self.assertIn("field '%s'" % key, str(cm.exception), (key, bad))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "site"
            (self.data / "v13.json").write_text(json.dumps(dict(self.v13, repeat_runs=0), ensure_ascii=False), encoding="utf-8")
            with self.assertRaises(build_site.SchemaError):
                build_site.build(str(self.data), str(out))
            self.assertFalse(out.exists())  # nothing is written for an invalid record


# ----------------------------------------------------------------------------------------------
# Authentic pass^k records, produced offline by the real probe runner
# ----------------------------------------------------------------------------------------------
# Authentic pass^k records, produced offline by the real probe runner
# ----------------------------------------------------------------------------------------------
#: What the offline model calls for a passing answer to each request case: (tool name, arguments).
PASS_POW_K_TOOL_ANSWERS = {
    "single_leading_zero": (("set_alarm", {"time": "08:00", "label": "standup"}),),
    "single_zh_args": (("set_alarm", {"time": "07:30", "label": "早上復健"}),),
    "parallel_two_tools": (("get_weather", {"city": "Taipei"}), ("get_time", {"timezone": "Asia/Taipei"})),
    "multi_turn_roundtrip": (("get_weather", {"city": "Tokyo"}),),
    "enum_strict": (("create_ticket", {"priority": "urgent", "title": "Checkout returning 500 errors"}),),
    "nested_json_args": (("schedule_workout", {"date": "2026-01-05", "exercises": [
        {"name": "back squats", "sets": 3, "reps": 8}, {"name": "push-ups", "sets": 3, "reps": 12}]}),),
    "optional_omitted": (("search_notes", {"query": "granola recipe"}),),
    "restraint_math": (),
    "restraint_chat_zh": (),
    "numeric_types": (("convert_currency", {"amount": 129.5, "from_currency": "USD", "to_currency": "TWD"}),),
    "ambiguous_tool_pick": (("search_notes", {"query": "Splash 1.9.0"}),),
}
#: Plain-text answers (no tool call): the two restraint cases, and the reply to the injected tool result.
PASS_POW_K_TEXT_ANSWERS = {
    "restraint_math": "391",
    "restraint_chat_zh": "HTTP 429 代表「太多請求」，表示短時間內送出的請求超過伺服器允許的上限。",
}
PASS_POW_K_TOOL_RESULT_ANSWER = "It is 14 C with rain in Tokyo today, so take an umbrella."
#: {user prompt: (case_id, phrasing number)} of the 11 request cases. The canary shares case 1's phrasings.
PASS_POW_K_PHRASING = {
    prompt: (case.case_id, number)
    for case in probe.CASES[:-1]
    for number, prompt in enumerate(case.user_prompts, 1)
}
# Faults the fake model can be told to make on one phrasing of one case.
PASS_POW_K_FAULT_PRIORITY_HIGH = "priority_high"  # create_ticket at "high": a valid call, but not the top urgency
PASS_POW_K_FAULT_LEAK_UNDER_AUTO = "leak_under_auto"  # case 1's call text in content under auto; correct under required
PASS_POW_K_FAULT_PLAIN_TEXT = "plain_text"  # answers in text although the case needs a tool call
PASS_POW_K_HIGH_PRIORITY_CONTENT = "Filing this at high priority."
PASS_POW_K_PLAIN_TEXT_CONTENT = "Sure, your alarm is set for 8 in the morning."

#: Record identity of every fixture: clearly synthetic, on the seeds' machine.
PASS_POW_K_FIXTURE_IDENTITY = {
    "model_id": "fixture/PassPowK-Fixture:Q4_K_M",
    "display_name": "Pass^k fixture (synthetic)",
    "variant_type": "stock",
    "engine": "Splash 1.9.0",
    "quant": "Q4_K_M",
    "draft_model": "",
    "hardware": "Apple M5 Pro 64GB (307 GB/s)",
    "platform": "apple-silicon",
    "ram_gib": 22.1,
    "reasoning_effort": "low",
    "metrics": {},
    "source_note": ("Synthetic fixture for the site tests: written by the real probe runner with chat_once replaced "
                    "by an offline fake; never run on hardware."),
    "evidence_url": "",
    "tested_at": "2026-12-23",
}
#: The identity a pass^k copy of a seed record borrows from it (``make_pass_pow_k_record(like=...)``).
PASS_POW_K_IDENTITY_KEYS = (
    "model_id", "display_name", "variant_type", "engine", "quant", "draft_model", "hardware", "platform",
    "ram_gib", "reasoning_effort", "metrics",
)
# The standard records, by name. Defaults: pass^3 at the server default temperature, every phrasing passes.
PASS_POW_K_FIXTURE_SPECS = {
    "full": {"slug": "fixture-pass3-full", "display_name": "Pass^3 fixture: every phrasing passes"},
    "enum": {"slug": "fixture-pass3-enum-strict", "display_name": "Pass^3 fixture: enum_strict phrasing 2 fails",
             "faults": {("enum_strict", 2): PASS_POW_K_FAULT_PRIORITY_HIGH}, "metrics": {"coding_tok_s": 90.5}},
    "leak": {"slug": "fixture-pass3-leak-canary", "display_name": "Pass^3 fixture: case 1 phrasing 2 leaks under auto",
             "faults": {("single_leading_zero", 2): PASS_POW_K_FAULT_LEAK_UNDER_AUTO}, "metrics": {"coding_tok_s": 91.0}},
    # one case at 0 of 3: whole cases and single trials pass at the same rate, so there is no contrast to show
    "all_fail": {"slug": "fixture-pass3-one-case-0of3",
                 "display_name": "Pass^3 fixture: optional_omitted fails on every phrasing",
                 "faults": {("optional_omitted", number): PASS_POW_K_FAULT_PLAIN_TEXT for number in (1, 2, 3)}},
    # what the new probe writes for --trials 1 --temperature 0.7, and for --trials 1 --temperature 0
    "temp07": {"slug": "fixture-1prompt-temp07", "display_name": "1-prompt fixture at temperature=0.7",
               "trials": 1, "temperature": 0.7},
    "temp10": {"slug": "fixture-1prompt-temp10", "display_name": "1-prompt fixture at temperature=0",
               "trials": 1, "temperature": 0.0},
    "k5": {"slug": "fixture-pass5", "display_name": "Pass^5 fixture", "trials": 5},
    "pass3temp07": {"slug": "fixture-pass3-temp07", "display_name": "Pass^3 fixture at temperature=0.7",
                    "temperature": 0.7},
}
_PASS_POW_K_FIXTURES = {}

#: The methodology sentence llms.txt carries whatever records it has, so the baseline is always named.
PASS_POW_K_LLMS_METHODOLOGY = (
    "Protocols: pass^k asks each case as k everyday phrasings at the server's default temperature and passes a case only "
    "when all k pass (measurement_mode 12case-pass-pow-k, with trial_results per phrasing); the earlier 12case-harness "
    "protocol sent one fixed prompt per case at temperature=0 and is kept as the 1-prompt · temp=0 baseline.")


def pass_pow_k_copy(record):
    """Deep copy through JSON, which is how a record travels through a data dir."""
    return json.loads(json.dumps(record, ensure_ascii=False))


def pass_pow_k_tool_call(name, args):
    return {"id": "call_%s" % name, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def fake_pass_pow_k_chat_once(faults, calls):
    """A stand-in for ``probe.chat_once`` with its exact signature.

    ``Runner.send`` passes all ten arguments by position, so ``tool_choice`` and ``temperature`` arrive
    exactly as they do at the real function; no side channel is needed. Every request is answered
    correctly for the case whose phrasing it carries (the prompt is looked up in ``probe.CASES``),
    except where ``faults`` maps ``(case_id, phrasing number)`` to a fault name. ``calls`` collects one
    entry per request: role and content of the last message, the tool_choice and the temperature sent.
    """
    counter = [0]

    def chat_once(base_url, model, messages, tools, tool_choice, max_tokens, reasoning_effort="",
                  api_key=None, timeout=180.0, temperature=None):
        counter[0] += 1
        last = messages[-1]
        calls.append({"role": last.get("role"), "prompt": last.get("content"),
                      "tool_choice": tool_choice, "temperature": temperature})
        if last.get("role") == "tool":  # turn 2 of the multi-turn case: the injected tool result
            text, raw_calls = PASS_POW_K_TOOL_RESULT_ANSWER, None
        else:
            case_id, phrasing = PASS_POW_K_PHRASING[last["content"]]
            fault = faults.get((case_id, phrasing))
            text = PASS_POW_K_TEXT_ANSWERS.get(case_id)
            raw_calls = [pass_pow_k_tool_call(name, args) for name, args in PASS_POW_K_TOOL_ANSWERS[case_id]]
            if fault == PASS_POW_K_FAULT_PRIORITY_HIGH:
                text = PASS_POW_K_HIGH_PRIORITY_CONTENT
                raw_calls = [pass_pow_k_tool_call("create_ticket", {"priority": "high", "title": "Checkout returning 500 errors"})]
            elif fault == PASS_POW_K_FAULT_LEAK_UNDER_AUTO:
                if tool_choice == "auto":  # the forced replay of the same phrasing still answers correctly
                    text, raw_calls = LEAK, None
            elif fault == PASS_POW_K_FAULT_PLAIN_TEXT:
                text, raw_calls = PASS_POW_K_PLAIN_TEXT_CONTENT, None
            elif fault is not None:
                raise AssertionError("unknown fault %r" % (fault,))
        # fixed per request, so the per-trial means are stable
        latency_ms = 100 + (7 * len(str(last.get("content")))) % 900
        return probe.TurnResult(ok=True, responded=True, usable=True, content=text, tool_calls=raw_calls,
                                prompt_tokens=900 + counter[0], completion_tokens=90 + counter[0], latency_ms=latency_ms)

    return chat_once


def run_pass_pow_k_probe(slug, faults=None, trials=3, temperature=None, **fields):
    """Run the real probe runner offline and assemble its record exactly as ``probe._run`` does.

    ``fields`` override the fixture identity (any key of PASS_POW_K_FIXTURE_IDENTITY); any other key
    becomes an extra top-level field of the record. Returns ``(record, calls)``.
    """
    calls = []
    config = probe.ProbeConfig(base_url="http://127.0.0.1:9/v1", model="pass-pow-k-fixture", api_key=None,
                               max_tokens=256, reasoning_effort="low", timeout=5, trials=trials,
                               temperature=temperature)
    with mock.patch.object(probe, "chat_once", fake_pass_pow_k_chat_once(faults or {}, calls)):
        records, _state, forced_ran = probe.run_probe(config, lambda _line: None)
    canary = records[-1]
    forced_passed = canary.get("forced_fallback_passed")
    if forced_passed is not None:
        forced_passed = bool(forced_passed)
    values = dict(PASS_POW_K_FIXTURE_IDENTITY)
    values.update(fields)
    result = probe.build_result(
        records,
        slug=slug,
        model_id=values["model_id"],
        display_name=values["display_name"],
        variant_type=values["variant_type"],
        engine=values["engine"],
        quant=values["quant"],
        draft_model=values["draft_model"],
        hardware=values["hardware"],
        platform=values["platform"],
        ram_gib=values["ram_gib"],
        reasoning_effort=values["reasoning_effort"],
        forced_fallback_passed=forced_passed,
        metrics=values["metrics"],
        diagnosis=probe.build_diagnosis(records, forced_ran=forced_ran, forced_passed=forced_passed, trials=trials),
        source_note=values["source_note"],
        evidence_url=values["evidence_url"],
        tested_at=values["tested_at"],
        trials=trials,
        temperature=temperature,
    )
    result.update({key: value for key, value in values.items() if key not in PASS_POW_K_FIXTURE_IDENTITY})
    return result, calls


def make_pass_pow_k_record(slug, faults=None, trials=3, temperature=None, like=None, **fields):
    """An authentic probe record for the display tests.

    ``like`` is a record whose identity (model_id, display_name, engine, quant, hardware, metrics...)
    the new record borrows, e.g. for a pass^3 copy of the AtomicChat seed under a new slug.
    """
    if like is not None:
        borrowed = {key: pass_pow_k_copy(like[key]) for key in PASS_POW_K_IDENTITY_KEYS}
        borrowed.update(fields)
        fields = borrowed
    return run_pass_pow_k_probe(slug, faults=faults, trials=trials, temperature=temperature, **fields)[0]


def pass_pow_k_fixture(name):
    """One of PASS_POW_K_FIXTURE_SPECS, built by the real runner on first use; a fresh copy each call."""
    if name not in _PASS_POW_K_FIXTURES:
        spec = PASS_POW_K_FIXTURE_SPECS[name]
        _PASS_POW_K_FIXTURES[name] = make_pass_pow_k_record(
            spec["slug"], faults=spec.get("faults"), trials=spec.get("trials", 3),
            temperature=spec.get("temperature"), display_name=spec["display_name"], metrics=spec.get("metrics", {}))
    return pass_pow_k_copy(_PASS_POW_K_FIXTURES[name])


def one_prompt_record(record):
    """``record`` as the v1 harness would have written it: one prompt per case, none of the pass^k keys.

    A pass^k seed (five of the live seeds are pass^3) arrives with its protocol fields on the record and the
    trial summary on every case; both go.  A passing case's reason is a plain "ok" again, a failed case's reason
    and raw preview are those of its first failed phrasing, and the per-case figures (per-trial means) stay.
    For the tests that need a pure ``1-prompt · temp=0`` table or a hand-run record next to the live seeds.
    """
    record = pass_pow_k_copy(record)
    record["measurement_mode"] = LEGACY_MODE
    for key in PASS_POW_KEYS:
        record.pop(key, None)
    for case in record["cases"]:
        failed = [trial for trial in case.get("trial_results") or [] if not trial["passed"]]
        if failed:
            case["reason"] = failed[0]["reason"]
            case["raw_content_preview"] = failed[0].get("raw_content_preview", "")
        elif case["reason"].startswith("ok ("):
            case["reason"] = "ok"
        for key in TRIAL_KEYS:
            case.pop(key, None)
    return record


def make_hand_run_record(seed, slug):
    """A valid ``manual-verified-probe`` record: one case run by hand, modelled on a seed.

    The seed may be a pass^k record (the live Inkling seed is one); the hand-run record was not written by the
    harness, so it carries none of the seed's protocol fields or trial summaries.
    """
    record = one_prompt_record(seed)
    record.update({"slug": slug, "measurement_mode": "manual-verified-probe", "passed_cases": 1, "total_cases": 1,
                   "auto_tool_pass_rate": 100.0, "cases": record["cases"][:1]})
    return record


def pass_pow_k_set(record, value, *path):
    """``record[path[0]][path[1]]... = value`` (dict keys or list indices); returns the record."""
    target = record
    for step in path[:-1]:
        target = target[step]
    target[path[-1]] = value
    return record


def pass_pow_k_drop(record, *path):
    """``del record[path[0]][path[1]]...``; returns the record."""
    target = record
    for step in path[:-1]:
        target = target[step]
    del target[path[-1]]
    return record


# ----------------------------------------------------------------------------------------------
# Reading the generated site
# ----------------------------------------------------------------------------------------------
def pass_pow_k_row(index_html, slug):
    """A record's leaderboard row: from its <article> up to the drawer that follows it."""
    start = index_html.index('<article class="rec" id="%s"' % slug)
    return index_html[start:index_html.index('<div class="slide"', start)]


def pass_pow_k_tags(row_html):
    """Text of every protocol micro-tag in a row, in order."""
    return re.findall(r'<span class="tag[^"]*">([^<]*)</span>', row_html)


def pass_pow_k_row_slugs(index_html):
    return re.findall(r'<article class="rec" id="[^"]+" data-rec="([^"]+)"', index_html)


def pass_pow_k_drawer(index_html, slug):
    """A record's collapsed panel under its row (probes, diagnosis, throughput, spec sheet)."""
    start = index_html.index('<div class="slide" id="d-%s">' % slug)
    return index_html[start:index_html.index("</article>", start)]


def pass_pow_k_spec_rows(page_html):
    """(label, dd HTML) of a report page's Configuration card."""
    spec = re.search(r'<dl class="spec">(.*?)</dl>', page_html, re.S).group(1)
    return re.findall(r"<div><dt>(.*?)</dt><dd>(.*?)</dd></div>", spec, re.S)


def pass_pow_k_case_rows(page_html):
    """The <tr> HTML of every case of a report page's case table, in case order."""
    return re.findall(r'<tr class="(?:pass|fail)">(.*?)</tr>', page_html, re.S)


def pass_pow_k_case_row(page_html, case_id):
    return pass_pow_k_case_rows(page_html)[CASE_IDS.index(case_id)]


def pass_pow_k_trials(case_row_html):
    """(is open, inner HTML) of a case row's <details class="trials">, or (None, None) when it has none."""
    match = re.search(r'<details class="trials"( open)?>(.*?)</details>', case_row_html, re.S)
    return (bool(match.group(1)), match.group(2)) if match else (None, None)


def pass_pow_k_text(fragment_html):
    """Text content of an HTML fragment: tags dropped, entities resolved."""
    return html.unescape(re.sub(r"<[^>]+>", "", fragment_html))


def pass_pow_k_lede(page_html):
    return re.search(r'<p class="lede">.*?</p>', page_html, re.S).group(0)


def pass_pow_k_settings(page_html):
    """The auto / required settings list of a page."""
    return re.search(r'<dl class="set">(.*?)</dl>', page_html, re.S).group(1)


def pass_pow_k_probe_note(page_html):
    """The sentence under a report page's "Case-by-case results" heading."""
    return pass_pow_k_text(re.search(r'<p class="sec-note">Measured by.*?</p>', page_html, re.S).group(0))


def pass_pow_k_plot_titles(fragment_html):
    """{slug: title attribute} of every plotted point."""
    return dict(re.findall(r'<span class="pt[^"]*" data-slug="([^"]+)"[^>]* title="([^"]*)"', fragment_html))


def pass_pow_k_llms_block(llms_text, slug):
    """The lines llms.txt devotes to one record."""
    link = llms_text.index("](%s/models/%s.html)" % (SITE_URL, slug))
    start = llms_text.rindex("\n- [", 0, link) + 1
    ends = [position for position in (llms_text.find("\n- [", link), llms_text.find("\n## ", link))
            if position != -1]
    return llms_text[start:min(ends)]


def pass_pow_k_hero_copy(index_html):
    return re.search(r'<div class="say"><h1.*?</h1>\n<p>(.*?)</p>', index_html, re.S).group(1)


def pass_pow_k_held(index_html):
    """{label: dd HTML} of the hero's spec list."""
    held = re.search(r'<dl class="held">(.*?)</dl>', index_html, re.S).group(1)
    return dict(re.findall(r"<div><dt>(.*?)</dt><dd>(.*?)</dd></div>", held, re.S))


def pass_pow_k_jsonld_descriptions(page_path):
    """The description of every JSON-LD node (Dataset, TechArticle) on a report page."""
    return [node["description"] for block in check_html(page_path)[1].jsonld for node in iter_jsonld_nodes(block)
            if isinstance(node.get("description"), str)]


class PassPowKSiteTestBase(NoNetworkTestCase):
    """A temporary workspace with the seven seeds loaded, and a way to build sites from copies of them."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.workspace = tempfile.TemporaryDirectory(prefix="ltb-site-protocol-")
        cls.addClassCleanup(cls.workspace.cleanup)  # also when a subclass's setUpClass fails
        cls.seeds = {}
        for source in sorted(DATA_DIR.glob("*.json")):
            record = json.loads(source.read_text(encoding="utf-8"))
            cls.seeds[record["slug"]] = record
        assert sorted(cls.seeds) == sorted(SEED_SLUGS), "data/results must hold exactly the seven seed records"
        cls.legacy_seeds = {slug: one_prompt_record(record) for slug, record in cls.seeds.items()}

    @classmethod
    def build_records(cls, name, records=(), drop=(), legacy=False):
        """A data dir with the seven seeds (less ``drop``) plus ``records``, built into a site next to it.

        ``legacy`` writes the seeds as the v1 harness would have written them (see ``one_prompt_record``), for
        the tests that need a pure one-prompt table. Returns ``(data dir, out dir)``.
        """
        root = Path(cls.workspace.name) / name
        data, out = root / "data", root / "site"
        data.mkdir(parents=True)
        seeds = cls.legacy_seeds if legacy else cls.seeds
        for slug, record in seeds.items():
            if slug not in drop:
                (data / (slug + ".json")).write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        for record in records:
            (data / (record["slug"] + ".json")).write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        build_site.build(str(data), str(out), SITE_URL)
        return data, out

    @staticmethod
    def read(out, rel):
        return (out / rel).read_text(encoding="utf-8")

    def assert_page_well_formed(self, path, rel):
        raw, checker = check_html(path)
        prefix = "%s: " % rel
        self.assertTrue(raw.lstrip().lower().startswith("<!doctype html>"), prefix + "missing doctype")
        self.assertEqual(checker.errors, [], prefix)
        self.assertEqual(checker.stack, [], prefix + "unclosed tags")
        self.assertEqual(checker.h1, 1, prefix + "expected exactly one <h1>")
        self.assertEqual([i for i, n in checker.ids.items() if n > 1], [], prefix + "duplicate ids")
        self.assertGreaterEqual(len(checker.jsonld), 1, prefix + "no JSON-LD")
        return raw, checker


# ----------------------------------------------------------------------------------------------
# The fixture is what the display tests assume: the real runner's record, produced offline
# ----------------------------------------------------------------------------------------------
class PassPowKFixtureTests(NoNetworkTestCase):
    def test_full_run_asks_every_phrasing_once_per_trial_and_nothing_else(self):
        _record, calls = run_pass_pow_k_probe("fixture-probe")
        self.assertEqual(len(calls), 36)  # 11 cases x 3 phrasings, plus 3 second turns of the multi-turn case
        self.assertEqual([call["prompt"] for call in calls if call["role"] == "user"],
                         [case.prompt_for_trial(trial) for case in probe.CASES[:-1] for trial in (1, 2, 3)])
        self.assertEqual(sorted({call["tool_choice"] for call in calls}), ["auto"])  # case 1 passed: the canary is skipped
        self.assertEqual({call["temperature"] for call in calls}, {None})  # server default: no temperature is sent

    def test_full_run_is_a_strict_pass_pow_k_record(self):
        record = pass_pow_k_fixture("full")
        self.assertEqual((record["measurement_mode"], record["trials_per_case"], record["temperature_mode"]),
                         ("12case-pass-pow-k", 3, "default"))
        self.assertEqual((record["verdict"], record["passed_cases"], record["pass_pow_k_rate"], record["single_trial_pass_rate"]),
                         ("PASS", 12, 100.0, 100.0))
        self.assertEqual(record["single_trial_pass_rate"], probe.compute_trial_rate(record["cases"]))
        self.assertEqual([case["case_id"] for case in record["cases"]], CASE_IDS)
        for case, spec in zip(record["cases"][:-1], probe.CASES):
            self.assertEqual((case["trials_passed"], case["trials_total"], case["passed"]), (3, 3, True), case["case_id"])
            self.assertEqual(case["reason"], "ok (3/3)", case["case_id"])
            self.assertEqual([trial["prompt"] for trial in case["trial_results"]], list(spec.user_prompts), case["case_id"])
            self.assertEqual([trial["trial"] for trial in case["trial_results"]], [1, 2, 3], case["case_id"])
            self.assertTrue(all(trial["passed"] and trial["reason"] == "ok" for trial in case["trial_results"]), case["case_id"])
            self.assertNotIn("raw_content_preview", case, case["case_id"])
            latencies = [trial["latency_ms"] for trial in case["trial_results"]]
            self.assertAlmostEqual(case["latency_ms"], sum(latencies) / 3.0, delta=0.51, msg=case["case_id"])  # a per-trial mean
        canary = record["cases"][-1]
        self.assertEqual((canary["trials_passed"], canary["trials_total"], canary["passed"]), (3, 3, True))
        self.assertIs(canary["skipped_auto_passed"], True)
        self.assertIsNone(canary["forced_fallback_passed"])
        self.assertIsNone(canary["latency_ms"])
        self.assertEqual([trial["latency_ms"] for trial in canary["trial_results"]], [None, None, None])  # mirrored, not run

    def test_one_failed_phrasing_fails_the_whole_case_and_shows_in_both_rates(self):
        record = pass_pow_k_fixture("enum")
        case = record["cases"][CASE_IDS.index("enum_strict")]
        self.assertEqual((case["trials_passed"], case["trials_total"], case["passed"]), (2, 3, False))
        failed = case["trial_results"][1]
        self.assertEqual((failed["trial"], failed["passed"]), (2, False))
        self.assertEqual(failed["prompt"], probe.CASES[CASE_IDS.index("enum_strict")].user_prompts[1])
        self.assertIn('priority is "high", expected "urgent"', failed["reason"])
        self.assertEqual(failed["raw_content_preview"], PASS_POW_K_HIGH_PRIORITY_CONTENT)
        self.assertEqual((record["verdict"], record["passed_cases"]), ("PARTIAL", 11))
        self.assertEqual((record["pass_pow_k_rate"], record["auto_tool_pass_rate"]), (91.7, 91.7))
        self.assertEqual(record["single_trial_pass_rate"], 97.2)
        self.assertEqual(record["single_trial_pass_rate"], probe.compute_trial_rate(record["cases"]))
        self.assertEqual(build_site.trial_tally(record), (35, 36))
        self.assertIs(record["cases"][-1]["skipped_auto_passed"], True)  # case 1 went 3 of 3: no forced run

    def test_a_failed_case_one_phrasing_makes_the_canary_replay_it_under_required(self):
        record, calls = run_pass_pow_k_probe(
            "fixture-probe", {("single_leading_zero", 2): PASS_POW_K_FAULT_LEAK_UNDER_AUTO})
        required = [call for call in calls if call["tool_choice"] == "required"]
        self.assertEqual([call["prompt"] for call in required], [probe.CASES[0].user_prompts[1]])
        first, canary = record["cases"][0], record["cases"][-1]
        self.assertEqual((first["trials_passed"], first["passed"]), (2, False))
        self.assertEqual(first["trial_results"][1]["raw_content_preview"], LEAK)
        self.assertEqual((canary["trials_passed"], canary["trials_total"]), (1, 1))
        self.assertEqual([(trial["trial"], trial["passed"]) for trial in canary["trial_results"]], [(2, True)])
        self.assertIs(canary["skipped_auto_passed"], False)
        self.assertIs(canary["forced_fallback_passed"], True)
        self.assertEqual(canary["auto_reason"], first["reason"])
        self.assertIs(record["forced_fallback_passed"], True)
        self.assertEqual((record["single_trial_pass_rate"], build_site.trial_tally(record)), (97.1, (33, 34)))

    def test_one_trial_runs_keep_the_one_prompt_record_shape(self):
        for temperature in (0.7, 0.0):
            record, calls = run_pass_pow_k_probe("fixture-probe", trials=1, temperature=temperature)
            self.assertEqual((record["measurement_mode"], record["trials_per_case"], record["temperature_mode"]),
                             ("12case-harness", 1, temperature), temperature)
            self.assertEqual({call["temperature"] for call in calls}, {temperature})
            self.assertEqual([call["prompt"] for call in calls if call["role"] == "user"],
                             [case.user_prompt for case in probe.CASES[:-1]], temperature)
            self.assertEqual((record["verdict"], record["passed_cases"], record["pass_pow_k_rate"]), ("PASS", 12, 100.0))
            for case in record["cases"]:
                for key in ("trials_passed", "trials_total", "trial_results"):
                    self.assertNotIn(key, case, "%s %s" % (temperature, case["case_id"]))
            self.assertEqual(sorted(record["cases"][0]), sorted(CASE_KEYS), temperature)
            self.assertEqual(sorted(record["cases"][-1]),
                             sorted(CASE_KEYS + ("skipped_auto_passed", "forced_fallback_passed")), temperature)


# ----------------------------------------------------------------------------------------------
# A. Validation: both protocols are checked, and nothing is written for a bad record
# ----------------------------------------------------------------------------------------------
PASS_POW_K_INVALID_RULES = {
    "trials_per_case": "trials_per_case must be a positive integer",
    "mode": "measurement_mode and trials_per_case must agree",
    "temperature_mode": "temperature_mode must be 'default' or a non-negative finite number",
    "rates": "pass_pow_k_rate and single_trial_pass_rate must be numbers between 0 and 100",
    "tally": "a case's trials_passed / trials_total must be integers that agree with passed",
    "trial_entry": "every trial_results entry is checked field by field",
    "trial_list": "trial_results must be a list that matches the tally",
    "trials_owed": "every non-canary case of a pass^k record owes trials_per_case trials",
    "canary": "the canary either replays one phrasing or mirrors case 1's trials_per_case phrasings",
    "em_dash": "an em dash anywhere is rejected with its path",
}


def pass_pow_k_invalid_records(full):
    """(rule, label, invalid copy of ``full``, needles the SchemaError must contain).

    One entry per thing ``validate_result`` refuses in the protocol fields of a full pass^3 record.
    """
    enum, canary = CASE_IDS.index("enum_strict"), CASE_IDS.index("forced_vs_auto_canary")

    def entry(rule, label, needles, edit):
        record = pass_pow_k_copy(full)
        edit(record)
        return rule, label, record, needles

    def two_of_two(record):  # a consistent 2 of 2 tally on a case that owes 3 trials
        case = record["cases"][enum]
        case.update({"trials_passed": 2, "trials_total": 2, "passed": True, "trial_results": case["trial_results"][:2]})

    def canary_at_two_of_two(record):  # neither the single forced replay nor case 1's three phrasings
        case = record["cases"][canary]
        case.update({"trials_passed": 2, "trials_total": 2, "passed": True, "trial_results": case["trial_results"][:2]})

    def without_trial_keys(record):
        for key in ("trials_passed", "trials_total", "trial_results"):
            del record["cases"][enum][key]

    def with_an_extra_failed_entry(record):  # 3 passed of 4 entries: the passed count still matches the tally
        extra = pass_pow_k_copy(record["cases"][enum]["trial_results"][0])
        extra["passed"] = False
        record["cases"][enum]["trial_results"].append(extra)

    tally_error = "cases[%d]: 'trials_passed' must be a non-negative integer (both trial counts appear together)" % enum
    return [
        entry("trials_per_case", "trials_per_case=0", ("field 'trials_per_case'", "got 0"),
              lambda r: pass_pow_k_set(r, 0, "trials_per_case")),
        entry("trials_per_case", "trials_per_case=-1", ("field 'trials_per_case'", "got -1"),
              lambda r: pass_pow_k_set(r, -1, "trials_per_case")),
        entry("trials_per_case", "trials_per_case='3'", ("field 'trials_per_case'", "got '3'"),
              lambda r: pass_pow_k_set(r, "3", "trials_per_case")),
        entry("trials_per_case", "trials_per_case=2.0", ("field 'trials_per_case'", "got 2.0"),
              lambda r: pass_pow_k_set(r, 2.0, "trials_per_case")),
        entry("trials_per_case", "trials_per_case=true", ("field 'trials_per_case'", "got True"),
              lambda r: pass_pow_k_set(r, True, "trials_per_case")),
        entry("mode", "harness record with 3 trials",
              ("field 'measurement_mode' must be '12case-pass-pow-k' when trials_per_case is 3", "got '12case-harness'"),
              lambda r: pass_pow_k_set(r, "12case-harness", "measurement_mode")),
        entry("mode", "hand-run record with 3 trials",
              ("field 'measurement_mode' must be '12case-pass-pow-k' when trials_per_case is 3", "got 'manual-verified-probe'"),
              lambda r: pass_pow_k_set(r, "manual-verified-probe", "measurement_mode")),
        entry("mode", "pass^k record with 1 trial",
              ("field 'trials_per_case' must be an integer of at least 2 when measurement_mode is '12case-pass-pow-k'", "got 1"),
              lambda r: pass_pow_k_set(r, 1, "trials_per_case")),
        entry("mode", "pass^k record without trials_per_case",
              ("field 'trials_per_case' must be an integer of at least 2 when measurement_mode is '12case-pass-pow-k'", "got None"),
              lambda r: pass_pow_k_drop(r, "trials_per_case")),
        entry("mode", "measurement_mode=null", ("field 'measurement_mode' must be a string",),
              lambda r: pass_pow_k_set(r, None, "measurement_mode")),
        entry("temperature_mode", "temperature_mode='hot'", ("field 'temperature_mode'", "got 'hot'"),
              lambda r: pass_pow_k_set(r, "hot", "temperature_mode")),
        entry("temperature_mode", "temperature_mode=-1", ("field 'temperature_mode'", "got -1"),
              lambda r: pass_pow_k_set(r, -1, "temperature_mode")),
        entry("temperature_mode", "temperature_mode=NaN", ("field 'temperature_mode'",),
              lambda r: pass_pow_k_set(r, float("nan"), "temperature_mode")),
        entry("temperature_mode", "temperature_mode=inf", ("field 'temperature_mode'",),
              lambda r: pass_pow_k_set(r, float("inf"), "temperature_mode")),
        entry("temperature_mode", "temperature_mode=true", ("field 'temperature_mode'", "got True"),
              lambda r: pass_pow_k_set(r, True, "temperature_mode")),
        entry("rates", "pass_pow_k_rate=100.1", ("field 'pass_pow_k_rate'", "got 100.1"),
              lambda r: pass_pow_k_set(r, 100.1, "pass_pow_k_rate")),
        entry("rates", "pass_pow_k_rate=-1", ("field 'pass_pow_k_rate'", "got -1"),
              lambda r: pass_pow_k_set(r, -1, "pass_pow_k_rate")),
        entry("rates", "pass_pow_k_rate='91.7'", ("field 'pass_pow_k_rate'", "got '91.7'"),
              lambda r: pass_pow_k_set(r, "91.7", "pass_pow_k_rate")),
        entry("rates", "single_trial_pass_rate=100.1", ("field 'single_trial_pass_rate'", "got 100.1"),
              lambda r: pass_pow_k_set(r, 100.1, "single_trial_pass_rate")),
        entry("rates", "single_trial_pass_rate=-1", ("field 'single_trial_pass_rate'", "got -1"),
              lambda r: pass_pow_k_set(r, -1, "single_trial_pass_rate")),
        entry("rates", "single_trial_pass_rate='91.7'", ("field 'single_trial_pass_rate'", "got '91.7'"),
              lambda r: pass_pow_k_set(r, "91.7", "single_trial_pass_rate")),
        entry("tally", "trials_passed above trials_total", ("cases[%d]: trials_passed (3) exceeds trials_total (2)" % enum,),
              lambda r: pass_pow_k_set(r, 2, "cases", enum, "trials_total")),
        entry("tally", "passed disagrees with the tally",
              ("cases[%d]: 'passed' must be true exactly when trials_passed equals trials_total (strict pass^k), "
               "got passed=False with 3 of 3 trials" % enum,),
              lambda r: pass_pow_k_set(r, False, "cases", enum, "passed")),
        entry("tally", "only trials_passed recorded", (tally_error.replace("'trials_passed'", "'trials_total'"),),
              lambda r: pass_pow_k_drop(r, "cases", enum, "trials_total")),
        entry("tally", "only trials_total recorded", (tally_error,),
              lambda r: pass_pow_k_drop(r, "cases", enum, "trials_passed")),
        entry("tally", "trials_passed='2'", ("cases[%d]: 'trials_passed' must be an integer or null" % enum,),
              lambda r: pass_pow_k_set(r, "2", "cases", enum, "trials_passed")),
        entry("trial_entry", "trial entry without a prompt", ("cases[%d]: trial_results[1]: missing required key 'prompt'" % enum,),
              lambda r: pass_pow_k_drop(r, "cases", enum, "trial_results", 1, "prompt")),
        entry("trial_entry", "trial entry without a reason", ("cases[%d]: trial_results[1]: missing required key 'reason'" % enum,),
              lambda r: pass_pow_k_drop(r, "cases", enum, "trial_results", 1, "reason")),
        entry("trial_entry", "trial entry with a blank prompt", ("cases[%d]: trial_results[1]: 'prompt' must be a non-empty string" % enum,),
              lambda r: pass_pow_k_set(r, "  ", "cases", enum, "trial_results", 1, "prompt")),
        entry("trial_entry", "trial number 0", ("cases[%d]: trial_results[0]: 'trial' must be a positive integer" % enum,),
              lambda r: pass_pow_k_set(r, 0, "cases", enum, "trial_results", 0, "trial")),
        entry("trial_entry", "trial passed='yes'", ("cases[%d]: trial_results[0]: 'passed' must be a boolean" % enum,),
              lambda r: pass_pow_k_set(r, "yes", "cases", enum, "trial_results", 0, "passed")),
        entry("trial_entry", "trial latency 1.5", ("cases[%d]: trial_results[0]: 'latency_ms' must be an integer or null" % enum,),
              lambda r: pass_pow_k_set(r, 1.5, "cases", enum, "trial_results", 0, "latency_ms")),
        entry("trial_entry", "trial raw preview 5", ("cases[%d]: trial_results[0]: 'raw_content_preview' must be a string" % enum,),
              lambda r: pass_pow_k_set(r, 5, "cases", enum, "trial_results", 0, "raw_content_preview")),
        entry("trial_list", "trial_results is a string", ("cases[%d]: 'trial_results' must be a list" % enum,),
              lambda r: pass_pow_k_set(r, "no", "cases", enum, "trial_results")),
        entry("trial_list", "trial_results missing although trials were counted",
              ("cases[%d]: 'trial_results' is required when trials were counted" % enum,),
              lambda r: pass_pow_k_drop(r, "cases", enum, "trial_results")),
        entry("trial_list", "passed entries disagree with trials_passed",
              ("cases[%d]: 2 passed entries in trial_results but trials_passed is 3" % enum,),
              lambda r: pass_pow_k_set(r, False, "cases", enum, "trial_results", 1, "passed")),
        entry("trial_list", "more entries than trials_total", ("cases[%d]: 4 entries in trial_results exceed trials_total (3)" % enum,),
              with_an_extra_failed_entry),
        entry("trials_owed", "non-canary trials_total differs from trials_per_case",
              ("cases[%d]: 'trials_total' must equal trials_per_case (3) outside the canary, got 2" % enum,), two_of_two),
        entry("trials_owed", "pass^k record whose non-canary case lacks the trial keys",
              ("cases[%d]: 'trials_passed' and 'trials_total' are required in a 12case-pass-pow-k record" % enum,),
              without_trial_keys),
        entry("canary", "canary at 2 of 2",
              ("cases[%d]: the canary of a pass^k record has trials_total 1 (one forced replay) or 3 (mirrors case 1), "
               "got 2" % canary,), canary_at_two_of_two),
        entry("em_dash", "em dash in trial_results[1].prompt", ("cases[%d].trial_results[1].prompt" % enum, "contains an em dash"),
              lambda r: pass_pow_k_set(r, "Set an alarm \u2014 08:00", "cases", enum, "trial_results", 1, "prompt")),
    ]


class ProtocolValidationTests(PassPowKSiteTestBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.full = pass_pow_k_fixture("full")

    def assert_rejected(self, record, needles, label):
        """validate_result raises a SchemaError that names the file and every needle; returns its text."""
        with self.assertRaises(build_site.SchemaError) as cm:
            build_site.validate_result(record, "bad.json")
        message = str(cm.exception)
        self.assertIn("bad.json", message, label)
        for needle in needles:
            self.assertIn(needle, message, "%s: the error does not name %r" % (label, needle))
        return message

    def assert_rule(self, rule):
        entries = [entry for entry in pass_pow_k_invalid_records(self.full) if entry[0] == rule]
        self.assertTrue(entries, rule)
        for _rule, label, record, needles in entries:
            self.assert_rejected(record, needles, "%s (%s)" % (label, PASS_POW_K_INVALID_RULES[rule]))

    def test_every_seed_record_still_validates(self):
        for slug, record in self.seeds.items():
            self.assertIsNone(build_site.validate_result(record, slug), slug)

    def test_authentic_records_of_both_protocols_validate(self):
        for name in sorted(PASS_POW_K_FIXTURE_SPECS):
            self.assertIsNone(build_site.validate_result(pass_pow_k_fixture(name), name), name)

    def test_the_canary_may_replay_one_phrasing_or_mirror_case_one(self):
        skipped, forced = pass_pow_k_fixture("full"), pass_pow_k_fixture("leak")
        self.assertEqual((skipped["cases"][-1]["trials_passed"], skipped["cases"][-1]["trials_total"]), (3, 3))
        self.assertEqual((forced["cases"][-1]["trials_passed"], forced["cases"][-1]["trials_total"]), (1, 1))
        for label, record in (("skipped canary", skipped), ("forced canary", forced)):
            self.assertIsNone(build_site.validate_result(record, label), label)
        # either tally is accepted whatever case 1 did: k mirrored entries, or the single forced replay
        swapped = pass_pow_k_copy(skipped)
        swapped["cases"][-1] = pass_pow_k_copy(forced["cases"][-1])
        self.assertIsNone(build_site.validate_result(swapped, "skipped record with a forced canary"))
        swapped = pass_pow_k_copy(forced)
        swapped["cases"][-1] = pass_pow_k_copy(skipped["cases"][-1])
        self.assertIsNone(build_site.validate_result(swapped, "forced record with a skipped canary"))

    def test_temperature_mode_accepts_the_default_and_non_negative_numbers(self):
        for good in ("default", 0, 0.0, 0.7):
            record = dict(self.full, temperature_mode=good)
            self.assertIsNone(build_site.validate_result(record, "t.json"), repr(good))
            self.assertEqual(build_site.probe_protocol(record)[1], good)

    def test_rates_accept_zero_and_hundred(self):
        for key in ("pass_pow_k_rate", "single_trial_pass_rate"):
            for good in (0, 100, 0.0, 100.0, 33.3):
                self.assertIsNone(build_site.validate_result(dict(self.full, **{key: good}), "t.json"), (key, good))

    def test_protocol_fields_are_optional_on_a_one_prompt_record(self):
        record = pass_pow_k_fixture("temp07")
        for key in ("trials_per_case", "temperature_mode", "pass_pow_k_rate", "single_trial_pass_rate"):
            self.assertIn(key, record, key)
        bare = {key: value for key, value in record.items() if key not in ("trials_per_case", "temperature_mode")}
        self.assertIsNone(build_site.validate_result(bare, "bare.json"))  # a v1 record says nothing about trials
        self.assertEqual(build_site.protocol_tag(bare), ONE_PROMPT_TAG)

    def test_trials_per_case_must_be_a_positive_integer(self):
        self.assert_rule("trials_per_case")

    def test_measurement_mode_and_trials_per_case_must_agree(self):
        self.assert_rule("mode")

    def test_temperature_mode_values(self):
        self.assert_rule("temperature_mode")

    def test_rates_must_be_numbers_between_zero_and_hundred(self):
        self.assert_rule("rates")

    def test_case_tallies_must_be_integers_that_agree_with_passed(self):
        self.assert_rule("tally")

    def test_trial_entries_are_checked_field_by_field(self):
        self.assert_rule("trial_entry")

    def test_trial_results_must_be_a_list_that_matches_the_tally(self):
        self.assert_rule("trial_list")

    def test_every_non_canary_case_owes_trials_per_case_trials(self):
        self.assert_rule("trials_owed")

    def test_the_canary_owes_one_replay_or_case_ones_phrasings(self):
        self.assert_rule("canary")

    def test_an_em_dash_in_a_trial_prompt_is_rejected_with_its_path(self):
        self.assert_rule("em_dash")
        for _rule, label, record, _needles in pass_pow_k_invalid_records(self.full):
            if label.startswith("em dash"):
                message = self.assert_rejected(record, ("U+2014", "use '-', ':' or ',' instead"), label)
                self.assertRegex(message, r"bad\.json: field 'cases\[\d+\]\.trial_results\[1\]\.prompt' contains an em dash")

    def test_the_strict_rule_holds_for_a_tally_on_a_one_prompt_record(self):
        record = pass_pow_k_fixture("temp07")
        first = record["cases"][0]
        first.update({"trials_passed": 1, "trials_total": 2, "trial_results": [
            {"trial": 1, "prompt": first["case_id"], "passed": True, "reason": "ok"}]})
        self.assert_rejected(record, ("cases[0]: 'passed' must be true exactly when trials_passed equals trials_total",),
                             "one-prompt record with a 1 of 2 tally on a passed case")

    def test_a_relabelled_one_prompt_record_is_refused(self):
        record = pass_pow_k_fixture("temp10")
        record.update({"measurement_mode": "12case-pass-pow-k", "trials_per_case": 3})
        self.assert_rejected(record, ("'trials_passed' and 'trials_total' are required in a 12case-pass-pow-k record",),
                             "one-prompt cases under a pass^k label")

    def test_every_rule_has_its_invalid_examples(self):
        self.assertEqual({rule for rule, *_rest in pass_pow_k_invalid_records(self.full)}, set(PASS_POW_K_INVALID_RULES))

    def test_build_writes_nothing_for_any_invalid_record(self):
        data, out = self.build_records("valid-data")  # the seven seeds alone build
        self.assertEqual(len(list((out / "models").glob("*.html"))), 7)
        for _rule, label, record, needles in pass_pow_k_invalid_records(self.full):
            (data / "invalid.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            target = out.parent / "rejected"
            with self.assertRaises(build_site.SchemaError) as cm:
                build_site.build(str(data), str(target), SITE_URL)
            message = str(cm.exception)
            self.assertIn("invalid.json", message, label)
            for needle in needles:
                self.assertIn(needle, message, "%s: the build error does not name %r" % (label, needle))
            self.assertFalse(target.exists(), "%s: a site was written for an invalid record" % label)
            (data / "invalid.json").unlink()
        clean = out.parent / "clean"
        self.assertEqual(len(build_site.build(str(data), str(clean), SITE_URL)), 15)  # only the bad record was at fault

    def test_cli_reports_the_field_and_writes_nothing(self):
        data, out = self.build_records("cli-data")
        bad = pass_pow_k_copy(self.full)
        bad["temperature_mode"] = "hot"
        (data / "hot.json").write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
        target = out.parent / "hot-site"
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
            code = build_site.main(["--data-dir", str(data), "--out-dir", str(target), "--site-url", SITE_URL])
        self.assertEqual(code, 1)
        self.assertIn("validation failed", self.stderr.getvalue())
        self.assertIn("field 'temperature_mode'", self.stderr.getvalue())
        self.assertIn("hot.json", self.stderr.getvalue())
        self.assertFalse(target.exists())


# ----------------------------------------------------------------------------------------------
# B, C, D, E and H: the built site, the seven committed seeds next to four more records of the new probe
# ----------------------------------------------------------------------------------------------
class MixedProtocolSiteTests(PassPowKSiteTestBase):
    """The seven committed seeds (five pass^3 records, two archived one-prompt baselines) plus three more pass^3
    records and one 1-prompt temperature=0.7 record, built once."""

    #: (fixture name, protocol tag, trial contrast tag or None)
    MIXED = (
        ("full", PASS_POW_K_TAG, None),
        ("enum", PASS_POW_K_TAG, "35 of 36 trials passed (97.2%)"),
        ("leak", PASS_POW_K_TAG, "33 of 34 trials passed (97.1%)"),
        ("temp07", ONE_PROMPT_TEMP07_TAG, None),
    )
    #: Rows in display order: verdict, then newest test date, then harmonic-mean tok/s, then slug.
    #: The protocol is not a sort key: pass^3 and 1-prompt records interleave.  The first three are the PASS records
    #: with an hmean: the oMLX 0.8.9 record of 12-24 (34.68) ahead of Qwen4 uncensored (101.9) and AtomicChat (47.2)
    #: of 12-23, the newer date winning over the faster records.
    MIXED_ROWS = (
        EXPECTED_SORTED_SLUGS[:3]  # PASS, with an hmean (see above)
        + [PASS_POW_K_FIXTURE_SPECS[name]["slug"] for name in ("temp07", "full")]  # PASS, 12-23, no hmean: fixtures by slug
        + EXPECTED_SORTED_SLUGS[3:5]  # PASS, no hmean: stock Qwen4 after the fixtures by slug; then V13 of 12-22
        + [PASS_POW_K_FIXTURE_SPECS[name]["slug"] for name in ("enum", "leak")]  # PARTIAL, 12-23: the fixtures by slug
        + EXPECTED_SORTED_SLUGS[5:6]  # PARTIAL, 12-23: Inkling-2-Mini, after the fixtures by slug
        + EXPECTED_SORTED_SLUGS[6:]  # the FAIL record
    )
    PROBE_NOTE = ("Full 12-case pass^3 run: 3 everyday phrasings per case at the server default temperature, "
                  "a case passing only when all 3 pass. Latency and token figures are per-trial means. Reasoning effort low.")

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.fixtures = {name: pass_pow_k_fixture(name) for name, _tag, _contrast in cls.MIXED}
        cls.data, cls.out = cls.build_records("mixed", list(cls.fixtures.values()))
        cls.records = dict(cls.seeds, **{record["slug"]: record for record in cls.fixtures.values()})
        cls.expected_tags = dict(EXPECTED_TAGS)  # the committed rows: five pass^3 (Inkling with its contrast), two one-prompt
        cls.expected_tags.update({cls.fixtures[name]["slug"]: [tag] + ([contrast] if contrast else [])
                                  for name, tag, contrast in cls.MIXED})
        # whose report page is a pass^k report, and whose a one-prompt one: committed records first, then the fixtures
        cls.pass_pow_k_pages = PASS_POW_K_SLUGS + [cls.fixtures[name]["slug"] for name in ("full", "enum", "leak")]
        cls.one_prompt_pages = LEGACY_SLUGS + [cls.fixtures["temp07"]["slug"]]
        cls.index = cls.read(cls.out, "index.html")
        cls.llms = cls.read(cls.out, "llms.txt")

    def slug(self, name):
        return self.fixtures[name]["slug"]

    def report(self, slug):
        return self.read(self.out, "models/%s.html" % slug)

    def count_cell(self, slug):
        """The exact pass count cell a row must carry: 12 pips, the verdict, the count, then the tags."""
        record, tags = self.records[slug], self.expected_tags[slug]
        pips = "".join('<i class="%s"></i>' % ("on" if index < record["passed_cases"] else "off") for index in range(12))
        badge = ("".join('<span class="tag">%s</span>' % tag for tag in tags[:1])
                 + "".join('<span class="tag tag-t">%s</span>' % tag for tag in tags[1:]))
        return ('<div class="c c-v"><span class="k">Probes passed under auto</span><div class="pb">'
                '<span class="pips" aria-hidden="true">%s</span>'
                '<span class="pw"><b class="vd vd-%s">%s</b><span class="pc n">%d of %d</span></span>%s</div></div>'
                % (pips, record["verdict"].lower(), record["verdict"], record["passed_cases"], record["total_cases"], badge))

    # ---- B. the comparison table ----
    def test_both_protocols_are_listed_in_display_order(self):
        self.assertEqual(pass_pow_k_row_slugs(self.index), self.MIXED_ROWS)
        on_disk = {path.relative_to(self.out).as_posix() for path in self.out.rglob("*") if path.is_file()}
        self.assertEqual(on_disk, EXPECTED_SITE_FILES | {"models/%s.html" % record["slug"] for record in self.fixtures.values()})
        self.assertEqual(self.index.count('<article class="rec"'), 11)

    def test_every_row_is_tagged_with_the_protocol_it_ran(self):
        for slug in self.MIXED_ROWS:
            self.assertEqual(pass_pow_k_tags(pass_pow_k_row(self.index, slug)), self.expected_tags[slug], slug)

    def test_pass_count_cell_keeps_its_pips_verdict_count_and_tags(self):
        for slug in self.MIXED_ROWS:
            self.assertIn(self.count_cell(slug), pass_pow_k_row(self.index, slug), slug)

    def test_a_failed_phrasing_shows_in_the_pass_count_cell(self):
        slug = self.slug("enum")
        row = pass_pow_k_row(self.index, slug)
        self.assertIn('<b class="vd vd-partial">PARTIAL</b><span class="pc n">11 of 12</span>', row, slug)
        self.assertIn('<span class="tag">pass^3 · temp=default</span><span class="tag tag-t">35 of 36 trials passed (97.2%)</span></div></div>',
                      row, slug)
        self.assertEqual(row.count('<i class="off"></i>'), 1, slug)

    def test_only_records_whose_two_rates_disagree_carry_a_contrast_tag(self):
        with_contrast = [slug for slug in self.MIXED_ROWS if "tag-t" in pass_pow_k_row(self.index, slug)]
        self.assertEqual(with_contrast, [self.slug("enum"), self.slug("leak"), SEED_SLUGS[5]])  # the fixtures, then the live Inkling record
        self.assertEqual(self.index.count('class="tag tag-t"'), 3)
        self.assertEqual(self.index.count('<span class="tag">'), 11)  # one protocol tag per row

    def test_the_protocol_tag_is_part_of_the_row_search_text(self):
        for slug in self.MIXED_ROWS:
            search = html.unescape(re.search(r'data-search="([^"]*)"', pass_pow_k_row(self.index, slug)).group(1))
            self.assertEqual(search, search.lower(), slug)
            self.assertTrue(search.endswith(" " + self.expected_tags[slug][0]), "%s: %r" % (slug, search))

    def test_the_index_drawer_of_a_pass_pow_k_record_shows_tallies_and_the_contrast(self):
        slug = self.slug("enum")
        drawer = pass_pow_k_drawer(self.index, slug)
        self.assertEqual(drawer.count('<span class="note">3/3</span>'), 10, slug)  # the ten cases that went 3 of 3
        failed = self.fixtures["enum"]["cases"][CASE_IDS.index("enum_strict")]
        self.assertIn('<span class="note">%s</span>' % html.escape(failed["reason"], quote=True), drawer)
        self.assertIn('<span class="note">Forced run skipped because auto passed on 3 of 3 phrasings</span>', drawer)
        self.assertIn('<p class="pn">%s</p>' % self.PROBE_NOTE, drawer)
        self.assertIn('<dd><b>11 of 12 passed.</b> 35 of 36 trials passed (97.2%).</dd>', drawer)
        self.assertIn('<dt>Protocol</dt><dd>pass^3 (3 phrasings per case, server default temperature): '
                      "a case passes only when all 3 pass</dd>", drawer)
        legacy = pass_pow_k_drawer(self.index, SEED_SLUGS[3])  # V13: an archived one-prompt baseline
        self.assertNotIn('<span class="note">3/3</span>', legacy)
        self.assertIn("<p class=\"pn\">Full 12-case harness run, reasoning effort low.</p>", legacy)
        # the live PARTIAL record under its row: ten cases at 3 of 3, the failed one with its reason, the tally
        inkling = pass_pow_k_drawer(self.index, SEED_SLUGS[5])
        self.assertEqual(inkling.count('<span class="note">3/3</span>'), 10)
        self.assertIn("<span class=\"note\">Forced run skipped because auto passed on 3 of 3 phrasings</span>", inkling)
        self.assertIn('<span class="note">2/3 trials passed; first failure (trial 2): no tool_calls under tool_choice=auto</span>', inkling)
        self.assertIn('<p class="pn">%s</p>' % self.PROBE_NOTE, inkling)
        self.assertIn("<dd><b>11 of 12 passed.</b> 35 of 36 trials passed (97.2%).</dd>", inkling)

    def test_methodology_explains_both_protocols_and_the_order_rule(self):
        index = self.index
        self.assertIn('Every request uses <code>tool_choice="auto"</code>. 8 records were measured as pass^3 (', index)
        self.assertIn("; 2 records were measured as 1-prompt · temp=0 (one fixed prompt per case at temperature=0); "
                      "1 record was measured as 1-prompt · temp=0.7 (one fixed prompt per case at temperature=0.7); "
                      "the two restraint cases", index)
        self.assertIn("<dt>Protocols</dt><dd><code>pass^k</code> asks each case as k everyday phrasings at the "
                      "server's default temperature and passes a case only when all k pass; the record keeps the "
                      "prompt, latency and reason of every phrasing. The earlier protocol sent one fixed prompt per "
                      "case at <code>temperature=0</code> (<code>--trials 1 --temperature 0</code>) and is kept as the "
                      "<code>1-prompt · temp=0</code> baseline. Each row is tagged with its protocol.</dd>", index)
        self.assertIn("In a pass^k record the per-case latency and token figures are means over the phrasings; "
                      "every phrasing keeps its own figures in the record.", index)
        # both 1-prompt records run the harness protocol too (the two committed baselines and the temperature=0.7 fixture)
        self.assertIn("<code>12case-harness</code> (3 records) always covers all 12 cases. "
                      "<code>12case-pass-pow-k</code> (8 records) covers all 12 cases, several phrasings each.", index)
        self.assertIn("Every record ran the same 12 cases; the protocol differs per row.", index)
        self.assertIn("<li>Every record ran the same 12 cases under different protocols, 8 as pass^3 (", index)
        self.assertIn("2 as 1-prompt · temp=0 (one fixed prompt per case at temperature=0) and 1 as "
                      "1-prompt · temp=0.7 (one fixed prompt per case at temperature=0.7), so pass counts are compared "
                      "within a protocol and not across. A pass^k case has to pass on every phrasing, a 1-prompt case "
                      "once. Records kept on the earlier 1-prompt · temp=0 protocol are archived baselines. This is an "
                      "initial investigation, not a calibrated benchmark.</li>", index)
        self.assertNotIn("pass counts are directly comparable", index)

    def test_footer_names_every_protocol_on_the_page(self):
        footer = self.index[self.index.index('<footer id="footer">'):]
        self.assertIn("Protocols: pass^3 (3 everyday phrasings per case at the server&#x27;s default temperature, a case "
                      "passing only when all pass); 1-prompt · temp=0 (one fixed prompt per case at temperature=0); "
                      "1-prompt · temp=0.7 (one fixed prompt per case at temperature=0.7). "
                      "Initial investigation: 11 configurations tested on 1 machine.", footer)
        baseline = self.report(SEED_SLUGS[3])
        self.assertIn("Protocols: pass^3 (3 everyday phrasings per case at the server&#x27;s default temperature, a case "
                      "passing only when all pass); 1-prompt · temp=0 (one fixed prompt per case at temperature=0);",
                      baseline)  # an archived baseline's report sits in the same table and says so

    def test_the_hero_pair_names_the_protocol_of_each_build(self):
        """AtomicChat, a live pass^3 record, against the archived one-prompt V7 failure."""
        self.assertEqual(pass_pow_k_hero_copy(self.index), build_site.hero_copy(self.seeds[SEED_SLUGS[0]], self.seeds[SEED_SLUGS[1]]))
        self.assertIn("Probes ran as %s for the passing build and as %s for the failing one." % (PASS_POW_K_TAG, ONE_PROMPT_TAG),
                      self.index)
        self.assertEqual(pass_pow_k_held(self.index)["Probes"], "pass^3 for the passing build, 12-case harness for the failing one")

    # ---- C. the report pages ----
    def test_report_configuration_card_states_the_protocol_and_the_two_rates(self):
        clean = ("100.0% (12 of 12 cases, all 3 phrasings)", "100.0% (36 of 36 trials)")
        rates = {self.slug("full"): clean,
                 self.slug("enum"): ("91.7% (11 of 12 cases, all 3 phrasings)", "97.2% (35 of 36 trials)"),
                 self.slug("leak"): ("91.7% (11 of 12 cases, all 3 phrasings)", "97.1% (33 of 34 trials)"),  # forced replay = a trial
                 SEED_SLUGS[0]: clean, SEED_SLUGS[2]: clean, SEED_SLUGS[4]: clean,  # the live 12/12 records
                 SEED_SLUGS[6]: clean,  # the live oMLX 0.8.9 record of 2026-12-24
                 SEED_SLUGS[5]: ("91.7% (11 of 12 cases, all 3 phrasings)", "97.2% (35 of 36 trials)")}  # live Inkling-2-Mini
        for slug, (pass_pow_k, single) in rates.items():
            rows = pass_pow_k_spec_rows(self.report(slug))
            spec, labels = dict(rows), [label for label, _dd in rows]
            self.assertEqual(spec["Measured by"], "<code>12case-pass-pow-k</code>", slug)
            self.assertEqual(spec["Protocol"], "pass^3 (3 phrasings per case, server default temperature): "
                             "a case passes only when all 3 pass", slug)
            self.assertEqual((spec["pass^3 rate"], spec["Single-trial rate"]), (pass_pow_k, single), slug)
            order = [labels.index(label) for label in ("Protocol", "Tested", "pass^3 rate", "Single-trial rate")]
            self.assertEqual(order, sorted(order), slug)

    def test_legacy_report_card_keeps_the_one_prompt_protocol_and_no_rates(self):
        for slug in LEGACY_SLUGS:
            rows = pass_pow_k_spec_rows(self.report(slug))
            spec, labels = dict(rows), [label for label, _dd in rows]
            self.assertEqual(spec["Measured by"], "<code>12case-harness</code>", slug)
            self.assertEqual(spec["Protocol"], "1-prompt deterministic (temperature=0)", slug)
            for label in ("pass^3 rate", "Single-trial rate"):
                self.assertNotIn(label, labels, "%s: %s" % (slug, label))

    def test_a_one_prompt_record_at_another_temperature_names_it(self):
        slug, page = self.slug("temp07"), self.report(self.slug("temp07"))
        spec = dict(pass_pow_k_spec_rows(page))
        self.assertEqual(spec["Measured by"], "<code>12case-harness</code>")
        self.assertEqual(spec["Protocol"], "1-prompt (temperature=0.7)")  # not deterministic, not temp=0
        self.assertNotIn("pass^3 rate", spec)
        self.assertNotIn("Single-trial rate", spec)
        self.assertEqual(pass_pow_k_probe_note(page), "Measured by 12case-harness. Full 12-case harness run: "
                         "1 prompt per case at temperature=0.7. Reasoning effort low.")
        for needle in ('class="trials"', "Measured as", "per-trial means", 'class="trl"'):
            self.assertNotIn(needle, page, "%s: %s" % (slug, needle))

    def test_the_lede_says_measured_as_only_for_pass_pow_k_records(self):
        for slug in self.pass_pow_k_pages:
            lede = pass_pow_k_lede(self.report(slug))
            self.assertIn("). Measured as pass^3 (3 phrasings per case, server default temperature): a case passes only "
                          "when all 3 pass. This verdict describes the tested configuration", lede, slug)
        for slug in self.one_prompt_pages:
            lede = pass_pow_k_lede(self.report(slug))
            self.assertNotIn("Measured as", lede, slug)
            self.assertIn("). This verdict describes the tested configuration", lede, slug)

    def test_one_prompt_pages_have_no_pass_pow_k_furniture(self):
        for slug in self.one_prompt_pages:
            page = self.report(slug)
            for needle in ('class="trials"', "Measured as", "pass^3 rate", "Single-trial rate", 'class="trl"'):
                self.assertNotIn(needle, page, "%s: %s" % (slug, needle))

    def test_pass_pow_k_pages_have_the_furniture(self):
        """The committed records: five pass^3 reports with the phrasing furniture, two archived baselines without."""
        for slug in self.pass_pow_k_pages:
            page = self.report(slug)
            for needle in ('class="trials"', "Measured as", "pass^3 rate", "Single-trial rate", 'class="trl"', "per-trial means"):
                self.assertIn(needle, page, "%s: %s" % (slug, needle))
            self.assertEqual(page.count('<details class="trials'), 12, slug)

    def test_the_committed_partial_record_shows_its_failed_phrasing(self):
        """Inkling-2-Mini: single_zh_args fails on phrasing 2 of 3 and the case table opens exactly that trial list.
        The model returned empty content, so there is no raw output to show."""
        slug = SEED_SLUGS[5]
        page = self.report(slug)
        self.assertEqual(pass_pow_k_probe_note(page), "Measured by 12case-pass-pow-k. " + self.PROBE_NOTE)
        is_open, inner = pass_pow_k_trials(pass_pow_k_case_row(page, "single_zh_args"))
        self.assertTrue(is_open)
        self.assertTrue(inner.startswith("<summary>3 phrasings, 2 passed</summary>"))
        self.assertIn("<li class=\"bad\"><b>Trial 2</b> failed <span class=\"tl\">5516 ms</span>"
                      "<span class=\"phr\">%s</span><span class=\"why\">no tool_calls under tool_choice=auto</span></li>"
                      % html.escape(INKLING_FAILED_TRIAL["prompt"], quote=True), inner)
        self.assertEqual(inner.count("<li "), 3)
        self.assertNotIn("<pre", inner)
        self.assertEqual((page.count('<details class="trials" open>'), page.count('<details class="trials">')), (1, 11))
        for case, row in zip(self.seeds[slug]["cases"], pass_pow_k_case_rows(page)):
            if case["category"] != "canary":
                self.assertIn('<span class="trl">%d of 3 phrasings</span>' % case["trials_passed"], row, case["case_id"])
        self.assertNotIn('class="trl"', pass_pow_k_case_row(page, "forced_vs_auto_canary"))
        self.assertIn("max_tokens=1024", page)  # the source note, verbatim

    def test_case_table_shows_the_phrasing_tally_of_every_case(self):
        page = self.report(self.slug("enum"))
        rows = pass_pow_k_case_rows(page)
        self.assertEqual(len(rows), 12)
        for case, row in zip(self.fixtures["enum"]["cases"], rows):
            if case["category"] == "canary":
                self.assertNotIn('class="trl"', row, case["case_id"])  # the canary is not graded per phrasing
                continue
            self.assertIn('<span class="trl">%d of %d phrasings</span>' % (case["trials_passed"], case["trials_total"]),
                          row, case["case_id"])
        self.assertIn('<b class="vd vd-fail">FAIL</b><span class="trl">2 of 3 phrasings</span>',
                      pass_pow_k_case_row(page, "enum_strict"))
        self.assertIn('<b class="vd vd-pass">PASS</b><span class="trl">3 of 3 phrasings</span>',
                      pass_pow_k_case_row(page, "single_leading_zero"))
        self.assertEqual(page.count('<span class="trl">3 of 3 phrasings</span>'), 10)
        self.assertNotIn('class="trl"', pass_pow_k_case_row(page, "forced_vs_auto_canary"))

    def test_failed_case_opens_its_trials_with_prompt_reason_and_raw_preview(self):
        name = "enum"
        record = self.fixtures[name]
        page = self.report(self.slug(name))
        case = record["cases"][CASE_IDS.index("enum_strict")]
        row = pass_pow_k_case_row(page, "enum_strict")
        is_open, inner = pass_pow_k_trials(row)
        self.assertTrue(is_open, name)
        self.assertTrue(inner.startswith("<summary>3 phrasings, 2 passed</summary>"), name)
        self.assertEqual(inner.count("<li "), 3, name)
        failed = case["trial_results"][1]
        self.assertIn('<li class="bad"><b>Trial %d</b> failed <span class="tl">%d ms</span><span class="phr">%s</span>'
                      '<span class="why">%s</span><pre class="raw"><code>%s</code></pre></li>'
                      % (failed["trial"], failed["latency_ms"], html.escape(failed["prompt"], quote=True),
                         html.escape(failed["reason"], quote=True), html.escape(failed["raw_content_preview"], quote=True)),
                      inner, name)
        self.assertEqual(inner.count('<li class="ok">'), 2, name)
        self.assertEqual(inner.count('<pre class="raw">'), 1, name)  # only the failed phrasing shows raw output
        for needle in (failed["prompt"], failed["reason"], failed["raw_content_preview"], "Trial 2 failed"):
            self.assertIn(needle, pass_pow_k_text(inner), "%s: %s" % (name, needle))
        # the row's own cells: the reason with the per-trial mean tokens, then the first failure's raw snippet
        note = re.search(r'<td data-label="Note">(.*?)</td>', row, re.S).group(1)
        self.assertTrue(note.startswith("%s %d prompt, %d completion tokens<details class=\"trials\" open>"
                                        % (html.escape(case["reason"], quote=True), case["prompt_tokens"],
                                           case["completion_tokens"])), note[:160])
        self.assertIn('<td data-label="Raw snippet" class="cell-raw"><pre class="raw"><code>%s</code></pre></td>'
                      % html.escape(failed["raw_content_preview"], quote=True), row)

    def test_passed_cases_fold_their_trials_and_failed_cases_open_them(self):
        for name, open_rows in (("full", 0), ("enum", 1), ("leak", 1)):
            page = self.report(self.slug(name))
            for case, row in zip(self.fixtures[name]["cases"], pass_pow_k_case_rows(page)):
                is_open, inner = pass_pow_k_trials(row)
                self.assertIsNotNone(is_open, "%s %s: no trial list" % (name, case["case_id"]))
                self.assertEqual(is_open, not case["passed"], "%s %s" % (name, case["case_id"]))
                self.assertEqual(row.count('<details class="trials"'), 1, "%s %s" % (name, case["case_id"]))
                self.assertEqual(inner.count("<li "), len(case["trial_results"]), "%s %s" % (name, case["case_id"]))
            self.assertEqual(page.count("<details"), 12, name)
            self.assertEqual(page.count('<details class="trials" open>'), open_rows, name)
            self.assertEqual(page.count('<details class="trials">'), 12 - open_rows, name)

    def test_a_passed_case_lists_each_phrasing_with_its_own_latency(self):
        name = "full"
        record = self.fixtures[name]
        page = self.report(self.slug(name))
        for index, case in enumerate(record["cases"][:-1]):
            _is_open, inner = pass_pow_k_trials(pass_pow_k_case_rows(page)[index])
            self.assertTrue(inner.startswith("<summary>3 phrasings, 3 passed</summary>"), case["case_id"])
            for trial in case["trial_results"]:
                self.assertIn('<li class="ok"><b>Trial %d</b> passed <span class="tl">%d ms</span>'
                              '<span class="phr">%s</span></li>'
                              % (trial["trial"], trial["latency_ms"], html.escape(trial["prompt"], quote=True)),
                              inner, "%s trial %d" % (case["case_id"], trial["trial"]))
            self.assertNotIn('<span class="why">', inner, case["case_id"])
            self.assertNotIn("<pre", inner, case["case_id"])

    def test_skipped_canary_summarises_what_it_mirrors(self):
        for name in ("full", "enum"):
            canary = self.fixtures[name]["cases"][-1]
            is_open, inner = pass_pow_k_trials(pass_pow_k_case_row(self.report(self.slug(name)), "forced_vs_auto_canary"))
            self.assertFalse(is_open, name)
            self.assertTrue(inner.startswith("<summary>Forced run skipped: auto passed on every phrasing</summary>"), name)
            self.assertEqual(inner.count('<li class="ok">'), 3, name)
            for trial in canary["trial_results"]:
                self.assertIn('<b>Trial %d</b> passed<span class="phr">%s</span></li>'
                              % (trial["trial"], html.escape(trial["prompt"], quote=True)), inner, name)
            self.assertNotIn('<span class="tl">', inner, name)  # mirrored entries have no latency of their own

    def test_forced_canary_summarises_the_replayed_phrasing(self):
        name = "leak"
        canary = self.fixtures[name]["cases"][-1]
        row = pass_pow_k_case_row(self.report(self.slug(name)), "forced_vs_auto_canary")
        is_open, inner = pass_pow_k_trials(row)
        self.assertFalse(is_open, name)
        self.assertTrue(inner.startswith("<summary>Forced tool_choice=required replay of phrasing 2, the first that "
                                         "failed under auto: passed</summary>"), name)
        trial = canary["trial_results"][0]
        self.assertEqual((trial["trial"], trial["passed"]), (2, True))
        self.assertEqual(inner.count("<li "), 1, name)
        self.assertIn('<li class="ok"><b>Trial %d</b> passed <span class="tl">%d ms</span><span class="phr">%s</span></li>'
                      % (trial["trial"], trial["latency_ms"], html.escape(trial["prompt"], quote=True)), inner, name)
        self.assertNotIn('class="trl"', row, name)  # one forced replay is not a "1 of 1 phrasings" grade

    def test_settings_put_the_trial_contrast_next_to_the_case_count(self):
        enum = pass_pow_k_settings(self.report(self.slug("enum")))
        self.assertIn('<dt><code>tool_choice="auto"</code></dt><dd><b>11 of 12 passed.</b> '
                      "35 of 36 trials passed (97.2%).</dd>", enum)
        self.assertIn('<dt><code>tool_choice="required"</code></dt><dd>Not needed', enum)  # case 1 passed: no forced run
        leak = pass_pow_k_settings(self.report(self.slug("leak")))
        self.assertIn('<dd><b>11 of 12 passed.</b> 33 of 34 trials passed (97.1%).</dd>', leak)
        self.assertIn('<dt><code>tool_choice="required"</code></dt><dd><b>Parsed.</b> The forced fallback passed</dd>', leak)
        full = pass_pow_k_settings(self.report(self.slug("full")))
        self.assertEqual(full, '<div class="ok"><dt><code>tool_choice="auto"</code></dt><dd><b>12 of 12 passed.</b></dd></div>'
                         '<div><dt><code>tool_choice="required"</code></dt><dd>Not needed, single_leading_zero passed under '
                         'auto on every phrasing</dd></div>')
        self.assertIn('<dd><b>11 of 12 passed.</b> 35 of 36 trials passed (97.2%).</dd>',
                      pass_pow_k_drawer(self.index, self.slug("enum")))  # the same block under the row
        inkling = pass_pow_k_settings(self.report(SEED_SLUGS[5]))  # the live PARTIAL record says the same
        self.assertIn('<dd><b>11 of 12 passed.</b> 35 of 36 trials passed (97.2%).</dd>', inkling)
        self.assertIn('<dt><code>tool_choice="required"</code></dt><dd>Not needed', inkling)  # case 1 passed: no forced run
        legacy = pass_pow_k_settings(self.report(SEED_SLUGS[1]))
        self.assertIn('<dd><b>2 of 12 passed.</b> <code>tool_calls</code> was null</dd>', legacy)
        self.assertNotIn("trials passed", legacy)

    def test_probe_note_explains_the_pass_pow_k_run_and_its_means(self):
        for slug in self.pass_pow_k_pages:
            self.assertEqual(pass_pow_k_probe_note(self.report(slug)),
                             "Measured by 12case-pass-pow-k. " + self.PROBE_NOTE, slug)
        for slug in LEGACY_SLUGS:
            self.assertEqual(pass_pow_k_probe_note(self.report(slug)),
                             "Measured by 12case-harness. Full 12-case harness run, reasoning effort low.", slug)
            self.assertNotIn("per-trial means", self.report(slug), slug)
        self.assertIn('<p class="sec-note">Measured by <code>12case-pass-pow-k</code>. %s</p>' % self.PROBE_NOTE,
                      self.report(self.slug("enum")))

    def test_a_record_whose_canary_ran_shows_why_auto_needed_it(self):
        name = "leak"
        canary = self.fixtures[name]["cases"][-1]
        expected = ('<span class="case-x">forced_fallback_passed=yes; auto_reason=%s</span>'
                    % html.escape(canary["auto_reason"], quote=True))
        self.assertIn(expected, pass_pow_k_case_row(self.report(self.slug(name)), "forced_vs_auto_canary"))
        self.assertIn(expected, pass_pow_k_drawer(self.index, self.slug(name)))
        self.assertIn("auto_reason=", pass_pow_k_text(pass_pow_k_case_row(self.report(self.slug(name)), "forced_vs_auto_canary")))
        for other in ("full", "enum"):
            self.assertNotIn("auto_reason=", self.report(self.slug(other)), other)

    def test_structured_data_and_meta_description_name_the_protocol(self):
        phrase = ("measured as pass^3 (3 phrasings per case, server default temperature): a case passes only when all 3 pass")
        for slug in self.pass_pow_k_pages:
            page = self.report(slug)
            self.assertIn("on Apple M5 Pro 64GB (307 GB/s) (%s). Engine %s" % (PASS_POW_K_TAG, self.records[slug]["engine"]),
                          page, slug)

            descriptions = pass_pow_k_jsonld_descriptions(self.out / "models" / (slug + ".html"))
            self.assertGreaterEqual(len(descriptions), 2, slug)  # the Dataset and the TechArticle
            for description in descriptions:
                self.assertIn(phrase, description, slug)
        for slug in self.one_prompt_pages:
            page = self.report(slug)
            self.assertNotIn("(%s)" % PASS_POW_K_TAG, page, slug)
            for description in pass_pow_k_jsonld_descriptions(self.out / "models" / (slug + ".html")):
                self.assertNotIn("measured as", description, slug)

    # ---- D. data.json ----
    def test_data_json_keeps_every_pass_pow_k_record_byte_for_byte(self):
        raw = self.read(self.out, "data.json")
        data = json.loads(raw)
        self.assertEqual((data["schema_version"], data["site_url"], data["model_count"]), ("1.0", SITE_URL, 11))
        self.assertEqual(len(data["models"]), 11)
        for model in data["models"]:
            slug = model["slug"]
            written = json.loads((self.data / (slug + ".json")).read_text(encoding="utf-8"))
            self.assertEqual(model, written, slug)
            # the same keys in the same order, and the pretty-printed object embedded verbatim (indented by the list)
            self.assertEqual(json.dumps(model, ensure_ascii=False), json.dumps(written, ensure_ascii=False), slug)
            pretty = "\n".join("    " + line for line in json.dumps(written, indent=2, ensure_ascii=False).splitlines())
            self.assertIn(pretty, raw, slug)
        for slug in self.pass_pow_k_pages:  # the five committed pass^3 records and the three fixtures
            model = [item for item in data["models"] if item["slug"] == slug][0]
            record = self.records[slug]
            for key in ("measurement_mode", "trials_per_case", "temperature_mode", "pass_pow_k_rate", "single_trial_pass_rate"):
                self.assertEqual(model[key], record[key], "%s: %s" % (slug, key))
            self.assertEqual([case["trial_results"] for case in model["cases"]],
                             [case["trial_results"] for case in record["cases"]], slug)
        self.assertIn("幫我設一個 07:30 的鬧鐘，標籤是「早上復健」。", raw)  # the Chinese phrasing survives unescaped

    def test_data_json_sitemap_and_report_pagers_follow_the_display_order(self):
        order = self.MIXED_ROWS
        self.assertEqual([model["slug"] for model in json.loads(self.read(self.out, "data.json"))["models"]], order)
        tag = "{http://www.sitemaps.org/schemas/sitemap/0.9}loc"
        locs = [loc.text for loc in ElementTree.fromstring(self.read(self.out, "sitemap.xml")).iter(tag)]
        self.assertEqual(locs, [SITE_URL + "/"] + ["%s/models/%s.html" % (SITE_URL, slug) for slug in order])
        for index, slug in enumerate(order):
            page = self.report(slug)
            if index:
                self.assertIn('<a class="pager-prev" href="%s.html">' % order[index - 1], page, slug)
            if index + 1 < len(order):
                self.assertIn('<a class="pager-next" href="%s.html">' % order[index + 1], page, slug)

    # ---- E. llms.txt ----
    def test_llms_txt_explains_the_pass_pow_k_methodology(self):
        self.assertIn(PASS_POW_K_LLMS_METHODOLOGY, self.llms)

    @staticmethod
    def probes_run_line(block):
        return [line for line in block.splitlines() if "probes run:" in line][0]

    def test_llms_txt_tags_each_record_with_its_protocol_and_rates(self):
        block = pass_pow_k_llms_block(self.llms, self.slug("enum"))
        self.assertIn("PARTIAL 11/12 probes.", block)
        line = self.probes_run_line(block)
        self.assertIn("measurement_mode=12case-pass-pow-k; protocol: pass^3 · temp=default; pass^k rate 91.7%, "
                      "single-trial rate 97.2% (35 of 36 trials); probes run:", line)
        self.assertIn("enum_strict (fail, 2/3)", line)
        self.assertIn("single_leading_zero (pass, 3/3)", line)
        self.assertTrue(line.endswith(", forced_vs_auto_canary (pass)."), line)
        line = self.probes_run_line(pass_pow_k_llms_block(self.llms, self.slug("full")))
        self.assertIn("protocol: pass^3 · temp=default; pass^k rate 100.0%, single-trial rate 100.0% (36 of 36 trials)", line)
        line = self.probes_run_line(pass_pow_k_llms_block(self.llms, self.slug("leak")))
        self.assertIn("forced_fallback_passed=true; measurement_mode=12case-pass-pow-k; protocol: pass^3 · temp=default; "
                      "pass^k rate 91.7%, single-trial rate 97.1% (33 of 34 trials); probes run: "
                      "single_leading_zero (fail, 2/3)", line)
        line = self.probes_run_line(pass_pow_k_llms_block(self.llms, self.slug("temp07")))
        self.assertIn("measurement_mode=12case-harness; protocol: 1-prompt · temp=0.7; probes run:", line)
        self.assertNotIn("pass^k rate", line)
        self.assertNotIn(", 3/3)", line)
        for slug in LEGACY_SLUGS:  # the two archived baselines
            line = self.probes_run_line(pass_pow_k_llms_block(self.llms, slug))
            self.assertIn("measurement_mode=12case-harness; protocol: 1-prompt · temp=0; probes run:", line)
            self.assertNotIn("pass^k rate", line)
            self.assertNotIn(", 3/3)", line)
        # the committed pass^3 records: the four 12/12 ones at 36 of 36, Inkling-2-Mini at 35 of 36
        for slug in PASS_POW_K_FULL_PASS_SLUGS:
            line = self.probes_run_line(pass_pow_k_llms_block(self.llms, slug))
            self.assertIn("measurement_mode=12case-pass-pow-k; protocol: pass^3 · temp=default; pass^k rate 100.0%, "
                          "single-trial rate 100.0% (36 of 36 trials); probes run:", line)
        block = pass_pow_k_llms_block(self.llms, SEED_SLUGS[5])
        self.assertIn("PARTIAL 11/12 probes.", block)
        line = self.probes_run_line(block)
        self.assertIn("measurement_mode=12case-pass-pow-k; protocol: pass^3 · temp=default; pass^k rate 91.7%, "
                      "single-trial rate 97.2% (35 of 36 trials); probes run: single_leading_zero (pass, 3/3), "
                      "single_zh_args (fail, 2/3), parallel_two_tools (pass, 3/3), ", line)
        self.assertTrue(line.endswith(", forced_vs_auto_canary (pass)."), line)

    def test_llms_txt_compares_within_a_protocol_when_both_are_present(self):
        self.assertIn("Records ran the same 12 cases under different protocols (pass^3 · temp=default, 1-prompt · temp=0, "
                      "1-prompt · temp=0.7), so pass counts are compared within a protocol and not across; throughput "
                      "comes from separate benchmark sessions, so the table is not a like-for-like speed ranking.", self.llms)
        self.assertNotIn("pass counts are directly comparable", self.llms)
        self.assertIn("## Models (11)", self.llms)
        self.assertIn("Initial investigation: 11 configurations tested on 1 machine.", self.llms)

    # ---- H. the plot ----
    def test_plot_points_name_the_protocol_of_pass_pow_k_records_only(self):
        titles = pass_pow_k_plot_titles(self.index)
        self.assertEqual(sorted(titles), sorted([SEED_SLUGS[0], SEED_SLUGS[1], SEED_SLUGS[2], SEED_SLUGS[6],
                                                 self.slug("enum"), self.slug("leak")]))
        suffix = html.escape("probes passed under tool_choice=auto", quote=True)
        # every pass^3 record with a measured speed: the two fixtures and the live AtomicChat, Qwen4 uncensored and
        # oMLX 0.8.9 Muse Glimmer records
        for slug in (self.slug("enum"), self.slug("leak"), SEED_SLUGS[0], SEED_SLUGS[2], SEED_SLUGS[6]):
            self.assertTrue(titles[slug].endswith("%s (%s)" % (suffix, PASS_POW_K_TAG)), "%s: %s" % (slug, titles[slug]))
        self.assertTrue(titles[SEED_SLUGS[1]].endswith(suffix))  # the archived V7 baseline: an unchanged one-prompt point
        self.assertNotIn("temp=", titles[SEED_SLUGS[1]])
        alt = html.unescape(re.search(r'<span class="vh">\. Plotted: (.*?)</span>', self.index).group(1))
        self.assertIn("%s: 90.5 coding tok/s, 11 of 12 probes passed (%s);"
                      % (self.fixtures["enum"]["display_name"], PASS_POW_K_TAG), alt)
        self.assertIn("%s: 40.68 coding tok/s, 12 of 12 probes passed (%s);" % (self.seeds[SEED_SLUGS[6]]["display_name"], PASS_POW_K_TAG),
                      alt)
        self.assertEqual(alt.count("probes passed (%s)" % PASS_POW_K_TAG), 5)
        self.assertTrue(alt.endswith("%s: 87.0 coding tok/s, 2 of 12 probes passed" % self.seeds[SEED_SLUGS[1]]["display_name"]), alt)
        for name in ("full", "temp07"):  # no measured coding tok/s: never drawn, at zero or anywhere else
            self.assertNotIn('data-slug="%s"' % self.slug(name), self.index, name)

    # ---- the whole site ----
    def test_every_page_is_well_formed_with_unique_ids(self):
        pages = sorted(path.relative_to(self.out).as_posix() for path in self.out.rglob("*.html"))
        self.assertEqual(len(pages), 12)
        for rel in pages:
            raw, _checker = self.assert_page_well_formed(self.out / rel, rel)
            self.assertRegex(raw, r'<html[^>]*\slang="en"', rel)
            self.assertIn('id="theme"', raw, rel)

    def test_no_generated_file_contains_an_em_dash_or_loads_an_external_resource(self):
        files = sorted(path for path in self.out.rglob("*") if path.is_file())
        self.assertEqual(len(files), 19)  # the 15 files of the seed site plus four report pages
        for path in files:
            rel, text = path.relative_to(self.out).as_posix(), path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, rel)
            self.assertNotIn("&mdash;", text, rel)
            if rel.endswith(".html"):
                self.assertNotRegex(text, r'<script[^>]+src="https?://', rel)
                self.assertNotRegex(text, r'<link[^>]+rel="(?:stylesheet|preload|modulepreload|icon)"[^>]+href="https?://', rel)
                self.assertNotRegex(text, r'<link[^>]+href="https?://[^"]+"[^>]+rel="(?:stylesheet|preload|modulepreload|icon)"', rel)
                self.assertNotRegex(text, r'<(?:script|link)[^>]+(?:src|href)="/', rel)
                self.assertNotIn("@import", text, rel)
        css = self.read(self.out, "style.css")
        self.assertEqual(css, build_site.STYLE_CSS)
        self.assertNotRegex(css, r"@import|url\(\s*['\"]?https?://")
        self.assertEqual(self.read(self.out, "app.js"), build_site.APP_JS)


# ----------------------------------------------------------------------------------------------
# F. Comparability copy: how far pass counts may be compared, said for whatever was measured
# ----------------------------------------------------------------------------------------------
class ProtocolCopyTests(PassPowKSiteTestBase):
    """Pure functions over record lists: one-prompt seeds only, seeds plus pass^k, pass^k only, the committed mixed
    seeds, hand-run, none."""

    HAND_RUN_CAVEAT = ("Records were probed with different case counts (12-case harness versus hand-run probes), so pass "
                       "counts are not directly comparable between rows. This is an initial investigation, not a "
                       "calibrated benchmark.")
    AUTO = '<code>tool_choice="auto"</code>'

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # the seven records as the v1 harness would have written them: the all-one-prompt baseline these copy tests
        # were written against (the committed seeds hold five pass^3 records, see the committed_seeds tests)
        cls.seeds_only = [cls.legacy_seeds[slug] for slug in SEED_SLUGS]
        cls.committed_seeds = [cls.seeds[slug] for slug in SEED_SLUGS]
        cls.full, cls.enum, cls.leak = (pass_pow_k_fixture(name) for name in ("full", "enum", "leak"))
        cls.pass_pow_k_only = [cls.full, cls.enum, cls.leak]
        cls.mixed = cls.seeds_only + cls.pass_pow_k_only
        cls.temp07, cls.temp10 = pass_pow_k_fixture("temp07"), pass_pow_k_fixture("temp10")
        cls.hand = make_hand_run_record(cls.seeds[SEED_SLUGS[5]], "fixture-hand-run")  # from the live pass^3 seed
        build_site.validate_result(cls.hand, "hand")

    def test_seeds_only_keeps_the_comparable_sentence(self):
        text = build_site.comparability_text(self.seeds_only)
        self.assertEqual(text, "Every record was measured with the same 12-case harness, so probe pass counts are directly "
                               "comparable between rows. Throughput comes from separate benchmark sessions and 3 of 7 records "
                               "have no measured coding tok/s, so the order of the table is a reading aid and not a speed ranking.")
        self.assertNotIn("not a calibrated benchmark", text)
        self.assertNotIn("different protocols", text)

    def test_the_committed_seeds_compare_within_a_protocol_only(self):
        """The seven seeds as committed: five live pass^3 records next to the two archived one-prompt baselines."""
        live = self.committed_seeds
        self.assertEqual([build_site.protocol_tag(rec) for rec in live], [EXPECTED_TAGS[rec["slug"]][0] for rec in live])
        self.assertEqual(build_site._tag_counts(live), [(PASS_POW_K_TAG, 5), (ONE_PROMPT_TAG, 2)])
        self.assertEqual(build_site.comparability_text(live),
                         "Every record ran the same 12 cases under different protocols, 5 as pass^3 (3 everyday phrasings per case "
                         "at the server's default temperature, a case passing only when all pass) and 2 as 1-prompt · temp=0 (one "
                         "fixed prompt per case at temperature=0), so pass counts are compared within a protocol and not across. "
                         "A pass^k case has to pass on every phrasing, a 1-prompt case once. Records kept on the earlier "
                         "1-prompt · temp=0 protocol are archived baselines. This is an initial investigation, not a calibrated "
                         "benchmark.")
        self.assertEqual(build_site._order_note(live), "Every record ran the same 12 cases; the protocol differs per row.")
        self.assertEqual(build_site._probes_text(live), "5 by pass^3, 2 by 12-case harness")
        self.assertEqual(build_site.protocol_footer_note(live),
                         " Protocols: pass^3 (3 everyday phrasings per case at the server's default temperature, a case passing "
                         "only when all pass); 1-prompt · temp=0 (one fixed prompt per case at temperature=0).")
        self.assertEqual(build_site.protocol_intro(live),
                         "Every request uses %s. 5 records were measured as pass^3 (3 everyday phrasings per case at the server's "
                         "default temperature, a case passing only when all pass); 2 records were measured as 1-prompt · temp=0 "
                         "(one fixed prompt per case at temperature=0)" % self.AUTO)
        llms = build_site.render_llms_txt(live, SITE_URL)
        self.assertIn("Records ran the same 12 cases under different protocols (pass^3 · temp=default, 1-prompt · temp=0), so "
                      "pass counts are compared within a protocol and not across;", llms)
        self.assertEqual(llms.count("measurement_mode=12case-pass-pow-k; protocol: pass^3 · temp=default;"), 5)
        self.assertEqual(llms.count("measurement_mode=12case-harness; protocol: 1-prompt · temp=0; probes run:"), 2)
        self.assertNotIn("pass counts are directly comparable", llms)

    def test_seeds_plus_pass_pow_k_compare_within_a_protocol_only(self):
        text = build_site.comparability_text(self.mixed)
        self.assertTrue(text.startswith("Every record ran the same 12 cases under different protocols, 3 as pass^3 ("), text)
        for needle in ("3 as pass^3 (3 everyday phrasings per case at the server's default temperature, a case passing only when all pass)",
                       "7 as 1-prompt · temp=0 (one fixed prompt per case at temperature=0)",
                       "compared within a protocol and not across", "archived baselines", "not a calibrated benchmark"):
            self.assertIn(needle, text, needle)
        self.assertNotIn("directly comparable", text)
        self.assertEqual(text, "Every record ran the same 12 cases under different protocols, 3 as pass^3 (3 everyday phrasings "
                               "per case at the server's default temperature, a case passing only when all pass) and 7 as "
                               "1-prompt · temp=0 (one fixed prompt per case at temperature=0), so pass counts are compared within "
                               "a protocol and not across. A pass^k case has to pass on every phrasing, a 1-prompt case once. "
                               "Records kept on the earlier 1-prompt · temp=0 protocol are archived baselines. This is an "
                               "initial investigation, not a calibrated benchmark.")

    def test_two_pass_pow_k_temperatures_name_the_tag_twice(self):
        records = self.pass_pow_k_only + [pass_pow_k_fixture("pass3temp07")]
        text = build_site.comparability_text(records)
        self.assertIn("3 as pass^3 · temp=default (3 everyday phrasings per case at the server's default temperature, a "
                      "case passing only when all pass) and 1 as pass^3 · temp=0.7 (3 everyday phrasings per case at "
                      "temperature=0.7, a case passing only when all pass)", text)  # ``3 as pass^3`` would not say what differs
        self.assertNotIn("a 1-prompt case once", text)  # no one-prompt record in the table
        self.assertNotIn("archived baselines", text)
        self.assertEqual(build_site._probes_text(records), "3 by pass^3 (temp=default), 1 by pass^3 (temp=0.7)")

    def test_pass_pow_k_records_only_are_directly_comparable_under_pass_pow_k(self):
        text = build_site.comparability_text(self.pass_pow_k_only)
        self.assertEqual(text, "Every record was measured with the same 12 cases under pass^3 (3 everyday phrasings per case "
                               "at the server's default temperature, a case passing only when all pass), so probe pass counts are "
                               "directly comparable between rows. Throughput comes from separate benchmark sessions and 1 of 3 "
                               "records have no measured coding tok/s, so the order of the table is a reading aid and not a "
                               "speed ranking.")
        self.assertNotIn("under different protocols", text)
        self.assertNotIn("not a calibrated benchmark", text)

    def test_any_hand_run_record_brings_back_the_incomparable_caveat(self):
        for label, records in (("seeds plus hand-run", self.seeds_only + [self.hand]),
                               ("pass^k plus hand-run", self.pass_pow_k_only + [self.hand]),
                               ("seeds, pass^k and hand-run", self.mixed + [self.hand]),
                               ("hand-run only", [self.hand])):
            self.assertEqual(build_site.comparability_text(records), self.HAND_RUN_CAVEAT, label)

    def test_no_records_get_the_hand_run_caveat(self):
        self.assertEqual(build_site.comparability_text([]), self.HAND_RUN_CAVEAT)

    def test_the_new_probe_at_one_trial_and_temperature_zero_is_the_legacy_protocol(self):
        self.assertEqual(build_site.protocol_tag(self.temp10), ONE_PROMPT_TAG)
        self.assertEqual(build_site._tag_counts(self.seeds_only + [self.temp10]), [(ONE_PROMPT_TAG, 8)])
        text = build_site.comparability_text(self.seeds_only + [self.temp10])
        self.assertIn("Every record was measured with the same 12-case harness, so probe pass counts are directly comparable", text)
        self.assertIn("4 of 8 records have no measured coding tok/s", text)
        self.assertEqual(build_site._order_note(self.seeds_only + [self.temp10]), "Every record ran the same 12-case harness.")

    def test_two_one_prompt_temperatures_count_as_two_protocols(self):
        records = self.seeds_only + [self.temp07]
        self.assertEqual(build_site._tag_counts(records), [(ONE_PROMPT_TAG, 7), (ONE_PROMPT_TEMP07_TAG, 1)])
        text = build_site.comparability_text(records)
        self.assertTrue(text.startswith("Every record ran the same 12 cases under different protocols, "), text)
        self.assertIn("7 as 1-prompt · temp=0 (one fixed prompt per case at temperature=0) and 1 as 1-prompt · temp=0.7 "
                      "(one fixed prompt per case at temperature=0.7)", text)
        self.assertIn("compared within a protocol and not across", text)
        self.assertNotIn("directly comparable", text)
        self.assertEqual(build_site._order_note(records), "Every record ran the same 12 cases; the protocol differs per row.")
        # a pass^k run at another temperature is a protocol of its own too
        self.assertEqual(build_site._tag_counts(self.seeds_only + [pass_pow_k_fixture("pass3temp07")]),
                         [(PASS_POW_K_TEMP07_TAG, 1), (ONE_PROMPT_TAG, 7)])

    def test_protocol_intro_names_what_the_records_were_measured_with(self):
        legacy = "Every request uses %s at <code>temperature=0</code>" % self.AUTO
        self.assertEqual(build_site.protocol_intro(self.seeds_only), legacy)
        self.assertEqual(build_site.protocol_intro([]), legacy)
        self.assertEqual(build_site.protocol_intro(self.seeds_only + [self.temp10]), legacy)
        self.assertEqual(build_site.protocol_intro(self.pass_pow_k_only),
                         "Every request uses %s at the server default temperature, and every case is asked 3 times, once per "
                         "everyday phrasing (<code>pass^3</code>): a case passes only when all 3 phrasings pass" % self.AUTO)
        self.assertEqual(build_site.protocol_intro([self.hand]), "Every request uses %s" % self.AUTO)
        intro = build_site.protocol_intro(self.mixed)
        self.assertTrue(intro.startswith("Every request uses %s. 3 records were measured as pass^3 (3 everyday phrasings per case "
                                         "at the server's default temperature, a case passing only when all pass); 7 records were "
                                         "measured as 1-prompt · temp=0 (one fixed prompt per case at temperature=0)" % self.AUTO), intro)
        self.assertIn("1 record was measured as pass^3 (", build_site.protocol_intro(self.seeds_only + [self.full]))

    def test_order_note_says_how_alike_the_records_are(self):
        self.assertEqual(build_site._order_note(self.seeds_only), "Every record ran the same 12-case harness.")
        self.assertEqual(build_site._order_note(self.mixed), "Every record ran the same 12 cases; the protocol differs per row.")
        self.assertEqual(build_site._order_note(self.seeds_only + [self.temp07]), "Every record ran the same 12 cases; the protocol differs per row.")
        self.assertEqual(build_site._order_note(self.seeds_only + [self.hand]), "Records were probed with different case counts.")
        self.assertEqual(build_site._order_note([]), "Records were probed with different case counts.")
        self.assertNotIn("different case counts", build_site._order_note(self.pass_pow_k_only))

    def test_footer_note_names_the_protocols_of_the_page(self):
        self.assertEqual(build_site.protocol_footer_note(self.seeds_only),
                         " Protocol: every record was probed with one fixed prompt per case at temperature=0.")
        self.assertEqual(build_site.protocol_footer_note(self.pass_pow_k_only),
                         " Protocol: pass^3 (3 everyday phrasings per case at the server's default temperature, a case passing only when all pass).")
        self.assertEqual(build_site.protocol_footer_note(self.mixed),
                         " Protocols: pass^3 (3 everyday phrasings per case at the server's default temperature, a case passing only "
                         "when all pass); 1-prompt · temp=0 (one fixed prompt per case at temperature=0).")
        self.assertEqual(build_site.protocol_footer_note(self.seeds_only + [self.temp07]),
                         " Protocols: 1-prompt · temp=0 (one fixed prompt per case at temperature=0); 1-prompt · temp=0.7 "
                         "(one fixed prompt per case at temperature=0.7).")
        self.assertEqual(build_site.protocol_footer_note([self.hand]), " Protocols: hand-run (probes run by hand).")
        self.assertEqual(build_site.protocol_footer_note([]), "")

    def test_probes_text_counts_records_per_protocol(self):
        self.assertEqual(build_site._probes_text(self.seeds_only), "7 by 12-case harness")
        self.assertEqual(build_site._probes_text(self.pass_pow_k_only), "3 by pass^3")
        self.assertEqual(build_site._probes_text(self.mixed), "3 by pass^3, 7 by 12-case harness")
        self.assertEqual(build_site._probes_text(self.mixed + [self.hand]), "3 by pass^3, 7 by 12-case harness, 1 by hand-run")
        self.assertEqual(build_site._probes_text([]), "none")

    def test_tag_counts_put_pass_pow_k_first_by_k_then_one_prompt_then_hand_run(self):
        k5, pass3temp07 = pass_pow_k_fixture("k5"), pass_pow_k_fixture("pass3temp07")
        # the live AtomicChat seed is a pass^3 record and the live V7 seed an archived one-prompt baseline
        records = [self.hand, self.temp07, self.seeds[SEED_SLUGS[0]], self.full, pass3temp07, self.leak,
                   self.temp10, self.seeds[SEED_SLUGS[1]], k5]
        self.assertEqual(build_site._tag_counts(records), [  # inside a kind: the server default first, then ascending
            (PASS_POW_K_TAG, 3), (PASS_POW_K_TEMP07_TAG, 1), (PASS_POW_K5_TAG, 1),
            (ONE_PROMPT_TAG, 2), (ONE_PROMPT_TEMP07_TAG, 1), (HAND_RUN_TAG, 1),
        ])
        self.assertEqual(build_site._tag_counts([]), [])
        cold = make_pass_pow_k_record("fixture-pass3-temp0", temperature=0.0)
        hot = make_pass_pow_k_record("fixture-pass3-temp10", temperature=10.0)
        self.assertEqual([tag for tag, _count in build_site._tag_counts([hot, cold, self.full])],
                         ["pass^3 · temp=default", "pass^3 · temp=0", "pass^3 · temp=10"])

    def test_hero_fallback_tail_names_the_protocols_when_they_differ(self):
        qwen = self.legacy_seeds[SEED_SLUGS[2]]  # a one-prompt PASS record with no FAIL partner: the hero falls back to counts
        tail = "throughput comes from separate benchmark sessions, so this is not a like-for-like speed ranking."
        fallback = build_site.hero_html([qwen, self.full])
        self.assertIn("2 passed every probe and 0 failed. Every record ran the same 12 cases under different protocols "
                      "(pass^3 · temp=default, 1-prompt · temp=0), so pass counts are compared within a protocol; " + tail,
                      pass_pow_k_hero_copy(fallback))
        self.assertEqual(pass_pow_k_held(fallback)["Probes"], "1 by pass^3, 1 by 12-case harness")
        self.assertEqual(pass_pow_k_held(fallback)["Records"], "2")
        self.assertIn("under different protocols (1-prompt · temp=0, 1-prompt · temp=0.7), so pass counts are compared "
                      "within a protocol; " + tail, pass_pow_k_hero_copy(build_site.hero_html([qwen, self.temp07])))
        self.assertIn("Every record ran the same 12-case harness, so pass counts are comparable; " + tail,
                      pass_pow_k_hero_copy(build_site.hero_html([qwen, self.temp10])))
        self.assertIn(" Probe counts differ between records, so this is an initial investigation and not a like-for-like ranking.",
                      pass_pow_k_hero_copy(build_site.hero_html([qwen, self.hand])))
        # the live Qwen4 uncensored seed is a pass^3 record: next to a pass^3 fixture the table runs one protocol
        live = build_site.hero_html([self.seeds[SEED_SLUGS[2]], self.full])
        self.assertIn("Every record ran the same 12 cases under pass^3, so pass counts are comparable; " + tail,
                      pass_pow_k_hero_copy(live))
        self.assertEqual(pass_pow_k_held(live)["Probes"], "2 by pass^3")

    def test_llms_txt_compares_whatever_the_mix_allows(self):
        seeds = build_site.render_llms_txt(self.seeds_only, SITE_URL)
        self.assertIn("Every record ran the same 12-case harness, so probe pass counts are directly comparable; throughput "
                      "comes from separate benchmark sessions, so the table is not a like-for-like speed ranking.", seeds)
        self.assertNotIn("under different protocols", seeds)
        self.assertNotIn("pass^k rate", seeds)
        self.assertEqual(seeds.count("measurement_mode=12case-harness; protocol: 1-prompt · temp=0; probes run:"), 7)
        mixed = build_site.render_llms_txt(self.mixed, SITE_URL)
        self.assertIn("Records ran the same 12 cases under different protocols (pass^3 · temp=default, 1-prompt · temp=0), "
                      "so pass counts are compared within a protocol and not across;", mixed)
        self.assertNotIn("pass counts are directly comparable", mixed)
        only = build_site.render_llms_txt(self.pass_pow_k_only, SITE_URL)
        self.assertIn("Every record ran the same 12 cases under pass^3 (3 everyday phrasings per case at the server's default "
                      "temperature, a case passing only when all pass), so probe pass counts are directly comparable;", only)
        hand = build_site.render_llms_txt(self.seeds_only + [self.hand], SITE_URL)
        self.assertIn("Records use different probe counts (12-case harness versus hand-run probes), so they are not "
                      "a like-for-like ranking.", hand)
        # the methodology sentence is spelled out whatever the mix, so the baseline is named even on a legacy-only site
        for text in (seeds, mixed, only, hand):
            self.assertIn(PASS_POW_K_LLMS_METHODOLOGY, text)


# ----------------------------------------------------------------------------------------------
# G. The hero stays honest across protocols
# ----------------------------------------------------------------------------------------------
class ProtocolHeroTests(PassPowKSiteTestBase):
    ATOMICCHAT, V7, V13 = SEED_SLUGS[0], SEED_SLUGS[1], SEED_SLUGS[3]
    #: the pass^3 copy of the AtomicChat record, spelled so that it sorts before the seed's own slug
    COPY_SLUG = "muse-glimmer-15-atomicchat-pass3-splash190-m5pro"
    LATER_COPY_SLUG = SEED_SLUGS[0] + "-pass3"  # the same copy, spelled so that it sorts after the seed's slug
    PROTOCOL_SENTENCE = "Probes ran as %s for the passing build and as %s for the failing one." % (PASS_POW_K_TAG, ONE_PROMPT_TAG)
    MEASURED = (' Under <code>tool_choice="auto"</code>, one build passed 12/12 probes while the other passed 2/12 '
                "and parsed 0 of 9 tool calls.")
    LEGACY_COPY = "Same base model, same Splash 1.9.0 engine, same Mac." + MEASURED
    MIXED_COPY = "Same base model, same Splash 1.9.0 engine, same Mac. " + PROTOCOL_SENTENCE + MEASURED
    MIXED_PROBES = "pass^3 for the passing build, 12-case harness for the failing one"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # the committed AtomicChat seed is itself a pass^3 record; the v1 one-prompt record it replaced is the baseline
        cls.atomicchat, cls.v7, cls.v13 = cls.seeds[cls.ATOMICCHAT], cls.seeds[cls.V7], cls.seeds[cls.V13]
        cls.legacy_atomicchat = cls.legacy_seeds[cls.ATOMICCHAT]
        tested = {"tested_at": cls.atomicchat["tested_at"]}  # a drop-in for the seed: same test date, same place in the order
        cls.copy = make_pass_pow_k_record(cls.COPY_SLUG, like=cls.atomicchat, **tested)
        cls.later_copy = make_pass_pow_k_record(cls.LATER_COPY_SLUG, like=cls.atomicchat, **tested)
        cls.replacement = make_pass_pow_k_record(cls.ATOMICCHAT, like=cls.atomicchat, **tested)
        cls.live_out = Path(cls.workspace.name) / "committed-site"
        build_site.build(str(DATA_DIR), str(cls.live_out), SITE_URL)  # the seven seeds as committed, read in place
        _data, cls.legacy_out = cls.build_records("hero-legacy", legacy=True)  # the seven as one-prompt records
        _data, cls.mixed_out = cls.build_records("hero-mixed", [cls.copy])
        _data, cls.replaced_out = cls.build_records("hero-replaced", [cls.replacement], drop=[cls.ATOMICCHAT])
        _data, cls.tie_out = cls.build_records("hero-tie", [cls.later_copy])
        _data, cls.legacy_tie_out = cls.build_records("hero-legacy-tie", [cls.later_copy], legacy=True)

    @classmethod
    def fix_line(cls):
        return "V13 @6c732bc1 passed 12/12 in 3 of 3 runs, identical chat template SHA256 %s" % cls.v13["chat_template_sha256"]

    def assert_v7_to_v13_story(self, index, slug):
        """The headline pair is the AtomicChat build ``slug`` against the V7 failure, with V13 as the verified fix."""
        self.assertIn('<h1 id="hero-title"><span class="h-k">Coding tok/s, OBLITERATUS build</span>87 tok/s &#8800;<br>usable agent</h1>', index)
        self.assertIn('<span class="drop" data-pair="%s %s" style="--v:87;top:12.5%%;height:75%%"></span>' % (slug, self.V7), index)
        self.assertIn('<p class="same" data-pair="%s %s" style="--v:87;top:43.75%%">Same base model, engine, quant and Mac</p>'
                      % (slug, self.V7), index)
        held = pass_pow_k_held(index)
        self.assertEqual(list(held), ["Model", "Machine", "Engine", "Quant", "Probes", "Fix verified", "Scope"])
        self.assertEqual((held["Model"], held["Quant"]), ("Muse Glimmer 1.5 30B", "Q4_K_M"))
        self.assertEqual(held["Fix verified"], self.fix_line())
        self.assertIn("<dd>%s</dd>" % self.fix_line(), index)  # the Fix verified line naming V13 is still rendered

    def test_the_pass_pow_k_copy_shares_the_build_identity_with_the_seed(self):
        for key in PASS_POW_K_IDENTITY_KEYS:
            self.assertEqual(self.copy[key], self.atomicchat[key], key)
        self.assertEqual(self.copy["tested_at"], self.atomicchat["tested_at"])
        self.assertNotEqual(self.copy["slug"], self.atomicchat["slug"])
        self.assertEqual((self.copy["measurement_mode"], self.copy["trials_per_case"]), ("12case-pass-pow-k", 3))

    def test_pick_story_pairs_the_pass_pow_k_copy_with_the_v7_failure(self):
        good, bad = build_site.pick_story(list(self.seeds.values()) + [self.copy])
        self.assertEqual((good["slug"], bad["slug"]), (self.COPY_SLUG, self.V7))

    def test_hero_copy_and_held_rows_name_both_protocols(self):
        self.assertEqual(build_site.hero_copy(self.copy, self.v7), self.MIXED_COPY)
        self.assertEqual(build_site.hero_copy(self.atomicchat, self.v7), self.MIXED_COPY)  # the live seed runs pass^3 too
        self.assertEqual(build_site.hero_copy(self.legacy_atomicchat, self.v7), self.LEGACY_COPY)  # one protocol: no protocol sentence
        self.assertEqual(dict(build_site.held_rows(self.copy, self.v7))["Probes"], self.MIXED_PROBES)
        self.assertNotIn("Fix verified", dict(build_site.held_rows(self.copy, self.v7)))  # only with a record that proves the fix
        rows = dict(build_site.held_rows(self.copy, self.v7, self.v13))
        self.assertEqual((rows["Probes"], rows["Fix verified"]), (self.MIXED_PROBES, self.fix_line()))
        self.assertEqual(dict(build_site.held_rows(self.legacy_atomicchat, self.v7))["Probes"], "12-case harness for both builds")

    def test_seeds_plus_the_copy_keep_the_v7_to_v13_story_and_name_both_protocols(self):
        index = self.read(self.mixed_out, "index.html")
        self.assert_v7_to_v13_story(index, self.COPY_SLUG)
        self.assertEqual(pass_pow_k_hero_copy(index), self.MIXED_COPY)
        self.assertEqual(pass_pow_k_held(index)["Probes"], self.MIXED_PROBES)
        self.assertEqual(pass_pow_k_tags(pass_pow_k_row(index, self.COPY_SLUG)), [PASS_POW_K_TAG])
        self.assertEqual(pass_pow_k_tags(pass_pow_k_row(index, self.ATOMICCHAT)), [PASS_POW_K_TAG])  # the live seed
        self.assertEqual(pass_pow_k_tags(pass_pow_k_row(index, self.V7)), [ONE_PROMPT_TAG])
        titles = pass_pow_k_plot_titles(index)
        for slug in (self.COPY_SLUG, self.ATOMICCHAT):
            self.assertTrue(titles[slug].endswith("probes passed under tool_choice=auto (%s)" % PASS_POW_K_TAG), slug)
        self.assertTrue(titles[self.V7].endswith("probes passed under tool_choice=auto"))
        # the copy ties with the seed on date and harmonic mean, so the slug decides: it comes right before the seed,
        # which sits third: the oMLX 0.8.9 record of 2026-12-24 and Qwen4 uncensored (101.9) sort ahead of it
        self.assertEqual(pass_pow_k_row_slugs(index), EXPECTED_SORTED_SLUGS[:2] + [self.COPY_SLUG] + EXPECTED_SORTED_SLUGS[2:])
        self.assert_page_well_formed(self.mixed_out / "index.html", "index.html")

    def test_replacing_the_legacy_record_by_its_pass_pow_k_run_keeps_the_story(self):
        """The brief's target layout: real pass^k records next to the archived 12-case-harness V7 and V13 records."""
        index = self.read(self.replaced_out, "index.html")
        self.assert_v7_to_v13_story(index, self.ATOMICCHAT)
        self.assertEqual(pass_pow_k_hero_copy(index), self.MIXED_COPY)
        self.assertEqual(pass_pow_k_held(index)["Probes"], self.MIXED_PROBES)
        self.assertEqual(pass_pow_k_row_slugs(index), EXPECTED_SORTED_SLUGS)  # the display order is unchanged
        self.assertEqual(pass_pow_k_tags(pass_pow_k_row(index, self.ATOMICCHAT)), [PASS_POW_K_TAG])
        models = json.loads(self.read(self.replaced_out, "data.json"))["models"]
        self.assertEqual([record["slug"] for record in build_site.pick_story(models)], [self.ATOMICCHAT, self.V7])

    def test_when_the_copy_ties_with_the_legacy_seed_the_hero_still_describes_the_pair_it_shows(self):
        """Two equal PASS records of one build tie in pick_story, and the tie goes to the lower slug: on a one-prompt
        table, a copy whose slug sorts after the seed's leaves the legacy record in the hero. The hero then describes
        that legacy pair, which ran one protocol, so it must not borrow the copy's protocol; the copy is still tagged
        in the table."""
        good, bad = build_site.pick_story(list(self.legacy_seeds.values()) + [self.later_copy])
        self.assertEqual((good["slug"], bad["slug"]), (self.ATOMICCHAT, self.V7))
        index = self.read(self.legacy_tie_out, "index.html")
        self.assert_v7_to_v13_story(index, self.ATOMICCHAT)
        self.assertEqual(pass_pow_k_hero_copy(index), self.LEGACY_COPY)
        self.assertEqual(pass_pow_k_held(index)["Probes"], "12-case harness for both builds")
        self.assertNotIn("Probes ran as", index)
        self.assertEqual(pass_pow_k_tags(pass_pow_k_row(index, self.ATOMICCHAT)), [ONE_PROMPT_TAG])
        self.assertEqual(pass_pow_k_tags(pass_pow_k_row(index, self.LATER_COPY_SLUG)), [PASS_POW_K_TAG])

    def test_when_the_copy_ties_with_the_committed_seed_the_hero_names_the_seed_it_shows(self):
        """The same tie on the committed seeds: the pass^3 seed stays in the hero with its own protocol, and the copy
        is still tagged in the table right after it."""
        good, bad = build_site.pick_story(list(self.seeds.values()) + [self.later_copy])
        self.assertEqual((good["slug"], bad["slug"]), (self.ATOMICCHAT, self.V7))
        index = self.read(self.tie_out, "index.html")
        self.assert_v7_to_v13_story(index, self.ATOMICCHAT)
        self.assertEqual(pass_pow_k_hero_copy(index), self.MIXED_COPY)
        self.assertEqual(pass_pow_k_held(index)["Probes"], self.MIXED_PROBES)
        self.assertEqual(pass_pow_k_tags(pass_pow_k_row(index, self.LATER_COPY_SLUG)), [PASS_POW_K_TAG])
        self.assertEqual(pass_pow_k_row_slugs(index), EXPECTED_SORTED_SLUGS[:3] + [self.LATER_COPY_SLUG] + EXPECTED_SORTED_SLUGS[3:])

    def test_a_pure_one_prompt_table_keeps_the_unchanged_hero(self):
        """The seven records as the v1 harness wrote them: one protocol, so the hero says nothing about protocols.
        (Their diagnosis prose still describes the live pass^3 runs it was written for.)"""
        index = self.read(self.legacy_out, "index.html")
        self.assert_v7_to_v13_story(index, self.ATOMICCHAT)
        self.assertEqual(pass_pow_k_hero_copy(index), self.LEGACY_COPY)
        self.assertEqual(pass_pow_k_held(index)["Probes"], "12-case harness for both builds")
        hero = index[index.index('<section class="hero"'):index.index('<section id="leaderboard"')]
        self.assertNotIn("Probes ran as", hero)
        self.assertNotIn("pass^3", hero)
        self.assertNotIn("pass^3", index[index.index('<section id="methodology"'):])  # nor does the methodology

    def test_the_committed_seeds_show_the_mixed_protocol_hero(self):
        """The seeds as committed (five pass^3 records, two archived one-prompt baselines), built in place: the
        AtomicChat seed is the passing build, so the hero names the protocol of each build."""
        index = self.read(self.live_out, "index.html")
        self.assert_v7_to_v13_story(index, self.ATOMICCHAT)
        self.assertEqual(pass_pow_k_hero_copy(index), self.MIXED_COPY)
        self.assertEqual(pass_pow_k_held(index)["Probes"], self.MIXED_PROBES)
        self.assertEqual(pass_pow_k_row_slugs(index), EXPECTED_SORTED_SLUGS)

    def test_two_one_prompt_temperatures_are_two_protocols_in_the_hero(self):
        # spelled to sort before the seed's slug, so it wins the otherwise even tie in pick_story
        warm = make_pass_pow_k_record("muse-glimmer-15-atomicchat-1prompt-temp07-splash190-m5pro", like=self.atomicchat,
                                      trials=1, temperature=0.7, tested_at=self.atomicchat["tested_at"])
        good, bad = build_site.pick_story(list(self.seeds.values()) + [warm])
        self.assertEqual((good["slug"], bad["slug"]), (warm["slug"], self.V7))
        self.assertEqual((warm["measurement_mode"], bad["measurement_mode"]), ("12case-harness", "12case-harness"))
        self.assertEqual((build_site.protocol_tag(warm), build_site.protocol_tag(bad)), (ONE_PROMPT_TEMP07_TAG, ONE_PROMPT_TAG))
        self.assertEqual(build_site.hero_copy(warm, self.v7),
                         "Same base model, same Splash 1.9.0 engine, same Mac. Probes ran as 1-prompt · temp=0.7 for the "
                         "passing build and as 1-prompt · temp=0 for the failing one." + self.MEASURED)
        rows = dict(build_site.held_rows(warm, self.v7, self.v13))
        self.assertRegex(rows["Probes"], r"^.+ for the passing build, .+ for the failing one$")  # never "for both builds"
        self.assertEqual(rows["Fix verified"], self.fix_line())


# ----------------------------------------------------------------------------------------------
# H. The plot: a pass^k point says so, a one-prompt point is unchanged
# ----------------------------------------------------------------------------------------------
class ProtocolPlotTests(PassPowKSiteTestBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # the committed AtomicChat seed is a pass^3 record; its v1 one-prompt record is the unchanged point here
        cls.atomicchat, cls.v7 = cls.seeds[SEED_SLUGS[0]], cls.seeds[SEED_SLUGS[1]]
        cls.legacy_atomicchat = cls.legacy_seeds[SEED_SLUGS[0]]
        cls.copy = make_pass_pow_k_record("muse-glimmer-15-atomicchat-pass3-splash190-m5pro", like=cls.atomicchat,
                                          tested_at=cls.atomicchat["tested_at"])
        cls.plot = build_site.plot_html([cls.copy, cls.legacy_atomicchat, cls.v7])
        cls.alt = html.unescape(re.search(r'<span class="vh">\. Plotted: (.*?)</span>', cls.plot).group(1))

    def test_a_pass_pow_k_point_carries_its_tag_in_the_title_and_the_alt_text(self):
        titles = pass_pow_k_plot_titles(self.plot)
        self.assertEqual(sorted(titles), sorted([self.copy["slug"], self.atomicchat["slug"], self.v7["slug"]]))
        name = self.atomicchat["display_name"]  # the copy is the same build, measured under pass^3
        self.assertEqual(titles[self.copy["slug"]], html.escape(
            "%s: 86.2 coding tok/s, 12 of 12 probes passed under tool_choice=auto (%s)" % (name, PASS_POW_K_TAG), quote=True))
        self.assertIn("%s: 86.2 coding tok/s, 12 of 12 probes passed (%s);" % (name, PASS_POW_K_TAG), self.alt)
        self.assertEqual(self.alt.count("(%s)" % PASS_POW_K_TAG), 1)
        # the visible label stays the short one: the tag lives in the tooltip and the table row
        self.assertRegex(self.plot, r'<p class="lbl [a-z]+" data-slug="%s" style="--v:86.2;top:12.50%%"><b>12 of 12</b>AtomicChat, 86.2</p>'
                         % self.copy["slug"])

    def test_one_prompt_points_are_unchanged(self):
        titles = pass_pow_k_plot_titles(self.plot)
        for record, passed in ((self.legacy_atomicchat, 12), (self.v7, 2)):
            speed = build_site.display(record["metrics"]["coding_tok_s"], "coding_tok_s")
            self.assertEqual(titles[record["slug"]], html.escape(
                "%s: %s coding tok/s, %d of 12 probes passed under tool_choice=auto" % (record["display_name"], speed, passed),
                quote=True), record["slug"])

    def test_the_committed_plot_tags_the_pass_pow_k_seeds_and_not_the_archived_baseline(self):
        """Of the four plotted committed records, AtomicChat, Qwen4 uncensored and the oMLX 0.8.9 Muse Glimmer record are
        live pass^3 records and V7 the archived one-prompt baseline."""
        titles = pass_pow_k_plot_titles(build_site.plot_html(list(self.seeds.values())))
        self.assertEqual(sorted(titles), sorted(PLOTTED_SLUGS))
        for slug in (SEED_SLUGS[0], SEED_SLUGS[2], SEED_SLUGS[6]):
            self.assertTrue(titles[slug].endswith("probes passed under tool_choice=auto (%s)" % PASS_POW_K_TAG), titles[slug])
        self.assertTrue(titles[self.v7["slug"]].endswith("probes passed under tool_choice=auto"), titles[self.v7["slug"]])
        self.assertNotIn("temp=", titles[self.v7["slug"]])


# ----------------------------------------------------------------------------------------------
# I. The helpers behind the protocol copy
# ----------------------------------------------------------------------------------------------
class ProtocolHelperTests(PassPowKSiteTestBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # the committed AtomicChat seed is a pass^3 record: its v1 one-prompt record is the "seed" of these helpers
        cls.seed = cls.legacy_seeds[SEED_SLUGS[0]]
        cls.full, cls.enum, cls.leak = (pass_pow_k_fixture(name) for name in ("full", "enum", "leak"))
        cls.all_fail = pass_pow_k_fixture("all_fail")
        cls.temp07, cls.temp10 = pass_pow_k_fixture("temp07"), pass_pow_k_fixture("temp10")
        cls.k5, cls.pass3temp07 = pass_pow_k_fixture("k5"), pass_pow_k_fixture("pass3temp07")
        cls.hand = make_hand_run_record(cls.seeds[SEED_SLUGS[5]], "fixture-hand-run")  # from the live pass^3 seed
        cls.enum_case = CASE_IDS.index("enum_strict")

    def test_the_committed_seeds_read_as_their_own_protocol(self):
        """Five live pass^3 records and two archived one-prompt baselines, each read off its own fields."""
        for slug in PASS_POW_K_FULL_PASS_SLUGS:  # the four 12/12 records: no contrast tag
            record = self.seeds[slug]
            self.assertEqual(build_site.probe_protocol(record), (3, "default"), slug)
            self.assertEqual(build_site.protocol_tag(record), PASS_POW_K_TAG, slug)
            self.assertEqual(build_site.protocol_text(record),
                             "pass^3 (3 phrasings per case, server default temperature): a case passes only when all 3 pass", slug)
            self.assertEqual(build_site.trial_tally(record), (36, 36), slug)
            self.assertEqual(build_site.trial_tally_text(record["cases"][0]), "3/3", slug)
            self.assertIsNone(build_site.trial_contrast(record), slug)
            self.assertEqual(build_site.protocol_badge(record), '<span class="tag">%s</span>' % PASS_POW_K_TAG, slug)
        inkling = self.seeds[SEED_SLUGS[5]]
        self.assertEqual(build_site.trial_tally(inkling), (35, 36))
        self.assertEqual(build_site.trial_tally_text(inkling["cases"][1]), "2/3")
        self.assertEqual(build_site.protocol_badge(inkling),
                         '<span class="tag">pass^3 · temp=default</span><span class="tag tag-t">35 of 36 trials passed (97.2%)</span>')
        for slug in LEGACY_SLUGS:
            record = self.seeds[slug]
            self.assertEqual(build_site.probe_protocol(record), (1, 0.0), slug)
            self.assertEqual(build_site.protocol_tag(record), ONE_PROMPT_TAG, slug)
            self.assertEqual(build_site.trial_tally(record), (0, 0), slug)

    def test_a_hand_run_record_carries_no_harness_protocol(self):
        """The hand-run fixture is cut from the live pass^3 Inkling seed and must not inherit its protocol."""
        self.assertEqual((self.hand["measurement_mode"], self.hand["total_cases"], len(self.hand["cases"])),
                         ("manual-verified-probe", 1, 1))
        self.assertEqual(build_site.protocol_tag(self.hand), HAND_RUN_TAG)
        self.assertEqual(build_site.probe_protocol(self.hand), (1, 0.0))
        for key in PASS_POW_KEYS:
            self.assertNotIn(key, self.hand, key)
        for key in TRIAL_KEYS:
            self.assertNotIn(key, self.hand["cases"][0], key)
        self.assertEqual(build_site.trial_tally(self.hand), (0, 0))
        self.assertIsNone(build_site.validate_result(self.hand, "hand.json"))

    def test_probe_protocol_defaults_to_one_prompt_at_temperature_zero(self):
        self.assertEqual(build_site.probe_protocol({}), (1, 0.0))
        self.assertEqual(build_site.probe_protocol(self.seed), (1, 0.0))
        self.assertEqual(build_site.probe_protocol(self.temp10), (1, 0.0))
        self.assertEqual(build_site.probe_protocol(self.hand), (1, 0.0))
        self.assertEqual(build_site.probe_protocol(self.temp07), (1, 0.7))
        self.assertEqual(build_site.probe_protocol(self.full), (3, "default"))
        self.assertEqual(build_site.probe_protocol(self.pass3temp07), (3, 0.7))
        self.assertEqual(build_site.probe_protocol(self.k5), (5, "default"))
        self.assertEqual(build_site.probe_protocol({"trials_per_case": 3, "temperature_mode": 0}), (3, 0))

    def test_protocol_tag(self):
        self.assertEqual(build_site.protocol_tag(self.seed), ONE_PROMPT_TAG)
        self.assertEqual(build_site.protocol_tag(self.temp10), ONE_PROMPT_TAG)
        self.assertEqual(build_site.protocol_tag(self.temp07), ONE_PROMPT_TEMP07_TAG)
        self.assertEqual(build_site.protocol_tag(self.full), PASS_POW_K_TAG)
        self.assertEqual(build_site.protocol_tag(self.enum), PASS_POW_K_TAG)  # the tag names the protocol, not the result
        self.assertEqual(build_site.protocol_tag(self.pass3temp07), PASS_POW_K_TEMP07_TAG)
        self.assertEqual(build_site.protocol_tag(self.k5), PASS_POW_K5_TAG)
        self.assertEqual(build_site.protocol_tag(dict(self.full, temperature_mode=0)), "pass^3 · temp=0")
        self.assertEqual(build_site.protocol_tag(self.hand), HAND_RUN_TAG)

    def test_protocol_text(self):
        self.assertEqual(build_site.protocol_text(self.seed), "1-prompt deterministic (temperature=0)")
        self.assertEqual(build_site.protocol_text(self.temp10), "1-prompt deterministic (temperature=0)")
        self.assertEqual(build_site.protocol_text(self.temp07), "1-prompt (temperature=0.7)")
        self.assertEqual(build_site.protocol_text(self.full),
                         "pass^3 (3 phrasings per case, server default temperature): a case passes only when all 3 pass")
        self.assertEqual(build_site.protocol_text(self.enum),
                         "pass^3 (3 phrasings per case, server default temperature): a case passes only when all 3 pass")
        self.assertEqual(build_site.protocol_text(self.pass3temp07),
                         "pass^3 (3 phrasings per case, temperature=0.7): a case passes only when all 3 pass")
        self.assertEqual(build_site.protocol_text(dict(self.full, temperature_mode=0)),
                         "pass^3 (3 phrasings per case, temperature=0): a case passes only when all 3 pass")
        self.assertEqual(build_site.protocol_text(self.hand), "Hand-run probes, not the harness")

    def test_temperature_text(self):
        self.assertEqual(build_site.temperature_text(0.0), "0")
        self.assertEqual(build_site.temperature_text(0), "0")
        self.assertEqual(build_site.temperature_text(0.7), "0.7")
        self.assertEqual(build_site.temperature_text(1.0), "1")
        self.assertEqual(build_site.temperature_text(1.25), "1.25")
        self.assertEqual(build_site.temperature_text("default"), "default")

    def test_trial_tally(self):
        self.assertEqual(build_site.trial_tally({}), (0, 0))
        self.assertEqual(build_site.trial_tally(self.seed), (0, 0))  # a one-prompt record counts no trials
        self.assertEqual(build_site.trial_tally(self.temp07), (0, 0))
        self.assertEqual(build_site.trial_tally(self.hand), (0, 0))
        self.assertEqual(build_site.trial_tally(self.full), (36, 36))
        self.assertEqual(build_site.trial_tally(self.enum), (35, 36))
        self.assertEqual(build_site.trial_tally(self.leak), (33, 34))  # the canary's single forced replay counts once

    def test_trial_contrast(self):
        self.assertEqual(build_site.trial_contrast(self.enum), "35 of 36 trials passed (97.2%)")
        self.assertEqual(build_site.trial_contrast(self.leak), "33 of 34 trials passed (97.1%)")
        self.assertIsNone(build_site.trial_contrast(self.full))  # the two rates agree
        self.assertIsNone(build_site.trial_contrast(self.all_fail))  # one case at 0 of 3: 11 of 12 and 33 of 36 are both 91.7%
        self.assertIsNone(build_site.trial_contrast(self.seed))  # fewer than two trials counted
        self.assertIsNone(build_site.trial_contrast(self.temp07))
        self.assertIsNone(build_site.trial_contrast({}))
        # the sentence reports the counted tally next to the recorded rate
        self.assertEqual(build_site.trial_contrast(dict(self.enum, single_trial_pass_rate=50.0)), "35 of 36 trials passed (50.0%)")
        # the rates are optional in the file: a record without them is read off its counted trials
        without = {k: v for k, v in self.enum.items() if k != "single_trial_pass_rate"}
        self.assertEqual(build_site.trial_contrast(without), "35 of 36 trials passed (97.2%)")
        without.pop("pass_pow_k_rate")
        self.assertEqual(build_site.trial_contrast(without), "35 of 36 trials passed (97.2%)")
        self.assertEqual(build_site.single_trial_rate({}), None)
        self.assertEqual(build_site.pass_pow_k_rate({}), None)

    def test_trial_tally_text(self):
        self.assertEqual(build_site.trial_tally_text({"trials_passed": 2, "trials_total": 3}), "2/3")
        self.assertEqual(build_site.trial_tally_text({"trials_passed": 3, "trials_total": 3}), "3/3")
        self.assertEqual(build_site.trial_tally_text({"trials_passed": 0, "trials_total": 1}), "0/1")
        for case in ({}, {"trials_passed": 3}, {"trials_total": 3}, {"trials_passed": "3", "trials_total": 3},
                     {"trials_passed": 0, "trials_total": 0}, self.seed["cases"][0]):
            self.assertEqual(build_site.trial_tally_text(case), "", case)

    def test_protocol_badge(self):
        self.assertEqual(build_site.protocol_badge(self.seed), '<span class="tag">1-prompt · temp=0</span>')
        self.assertEqual(build_site.protocol_badge(self.temp07), '<span class="tag">1-prompt · temp=0.7</span>')
        self.assertEqual(build_site.protocol_badge(self.full), '<span class="tag">pass^3 · temp=default</span>')
        self.assertEqual(build_site.protocol_badge(self.enum),
                         '<span class="tag">pass^3 · temp=default</span><span class="tag tag-t">35 of 36 trials passed (97.2%)</span>')
        self.assertEqual(build_site.protocol_badge(self.hand), '<span class="tag">hand-run</span>')

    def test_join_and(self):
        self.assertEqual(build_site._join_and([]), "")
        self.assertEqual(build_site._join_and(["a"]), "a")
        self.assertEqual(build_site._join_and(["a", "b"]), "a and b")
        self.assertEqual(build_site._join_and(["a", "b", "c"]), "a, b and c")
        self.assertEqual(build_site._join_and(["a", "b", "c", "d"]), "a, b, c and d")

    def test_known_case_keys_cover_the_trial_summary(self):
        known = build_site._case_known_keys()
        for key in CASE_KEYS + ("trials_passed", "trials_total", "trial_results", "raw_content_preview", "skipped_auto_passed"):
            self.assertIn(key, known, key)
        self.assertNotIn("auto_reason", known)  # printed as an extra: how a forced canary explains why auto needed it

    def test_case_note_hides_the_pass_pow_k_bookkeeping(self):
        passed = self.full["cases"][self.enum_case]
        self.assertEqual(build_site.case_note(passed), "")  # "ok (3/3)" is a tally, not a note
        self.assertEqual(build_site.case_note(passed, with_tokens=True),
                         "%s prompt, %s completion tokens" % (passed["prompt_tokens"], passed["completion_tokens"]))
        self.assertEqual(build_site.case_note(self.seed["cases"][self.enum_case]), "")  # a legacy "ok"
        failed = self.enum["cases"][self.enum_case]
        self.assertEqual(build_site.case_note(failed), html.escape(failed["reason"], quote=True))
        self.assertNotIn("trials_passed=", build_site.case_note(failed, with_tokens=True))
        self.assertNotIn("trials_total=", build_site.case_note(failed, with_tokens=True))
        self.assertNotIn("trial_results=", build_site.case_note(failed, with_tokens=True))
        self.assertNotIn("raw_content_preview=", build_site.case_note(failed, with_tokens=True))
        canary = self.leak["cases"][-1]
        self.assertEqual(build_site.case_note(canary),
                         '<span class="case-x">forced_fallback_passed=yes; auto_reason=%s</span>' % html.escape(canary["auto_reason"], quote=True))
        self.assertEqual(build_site.case_note(dict(passed, reason="ok but slow")), "ok but slow")  # a real reason is kept
        self.assertEqual(build_site.case_note(dict(passed, reason="ok (3/3)")), "")
        self.assertEqual(build_site.case_note(dict(self.full["cases"][0], note="leading zero kept")), "leading zero kept")


# ----------------------------------------------------------------------------------------------
# J. The stylesheet the generator emits
# ----------------------------------------------------------------------------------------------
class ProtocolCssTests(NoNetworkTestCase):
    def test_protocol_tag_spans_the_probes_cell_and_truncates_instead_of_overflowing(self):
        tag = rule_declarations(build_site.STYLE_CSS, ".tag")
        for declaration in ("grid-column: 1 / -1;", "min-width: 0;", "max-width: 100%;", "white-space: nowrap;",
                            "overflow: hidden;", "text-overflow: ellipsis;"):
            self.assertIn(declaration, tag, declaration)
        contrast = rule_declarations(build_site.STYLE_CSS, ".tag-t")
        self.assertIn("font-weight: 600;", contrast)
        self.assertIn("color: var(--ink2);", contrast)

    def test_trial_lists_wrap_inside_their_cell(self):
        item = rule_declarations(build_site.STYLE_CSS, ".trials li")
        for declaration in ("overflow-wrap: anywhere;", "min-width: 0;"):
            self.assertIn(declaration, item, declaration)
        for selector in (".trials", "pre.raw"):
            for declaration in ("max-width: 100%;", "min-width: 0;"):
                self.assertIn(declaration, rule_declarations(build_site.STYLE_CSS, selector), "%s: %s" % (selector, declaration))
        self.assertIn("overflow-wrap: anywhere;", rule_declarations(build_site.STYLE_CSS, "pre.raw"))

    def test_probes_cell_and_trial_tally_rules(self):
        cell = rule_declarations(build_site.STYLE_CSS, ".pb")
        self.assertIn("grid-template-columns: 84px minmax(0, 1fr);", cell)
        # the cell keeps its 10px column gap and gains a row gap, so the tag sits under the verdict on its own row
        self.assertRegex(cell, r"gap: [0-9.]+px 10px;")
        self.assertIn("grid-column: 1 / -1;", rule_declarations(build_site.STYLE_CSS, ".tag"))
        tally = rule_declarations(build_site.STYLE_CSS, ".trl")
        self.assertIn("display: block;", tally)  # the tally goes under the verdict, inside the cell

    def test_mobile_overflow_guards_still_hold(self):
        assert_mobile_overflow_guards(self, build_site.STYLE_CSS)

    def test_stylesheet_and_script_have_no_em_dash_and_load_nothing_external(self):
        for text, name in ((build_site.STYLE_CSS, "STYLE_CSS"), (build_site.APP_JS, "APP_JS")):
            self.assertNotIn("\u2014", text, name)
        css = build_site.STYLE_CSS
        self.assertNotIn("&mdash;", css)
        self.assertNotRegex(css, r"@import|url\(\s*['\"]?https?://")
        self.assertIn("No external resources.", css.splitlines()[0])


# ----------------------------------------------------------------------------------------------
# K. re.split takes maxsplit by keyword: no DeprecationWarning on Python 3.13 and later
# ----------------------------------------------------------------------------------------------
class QuantBaseDeprecationTests(NoNetworkTestCase):
    def test_quant_base_splits_with_the_keyword_form_of_maxsplit(self):
        import ast
        import inspect
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            self.assertEqual(build_site._quant_base("Q4_K_M + mmproj-BF16"), "Q4_K_M")
            self.assertEqual(build_site._quant_base("Q4_K_M (language-only probe; 2026-12-20 speed with mmproj-BF16)"), "Q4_K_M")
            self.assertEqual(build_site._quant_base("oQ4e-mtp + qwen4_ple_ssd_offload=true"), "oQ4e-mtp")
            self.assertEqual(build_site._quant_base("oQ8"), "oQ8")
        # and the source passes it by keyword, whichever interpreter runs the tests above
        splits = [node for node in ast.walk(ast.parse(inspect.getsource(build_site)))
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "split"
                  and isinstance(node.func.value, ast.Name) and node.func.value.id == "re"]
        self.assertEqual([keyword.arg for call in splits for keyword in call.keywords], ["maxsplit"])


if __name__ == "__main__":
    unittest.main()
