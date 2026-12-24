#!/usr/bin/env python3
"""Static site generator for local-tool-bench (Variant C: Lab Spec Sheet).

Reads validated result records (``data/results/*.json``) and writes a
self-contained static site into the output directory.  Every page is rendered
in full at build time, so crawlers, AI engines and no-JS browsers read 100% of
the content straight from the HTML; ``app.js`` only adds interactivity.

* ``index.html``           hero with the headline finding, the coding-speed
                           against probes-passed scatter plot, filterable rig
                           rows with expandable probe / diagnosis / throughput
                           panels, and the methodology
* ``models/<slug>.html``   one Lab Spec Sheet report per record (JSON-LD
                           Dataset + TechArticle)
* ``data.json``            all records, verbatim, in display order
* ``llms.txt``             plain-text summary for AI search engines
* ``robots.txt`` / ``sitemap.xml``
* ``.nojekyll``            empty marker so GitHub Pages serves ``site/`` as is
* ``style.css`` / ``app.js`` (vanilla, no dependencies, no CDN, light + dark)

Every figure on the site comes from the records; missing values render as
``n/a``.  Verdicts are presented as results for one tested configuration
(model build, quant and engine) under ``tool_choice="auto"``, never as a
verdict on a base model or as a calibrated ranking.  Standard library only;
runs on Python 3.9 and later.

CLI::

    python3 -B bench/build_site.py --data-dir data/results --out-dir site [--site-url URL]

Public API::

    load_results(data_dir) -> list[dict]
    validate_result(rec, path)
    build(data_dir, out_dir, site_url=None) -> list[str]
    main(argv=None) -> int
"""
from __future__ import annotations

import argparse
import datetime
import html
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from functools import cmp_to_key
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0"
SITE_TITLE = "Local Tool Bench"
ORG_NAME = "Local Tool Bench"
DEFAULT_SITE_URL = "https://lazyjoe.github.io/local-tool-bench"
THEME_KEY = "ltb-theme"

VERDICT_RANK = {"PASS": 0, "PARTIAL": 1, "FAIL": 2}
VARIANT_TYPES = ("linear-ablation", "lora-abliterated", "stock-uncensored", "stock")
PLATFORMS = ("apple-silicon", "cuda", "rocm")
#: ``measurement_mode`` values: hand-run probes, the v1 one-prompt harness and the pass^k harness.
HAND_RUN_MODE = "manual-verified-probe"
HARNESS_MODE = "12case-harness"
PASS_POW_K_MODE = "12case-pass-pow-k"
MEASUREMENT_MODES = (HAND_RUN_MODE, HARNESS_MODE, PASS_POW_K_MODE)
SERVER_TEMPERATURE = "default"
#: Micro-tags under a row's pass count, one per protocol a record was measured with.
LEGACY_PROTOCOL_TAG = "1-prompt · temp=0"

# Top-level schema keys, in order.  ``measurement_mode`` and the four protocol fields are optional.
SCHEMA_KEYS = (
    "schema_version", "slug", "tested_at", "model_id", "display_name",
    "variant_type", "engine", "quant", "draft_model", "hardware", "platform",
    "ram_gib", "reasoning_effort", "verdict", "auto_tool_pass_rate",
    "passed_cases", "total_cases", "forced_fallback_passed", "metrics",
    "diagnosis", "source_note", "evidence_url", "cases",
)
STRING_FIELDS = (
    "slug", "tested_at", "model_id", "display_name", "variant_type", "engine",
    "quant", "draft_model", "hardware", "platform", "reasoning_effort",
    "verdict", "diagnosis", "source_note", "evidence_url",
)
CASE_KEYS = ("case_id", "category", "passed", "reason")
CASE_OPTIONAL_INTS = ("latency_ms", "prompt_tokens", "completion_tokens", "trials_passed", "trials_total")
TRIAL_KEYS = ("trial", "prompt", "passed", "reason")
# Optional top-level fields, both absent unless measured: ``repeat_runs`` is how many
# consecutive harness runs gave identical case outcomes, ``chat_template_sha256`` the SHA-256
# (full, or its leading hex) of the GGUF ``tokenizer.chat_template``.
SHA256_MIN_HEX = 8

FIT_RATIO = 0.78
RAM_CHOICES = (16, 24, 32, 64, 128)

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
HEX_RE = re.compile(r"^[0-9a-f]+$")
NULL_CALLS_RE = re.compile(r"tool_calls\s*[=:]\s*(?:none|null|empty|\[\])|no tool_calls", re.I)
EM_DASH = "\u2014"
_ALNUM_LEAD = re.compile(r"[A-Za-z0-9]+")
_ALNUM_TAIL = re.compile(r"[A-Za-z0-9]+$")
_TOKEN_RE = re.compile(r"<\|[^|]*\|>|<[^>]*>|[^<]+")

PLATFORM_LABELS = {"apple-silicon": "Apple Silicon", "cuda": "CUDA", "rocm": "ROCm"}
VARIANT_LABELS = {
    "linear-ablation": "Linear ablation",
    "lora-abliterated": "LoRA abliterated",
    "stock-uncensored": "Stock uncensored",
    "stock": "Stock",
}
METRIC_LABELS = {
    "coding_tok_s": "Coding tok/s",
    "zh_tok_s": "Chinese tok/s",
    "en_tok_s": "English tok/s",
    "long_decode_tok_s": "Long decode tok/s",
    "cold_prefill_tok_s": "Cold prefill tok/s",
    "ttft_s": "TTFT (s)",
    "hmean_tok_s": "HMean tok/s",
    "low_coding_tok_s": "Coding tok/s (low effort)",
    "low_zh_tok_s": "Chinese tok/s (low effort)",
    "long_doc_tokens": "Long doc tokens",
    "dflash2_coding_tok_s": "Coding tok/s (DFlash2)",
    "dflash2_zh_tok_s": "Chinese tok/s (DFlash2)",
    "uncensored_refusals": "Uncensored refusals",
}
# On-screen metric order: (key, label, unit).  Keys missing from a record are skipped.
METRIC_ORDER = (
    ("coding_tok_s", "Coding", "tok/s"),
    ("zh_tok_s", "Chinese", "tok/s"),
    ("en_tok_s", "English", "tok/s"),
    ("long_decode_tok_s", "Long decode", "tok/s"),
    ("hmean_tok_s", "Harmonic mean", "tok/s"),
    ("cold_prefill_tok_s", "Cold prefill", "tok/s"),
    ("ttft_s", "Time to first token", "s"),
    ("low_coding_tok_s", "Coding, low effort", "tok/s"),
    ("low_zh_tok_s", "Chinese, low effort", "tok/s"),
    ("dflash2_coding_tok_s", "Coding, DFlash2 draft", "tok/s"),
    ("dflash2_zh_tok_s", "Chinese, DFlash2 draft", "tok/s"),
    ("long_doc_tokens", "Long document", "tokens"),
)
TOK_S_SUFFIX = "_tok_s"

# The 12 harness cases (number, case_id, category, what it catches).
PROBE_CASES = (
    (1, "single_leading_zero", "single",
     'Leading zero lost ("08:00" coerced to 800 or "8:00"), wrong tool, or invalid arguments'),
    (2, "single_zh_args", "single",
     "Mojibake or dropped tool_calls on a ZH-TW prompt; UTF-8 Chinese labels must survive"),
    (3, "parallel_two_tools", "parallel",
     "Only one call when two tools (weather and time) are needed in the same turn"),
    (4, "multi_turn_roundtrip", "multi_turn",
     "Hallucinated extra tool call after a tool result; the answer must cite the injected result"),
    (5, "enum_strict", "schema", 'Invalid enum member instead of "urgent"'),
    (6, "nested_json_args", "schema",
     "Nested array-of-objects arguments returned as strings, or sets/reps that are not integers"),
    (7, "optional_omitted", "schema", "Fabricated values for optional arguments (tag, limit)"),
    (8, "restraint_math", "restraint",
     "Calling a tool on a plain arithmetic question instead of answering 391"),
    (9, "restraint_chat_zh", "restraint",
     "Calling a tool on plain Chinese chat, or leaking call syntax into the answer"),
    (10, "numeric_types", "numeric",
     'amount returned as a string ("$129.50") instead of the number 129.5'),
    (11, "ambiguous_tool_pick", "selection",
     "Wrong tool chosen out of six; only search_notes may be called"),
    (12, "forced_vs_auto_canary", "canary",
     'Silent break: auto failed but tool_choice="required" still parses; captures the raw snippet'),
)

# Reproducible probe command, exactly as documented in the task brief.
PROBE_CLI = "\n".join([
    "python3 bench/probe_tool_auto.py \\",
    "  --base-url http://127.0.0.1:8888/v1 \\",
    "  --model default-model \\",
    '  --model-id "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M" \\',
    '  --engine "Splash 1.9.0" \\',
    '  --hardware "Apple M5 Pro 64GB (307 GB/s)" \\',
    '  --platform "apple-silicon" \\',
    "  --ram-gib 22.1 \\",
    "  --reasoning-effort low \\",
    "  --key-env LOCAL_MODEL_KEY \\",
    "  --out data/results/<slug>.json",
])

# Scatter plot geometry.  Vertical: 12.5% headroom above "all pass" and below
# "none pass", matching the 12.5% grid pitch.  Horizontal: a "nice" ceiling of
# the fastest coding tok/s, with a little more headroom on narrow screens so a
# label can sit to the right of the story line without crossing it.
PLOT_HEADROOM = 1.18
PLOT_HEADROOM_NARROW = 1.30
PLOT_GRID_TOKENS = 10  # one vertical grid line every 10 tok/s
PLOT_LABEL_MAX = 8  # labels are drawn while at most this many records are plotted
PLOT_MAX_PIPS = 24
SCOPE_TEXT = "This configuration only, not the base model"

ICON_OK = '<svg class="ic" viewBox="0 0 12 12" aria-hidden="true"><path d="M2 6.4l2.7 2.7L10 3.4"/></svg>'
ICON_NO = '<svg class="ic" viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 2.5l7 7M9.5 2.5l-7 7"/></svg>'
CHEV = '<svg class="chev" viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 4.5L6 8l3.5-3.5"/></svg>'


class SchemaError(ValueError):
    """Raised when a result record (or the data directory) is invalid."""


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return _is_number(value) and math.isfinite(value)


def _first_em_dash(value: Any, path: str = "") -> Optional[str]:
    """Field path of the first string containing an em dash, or None."""
    if isinstance(value, str):
        return path if EM_DASH in value else None
    if isinstance(value, dict):
        for key, item in value.items():
            found = _first_em_dash(item, "%s.%s" % (path, key) if path else str(key))
            if found:
                return found
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found = _first_em_dash(item, "%s[%d]" % (path, index))
            if found:
                return found
    return None


def validate_result(rec: Any, path: str = "<record>") -> None:
    """Validate one result record.

    Raises :class:`SchemaError` naming ``path`` and the offending field when a
    required key is missing or a value has the wrong type / enum membership.
    """
    if not isinstance(rec, dict):
        raise SchemaError("%s: record must be a JSON object, got %s" % (path, type(rec).__name__))
    dashed = _first_em_dash(rec)
    if dashed:
        raise SchemaError("%s: field '%s' contains an em dash (U+2014); use '-', ':' or ',' instead"
                          % (path, dashed))
    for key in SCHEMA_KEYS:
        if key not in rec:
            raise SchemaError("%s: missing required field '%s'" % (path, key))
    if rec["schema_version"] != SCHEMA_VERSION:
        raise SchemaError("%s: field 'schema_version' must be %r, got %r"
                          % (path, SCHEMA_VERSION, rec["schema_version"]))
    for key in STRING_FIELDS:
        if not isinstance(rec[key], str):
            raise SchemaError("%s: field '%s' must be a string, got %s"
                              % (path, key, type(rec[key]).__name__))
    if "measurement_mode" in rec and not isinstance(rec["measurement_mode"], str):
        raise SchemaError("%s: field 'measurement_mode' must be a string" % path)
    if rec["variant_type"] not in VARIANT_TYPES:
        raise SchemaError("%s: field 'variant_type' must be one of %s, got %r"
                          % (path, ", ".join(VARIANT_TYPES), rec["variant_type"]))
    if rec["platform"] not in PLATFORMS:
        raise SchemaError("%s: field 'platform' must be one of %s, got %r"
                          % (path, ", ".join(PLATFORMS), rec["platform"]))
    if rec["verdict"] not in VERDICT_RANK:
        raise SchemaError("%s: field 'verdict' must be one of PASS, PARTIAL, FAIL, got %r"
                          % (path, rec["verdict"]))
    if not DATE_RE.match(rec["tested_at"]):
        raise SchemaError("%s: field 'tested_at' must be YYYY-MM-DD, got %r"
                          % (path, rec["tested_at"]))
    try:
        datetime.date(int(rec["tested_at"][:4]), int(rec["tested_at"][5:7]), int(rec["tested_at"][8:10]))
    except ValueError:
        raise SchemaError("%s: field 'tested_at' is not a valid calendar date, got %r"
                          % (path, rec["tested_at"]))
    if not SLUG_RE.match(rec["slug"]):
        raise SchemaError("%s: field 'slug' must be lowercase letters, digits and hyphens, got %r"
                          % (path, rec["slug"]))
    if not rec["display_name"]:
        raise SchemaError("%s: field 'display_name' must not be empty" % path)
    if not rec["model_id"]:
        raise SchemaError("%s: field 'model_id' must not be empty" % path)

    ram = rec["ram_gib"]
    if ram is not None and not (_is_finite_number(ram) and ram >= 0):
        raise SchemaError("%s: field 'ram_gib' must be a non-negative number or null, got %r"
                          % (path, ram))
    rate = rec["auto_tool_pass_rate"]
    if not (_is_finite_number(rate) and 0 <= rate <= 100):
        raise SchemaError("%s: field 'auto_tool_pass_rate' must be a number between 0 and 100, got %r"
                          % (path, rate))
    for key in ("passed_cases", "total_cases"):
        if not (_is_int(rec[key]) and rec[key] >= 0):
            raise SchemaError("%s: field '%s' must be a non-negative integer, got %r"
                              % (path, key, rec[key]))
    if rec["passed_cases"] > rec["total_cases"]:
        raise SchemaError("%s: passed_cases (%d) exceeds total_cases (%d)"
                          % (path, rec["passed_cases"], rec["total_cases"]))
    if rec["forced_fallback_passed"] not in (True, False, None):
        raise SchemaError("%s: field 'forced_fallback_passed' must be true, false or null, got %r"
                          % (path, rec["forced_fallback_passed"]))
    if "repeat_runs" in rec and not (_is_int(rec["repeat_runs"]) and rec["repeat_runs"] >= 1):
        raise SchemaError("%s: field 'repeat_runs' must be a positive integer or absent, got %r"
                          % (path, rec["repeat_runs"]))
    template_sha = rec.get("chat_template_sha256")
    if template_sha is not None and not (
            isinstance(template_sha, str) and SHA256_MIN_HEX <= len(template_sha) <= 64
            and len(template_sha) % 2 == 0 and HEX_RE.match(template_sha)):
        raise SchemaError("%s: field 'chat_template_sha256' must be 8 to 64 lower-case hex characters or null, got %r"
                          % (path, template_sha))

    # Protocol fields (optional: a record without them is a v1 one-prompt run).  A pass^k
    # record must say so in both places, so a row is never tagged with a protocol it did not run.
    trials_per_case = rec.get("trials_per_case")
    if trials_per_case is not None and not (_is_int(trials_per_case) and trials_per_case >= 1):
        raise SchemaError("%s: field 'trials_per_case' must be a positive integer or absent, got %r"
                          % (path, trials_per_case))
    mode = rec.get("measurement_mode")
    if trials_per_case is not None and trials_per_case > 1 and mode != PASS_POW_K_MODE:
        raise SchemaError("%s: field 'measurement_mode' must be %r when trials_per_case is %d, got %r"
                          % (path, PASS_POW_K_MODE, trials_per_case, mode))
    if mode == PASS_POW_K_MODE and not (_is_int(trials_per_case) and trials_per_case >= 2):
        raise SchemaError("%s: field 'trials_per_case' must be an integer of at least 2 when measurement_mode is %r, got %r"
                          % (path, PASS_POW_K_MODE, trials_per_case))
    temperature_mode = rec.get("temperature_mode")
    if temperature_mode is not None and not (
            temperature_mode == SERVER_TEMPERATURE
            or (_is_finite_number(temperature_mode) and temperature_mode >= 0)):
        raise SchemaError("%s: field 'temperature_mode' must be %r or a non-negative number or absent, got %r"
                          % (path, SERVER_TEMPERATURE, temperature_mode))
    for key in ("pass_pow_k_rate", "single_trial_pass_rate"):
        value = rec.get(key)
        if value is not None and not (_is_finite_number(value) and 0 <= value <= 100):
            raise SchemaError("%s: field '%s' must be a number between 0 and 100 or absent, got %r"
                              % (path, key, value))

    metrics = rec["metrics"]
    if not isinstance(metrics, dict):
        raise SchemaError("%s: field 'metrics' must be an object" % path)
    for key, value in metrics.items():
        if not isinstance(key, str) or not key:
            raise SchemaError("%s: metrics keys must be non-empty strings, got %r" % (path, key))
        if value is not None and not (isinstance(value, str) or _is_finite_number(value)):
            raise SchemaError("%s: metrics['%s'] must be a number or string, got %r"
                              % (path, key, value))

    cases = rec["cases"]
    if not isinstance(cases, list) or not cases:
        raise SchemaError("%s: field 'cases' must be a non-empty list" % path)
    for index, case in enumerate(cases):
        label = "%s: cases[%d]" % (path, index)
        if not isinstance(case, dict):
            raise SchemaError("%s must be an object" % label)
        for key in CASE_KEYS:
            if key not in case:
                raise SchemaError("%s: missing required key '%s'" % (label, key))
        if not isinstance(case["case_id"], str) or not case["case_id"]:
            raise SchemaError("%s: 'case_id' must be a non-empty string" % label)
        if not isinstance(case["category"], str):
            raise SchemaError("%s: 'category' must be a string" % label)
        if not isinstance(case["passed"], bool):
            raise SchemaError("%s: 'passed' must be a boolean" % label)
        if not isinstance(case["reason"], str):
            raise SchemaError("%s: 'reason' must be a string" % label)
        for key in CASE_OPTIONAL_INTS:
            if key in case and case[key] is not None and not _is_int(case[key]):
                raise SchemaError("%s: '%s' must be an integer or null" % (label, key))
        preview = case.get("raw_content_preview")
        if preview is not None and not isinstance(preview, str):
            raise SchemaError("%s: 'raw_content_preview' must be a string" % label)
        _validate_trials(case, label, trials_per_case)


def _validate_trials(case: Dict[str, Any], label: str, trials_per_case: Optional[int]) -> None:
    """The pass^k part of a case record: the trial tally and the per-phrasing results.

    Both must agree with each other and with ``passed``: a case passes exactly
    when every trial passed.  Under a pass^k record every case but the canary
    owes ``trials_per_case`` trials (the canary replays one phrasing or none).
    """
    trials_passed, trials_total = case.get("trials_passed"), case.get("trials_total")
    if trials_passed is None and trials_total is None:
        if trials_per_case is not None and trials_per_case > 1 and case["category"] != "canary":
            raise SchemaError("%s: 'trials_passed' and 'trials_total' are required in a %s record"
                              % (label, PASS_POW_K_MODE))
        return
    for key, value in (("trials_passed", trials_passed), ("trials_total", trials_total)):
        if not (_is_int(value) and value >= 0):
            raise SchemaError("%s: '%s' must be a non-negative integer (both trial counts appear together), got %r"
                              % (label, key, value))
    if trials_passed > trials_total:
        raise SchemaError("%s: trials_passed (%d) exceeds trials_total (%d)" % (label, trials_passed, trials_total))
    if (trials_passed == trials_total) is not case["passed"]:
        raise SchemaError("%s: 'passed' must be true exactly when trials_passed equals trials_total "
                          "(strict pass^k), got passed=%r with %d of %d trials"
                          % (label, case["passed"], trials_passed, trials_total))
    if case["category"] != "canary":
        if trials_per_case is not None and trials_per_case > 1 and trials_total != trials_per_case:
            raise SchemaError("%s: 'trials_total' must equal trials_per_case (%d) outside the canary, got %d"
                              % (label, trials_per_case, trials_total))
    elif trials_per_case is not None and trials_per_case > 1 and trials_total not in (1, trials_per_case):
        # The canary either replays one failed phrasing under required or mirrors case 1's phrasings.
        raise SchemaError("%s: the canary of a pass^k record has trials_total 1 (one forced replay) or %d "
                          "(mirrors case 1), got %d" % (label, trials_per_case, trials_total))
    results = case.get("trial_results")
    if results is None:
        if trials_total:
            raise SchemaError("%s: 'trial_results' is required when trials were counted" % label)
        return
    if not isinstance(results, list):
        raise SchemaError("%s: 'trial_results' must be a list" % label)
    for index, trial in enumerate(results):
        trial_label = "%s: trial_results[%d]" % (label, index)
        if not isinstance(trial, dict):
            raise SchemaError("%s must be an object" % trial_label)
        for key in TRIAL_KEYS:
            if key not in trial:
                raise SchemaError("%s: missing required key '%s'" % (trial_label, key))
        if not (_is_int(trial["trial"]) and trial["trial"] >= 1):
            raise SchemaError("%s: 'trial' must be a positive integer" % trial_label)
        if not isinstance(trial["prompt"], str) or not trial["prompt"].strip():
            raise SchemaError("%s: 'prompt' must be a non-empty string" % trial_label)
        if not isinstance(trial["passed"], bool):
            raise SchemaError("%s: 'passed' must be a boolean" % trial_label)
        if not isinstance(trial["reason"], str):
            raise SchemaError("%s: 'reason' must be a string" % trial_label)
        if trial.get("latency_ms") is not None and not _is_int(trial["latency_ms"]):
            raise SchemaError("%s: 'latency_ms' must be an integer or null" % trial_label)
        if trial.get("raw_content_preview") is not None and not isinstance(trial["raw_content_preview"], str):
            raise SchemaError("%s: 'raw_content_preview' must be a string" % trial_label)
    if sum(1 for trial in results if trial["passed"]) != trials_passed:
        raise SchemaError("%s: %d passed entries in trial_results but trials_passed is %d"
                          % (label, sum(1 for trial in results if trial["passed"]), trials_passed))
    if len(results) > trials_total:
        raise SchemaError("%s: %d entries in trial_results exceed trials_total (%d)"
                          % (label, len(results), trials_total))


def _hmean(rec: Dict[str, Any]) -> float:
    value = rec.get("metrics", {}).get("hmean_tok_s")
    return float(value) if _is_number(value) else -1.0


def _compare(a: Dict[str, Any], b: Dict[str, Any]) -> int:
    """Sort: verdict rank, tested_at desc, hmean_tok_s desc, slug asc."""
    rank = VERDICT_RANK[a["verdict"]] - VERDICT_RANK[b["verdict"]]
    if rank:
        return rank
    if a["tested_at"] != b["tested_at"]:
        return -1 if a["tested_at"] > b["tested_at"] else 1
    ha, hb = _hmean(a), _hmean(b)
    if ha != hb:
        return -1 if ha > hb else 1
    return (a["slug"] > b["slug"]) - (a["slug"] < b["slug"])


def sort_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(records, key=cmp_to_key(_compare))


def load_results(data_dir: Any) -> List[Dict[str, Any]]:
    """Read every ``*.json`` in ``data_dir``, validate, and return sorted records."""
    data_dir = os.fspath(data_dir)
    if not os.path.isdir(data_dir):
        raise SchemaError("%s: data directory not found" % data_dir)
    records: List[Dict[str, Any]] = []
    seen: Dict[str, str] = {}
    for name in sorted(os.listdir(data_dir)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as handle:
                rec = json.load(handle)
        except (OSError, ValueError) as exc:
            raise SchemaError("%s: cannot parse JSON (%s)" % (path, exc))
        validate_result(rec, path)
        slug = rec["slug"]
        if slug in seen:
            raise SchemaError("%s: duplicate slug '%s' (already defined in %s)"
                              % (path, slug, seen[slug]))
        seen[slug] = path
        records.append(rec)
    return sort_records(records)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def clean_text(value: Any) -> str:
    """Stringify a value, drop em dashes and control characters."""
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    text = text.replace(EM_DASH, "-")
    return "".join(ch for ch in text if ch in "\n\t" or ord(ch) >= 32)


def esc(value: Any) -> str:
    """HTML-escape a value for text nodes and double-quoted attributes."""
    return html.escape(clean_text(value), quote=True)


def fmt(value: Any, na: str = "n/a") -> str:
    """Render a scalar exactly as recorded (floats keep their recorded form)."""
    if value is None:
        return na
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else na
    return clean_text(value)


def display(value: Any, key: Optional[str] = None, na: str = "n/a") -> str:
    """On-screen form of a figure: ``*_tok_s`` with one decimal, everything else
    exactly as recorded (RAM keeps its recorded 1 or 2 decimals)."""
    if value is None:
        return na
    if isinstance(value, bool):
        return "yes" if value else "no"
    if _is_number(value):
        if not math.isfinite(value):
            return na
        if key and key.endswith(TOK_S_SUFFIX):
            return "%.1f" % value
        return fmt(value)
    return clean_text(value)


def n_html(value: Any, key: Optional[str] = None, unit: str = "") -> str:
    """Tabular, right-aligned figure with its unit; ``n/a`` when missing."""
    if value is None or (_is_number(value) and not math.isfinite(value)):
        return '<span class="n mut">n/a</span>'
    out = '<span class="n">' + esc(display(value, key)) + "</span>"
    return out + (" <small>%s</small>" % esc(unit) if unit else "")


def headline(value: Any) -> str:
    """Whole-number speeds drop their trailing ``.0`` (87.0 tok/s reads as 87)."""
    if _is_number(value) and float(value).is_integer():
        return "%d" % int(value)
    return display(value)


def _g(value: float) -> str:
    """Compact number for inline CSS custom properties (86.2, 87, 118.6)."""
    return "%g" % value


def brk(value: Any) -> str:
    """Escape a value and add <wbr> break opportunities at its separators so a
    long identifier wraps at its seams (the text content is unchanged).  Short
    runs such as ``Q4_K_M`` stay whole, and a short tail after ``=`` (``=true``)
    never starts a line of its own."""
    text = clean_text(value)
    out: List[str] = []
    for index, ch in enumerate(text):
        if ch == "@" and index:
            out.append("<wbr>@")
        elif ch in "/:":
            out.append(ch + "<wbr>")
        elif ch == "=":
            tail = _ALNUM_LEAD.match(text, index + 1)
            out.append("=<wbr>" if tail and len(tail.group(0)) > 4 else "=")
        elif ch == "_":
            before = _ALNUM_TAIL.search(text, 0, index)
            after = _ALNUM_LEAD.match(text, index + 1)
            seams = bool(before) and len(before.group(0)) > 2 and bool(after) and len(after.group(0)) > 2
            out.append("_<wbr>" if seams else "_")
        else:
            out.append(esc(ch))
    return "".join(out)


def tokens(raw: str) -> str:
    """Raw model output as one unbreakable span per token, with the missing
    ``to=`` routing header annotated where a working build would emit it."""
    parts = _TOKEN_RE.findall(raw) or [raw]
    out: List[str] = []
    for index, part in enumerate(parts):
        cls = "tk" + (" sp" if part.startswith("<") else "") + (" long" if len(part) > 24 else "")
        out.append('<span class="%s">%s</span>' % (cls, esc(part)))
        if part == "assistant" and index + 1 < len(parts) and parts[index + 1] == "<|message|>":
            out.append('<wbr><span class="gap">to= missing</span>')
    return "<wbr>".join(out)


def platform_label(code: str) -> str:
    return PLATFORM_LABELS.get(code, code.replace("-", " ").title())


def variant_label(code: str) -> str:
    return VARIANT_LABELS.get(code, code.replace("-", " ").replace("_", " "))


def metric_label(key: str) -> str:
    return METRIC_LABELS.get(key, key.replace("_", " "))


def metric_unit(key: str) -> str:
    if key == "ttft_s":
        return " s"
    if key.endswith("_tok_s"):
        return " tok/s"
    if key.endswith("_s"):
        return " s"
    return ""


def metric_rows(rec: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    """(key, label, unit) for every recorded metric, important ones first."""
    metrics = rec["metrics"]
    rows = [(key, label, unit) for key, label, unit in METRIC_ORDER if key in metrics]
    known = {key for key, _label, _unit in METRIC_ORDER}
    for key in metrics:
        if key in known:
            continue
        label = re.sub(r"_(tok_s|tokens|s)$", "", key).replace("_", " ")
        rows.append((key, label[:1].upper() + label[1:], metric_unit(key).strip()))
    return rows


def jsonld(node: Dict[str, Any]) -> str:
    """Serialize a JSON-LD node into a script element safe for HTML."""
    text = json.dumps(node, ensure_ascii=False)
    text = text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return '<script type="application/ld+json">' + text + "</script>"


def _org() -> Dict[str, Any]:
    return {"@type": "Organization", "name": ORG_NAME}


def resolve_site_url(site_url: Optional[str]) -> str:
    """Resolve the public site URL: argument, then $SITE_URL, then the default."""
    url = site_url if site_url else os.environ.get("SITE_URL", "")
    url = (url or DEFAULT_SITE_URL).strip().rstrip("/")
    if not re.match(r"^https?://[^\s/]+", url):
        raise SchemaError("invalid site URL %r: expected an http(s) origin such as %s"
                          % (url, DEFAULT_SITE_URL))
    return url


# ---------------------------------------------------------------------------
# Derived facts (everything the hero and the plot claim comes from the records)
# ---------------------------------------------------------------------------

def _coding(rec: Dict[str, Any]) -> Optional[float]:
    """Recorded coding tok/s, or None when it is missing, non-numeric or zero."""
    value = rec.get("metrics", {}).get("coding_tok_s")
    return float(value) if _is_finite_number(value) and value > 0 else None


def _base_name(display_name: str) -> str:
    """Display name without its trailing parenthetical, e.g.
    ``Muse Glimmer 1.5 30B (AtomicChat Dec 19)`` -> ``Muse Glimmer 1.5 30B``."""
    head = display_name.split(" (", 1)[0].strip()
    return head or display_name


def short_name(rec: Dict[str, Any]) -> str:
    """Short label for the plot: the publisher part of the model id when it reads
    as a name (AtomicChat, OBLITERATUS), else the leading tokens of the model
    file name (dsif2012/Qwen4-35B-A3B-... -> Qwen4-35B-A3B)."""
    org, _sep, rest = rec["model_id"].partition("/")
    if not rest:
        return org or rec["display_name"]
    if any(ch.isupper() for ch in org):
        return org
    parts: List[str] = []
    for part in rest.split("-"):
        if any(ch.isdigit() for ch in part) or (len(part) <= 4 and part.isalnum()):
            parts.append(part)
        else:
            break
    return "-".join(parts) or org or rec["display_name"]


def _quant_base(quant: str) -> str:
    """The language-model quant behind a quant string: everything before a parenthetical or
    a ``+``-joined add-on such as the mmproj vision projector.  "Q4_K_M + mmproj-BF16" and
    "Q4_K_M (language-only probe; ...)" are both ``Q4_K_M``."""
    return re.split(r"\s*[+(]", quant, maxsplit=1)[0].strip() or quant


def _publisher(model_id: str) -> str:
    """The repository in front of a model id ("OBLITERATUS/Muse-..." -> "OBLITERATUS")."""
    org, sep, _rest = model_id.partition("/")
    return org if sep else ""


def _same_setup(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Same machine, engine and language-model quant, so that only the build differs."""
    return (a["hardware"] == b["hardware"] and a["engine"] == b["engine"]
            and _quant_base(a["quant"]) == _quant_base(b["quant"]))


def pick_story(records: Sequence[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """The headline pair: a PASS and a FAIL record of the same base model,
    measured on the same machine, engine and quant, so that only the build
    differs.  The pair with the closest coding speed wins.  Returns
    ``(pass_record, fail_record)`` or ``(None, None)``."""
    best = None
    for good in records:
        if good["verdict"] != "PASS" or _coding(good) is None:
            continue
        for bad in records:
            if bad["verdict"] != "FAIL" or _coding(bad) is None:
                continue
            if _base_name(good["display_name"]) != _base_name(bad["display_name"]):
                continue
            if not _same_setup(good, bad):
                continue
            gap = abs(math.log(_coding(good) / _coding(bad)))
            key = (gap, good["slug"], bad["slug"])
            if best is None or key < best[0]:
                best = (key, good, bad)
    return (best[1], best[2]) if best else (None, None)


def pick_fix(records: Sequence[Dict[str, Any]], bad: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A PASS record that proves ``bad`` was repaired: the same repository, base model,
    machine, engine and quant, so only the build differs.  The first in display order
    (newest, then fastest) wins.  Returns the record, or None."""
    fixed = [rec for rec in records
             if rec is not bad and rec["verdict"] == "PASS"
             and _publisher(rec["model_id"]) and _publisher(rec["model_id"]) == _publisher(bad["model_id"])
             and _base_name(rec["display_name"]) == _base_name(bad["display_name"])
             and _same_setup(rec, bad)]
    ordered = sort_records(fixed)
    return ordered[0] if ordered else None


def _null_tool_cases(rec: Dict[str, Any]) -> Tuple[int, int]:
    """(tool-calling cases that failed without a tool_calls object, tool-calling cases).
    The two restraint cases and the forced canary are not tool-calling cases."""
    tool = [case for case in rec.get("cases", []) if case.get("category") not in ("restraint", "canary")]
    missing = [case for case in tool
               if not case.get("passed") and NULL_CALLS_RE.search(str(case.get("reason", "")))]
    return len(missing), len(tool)


def _mentions_null_calls(rec: Dict[str, Any]) -> bool:
    for case in rec.get("cases", []):
        if not case.get("passed") and NULL_CALLS_RE.search(str(case.get("reason", ""))):
            return True
    return False


def _rigs(records: Sequence[Dict[str, Any]]) -> List[str]:
    """Hardware strings in display order (no duplicates)."""
    rigs: List[str] = []
    for rec in records:
        if rec["hardware"] and rec["hardware"] not in rigs:
            rigs.append(rec["hardware"])
    return rigs


def _mode_counts(records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {mode: 0 for mode in MEASUREMENT_MODES}
    for rec in records:
        mode = rec.get("measurement_mode") or "n/a"
        counts[mode] = counts.get(mode, 0) + 1
    return counts


def _mode_text(rec: Dict[str, Any]) -> str:
    if rec.get("measurement_mode") == HARNESS_MODE:
        return "12-case harness"
    if rec.get("measurement_mode") == PASS_POW_K_MODE:
        return "pass^%d" % probe_protocol(rec)[0]
    return "%s run by hand" % fmt(rec["total_cases"])


def _probes_text(records: Sequence[Dict[str, Any]]) -> str:
    """How the records were probed, e.g. ``3 by pass^3, 3 by 12-case harness``.

    Groups that differ only in temperature (``1-prompt · temp=0`` next to
    ``1-prompt · temp=0.7``, two pass^k temperatures) say so.
    """
    groups = _tag_counts(records)
    kinds = [tag.split(" ·")[0] for tag, _count in groups]
    parts = []
    for index, (tag, count) in enumerate(groups):
        kind = kinds[index]
        label = {"1-prompt": "12-case harness", "hand-run": "hand-run"}.get(kind, kind)
        if kinds.count(kind) > 1:
            label += " (%s)" % tag.split(" · ")[1]
        parts.append("%d by %s" % (count, label))
    return ", ".join(parts) or "none"


def scope_note(records: Sequence[Dict[str, Any]]) -> str:
    """One honest sentence about how much has been measured."""
    if not records:
        return "No records yet."
    rigs = _rigs(records)
    return "Initial investigation: %d configuration%s tested on %d machine%s." % (
        len(records), "" if len(records) == 1 else "s", len(rigs), "" if len(rigs) == 1 else "s")


def tagline(records: Sequence[Dict[str, Any]]) -> str:
    platforms = sorted({rec["platform"] for rec in records})
    where = ""
    if len(platforms) == 1:
        where = platform_label(platforms[0]) + " "
    return '%sresults for local LLM configurations (model build, quant and engine) under tool_choice="auto": not just tok/s.' % where


def _all_harness(records: Sequence[Dict[str, Any]]) -> bool:
    """True when every record was written by the harness (all 12 cases, either protocol)."""
    return bool(records) and all(_is_harness_record(rec) for rec in records)


# ---------------------------------------------------------------------------
# Probe protocols: pass^k (k phrasings per case, server default temperature)
# versus the v1 one-prompt temperature=0 harness
# ---------------------------------------------------------------------------


def probe_protocol(rec: Dict[str, Any]) -> Tuple[int, Any]:
    """(trials per case, temperature mode) a record was measured with.

    Both come from the record.  A harness record without them was written by
    the v1 harness, which sent one prompt per case at ``temperature=0``.
    """
    trials = rec.get("trials_per_case")
    temperature = rec.get("temperature_mode")
    if not (_is_int(trials) and trials >= 1):
        trials = 1
    if temperature is None:
        temperature = 0.0
    return trials, temperature


def temperature_text(temperature: Any) -> str:
    """``default``, ``0`` or ``0.7``: how a temperature mode is spelled."""
    return str(temperature) if isinstance(temperature, str) else _g(temperature)


def _is_harness_record(rec: Dict[str, Any]) -> bool:
    """True for a record the harness wrote under either protocol.

    A record that names a harness ``measurement_mode`` or carries a protocol
    field says how it was measured; anything else was not written by the
    harness as far as this site can tell, whatever its case count.
    """
    return (rec.get("measurement_mode") in (HARNESS_MODE, PASS_POW_K_MODE)
            or "trials_per_case" in rec or "temperature_mode" in rec)


def protocol_tag(rec: Dict[str, Any]) -> str:
    """Micro-tag under a row's pass count: ``pass^3 · temp=default`` or ``1-prompt · temp=0``.

    Only a harness record gets a protocol; anything else is ``hand-run``.
    """
    if not _is_harness_record(rec):
        return "hand-run"
    trials, temperature = probe_protocol(rec)
    return "%s · temp=%s" % ("pass^%d" % trials if trials > 1 else "1-prompt", temperature_text(temperature))


def phrasing_count(rec: Dict[str, Any]) -> int:
    """How many distinct phrasings a case of this record was asked.

    Counted over the first non-canary case that lists its trials; ``k`` when
    the record does not list them.
    """
    trials, _temperature = probe_protocol(rec)
    for case in rec.get("cases", []):
        if case.get("category") == "canary":
            continue
        prompts = {trial.get("prompt") for trial in case.get("trial_results") or [] if isinstance(trial, dict)}
        if prompts:
            return len(prompts)
    return max(trials, 1)


def protocol_text(rec: Dict[str, Any]) -> str:
    """The Protocol row of a report: how the probes were put to the model."""
    if not _is_harness_record(rec):
        return "Hand-run probes, not the harness"
    trials, temperature = probe_protocol(rec)
    if isinstance(temperature, str):
        temp = "server default temperature"
    else:
        temp = "temperature=%s" % temperature_text(temperature)
    if trials > 1:
        phrasings = phrasing_count(rec)
        if phrasings == trials:
            asked = "%d phrasings per case" % phrasings
        else:  # --trials past the phrasing count: the phrasings cycle
            asked = "%d trials per case over %d phrasings" % (trials, phrasings)
        return "pass^%d (%s, %s): a case passes only when all %d pass" % (trials, asked, temp, trials)
    return "1-prompt %s(%s)" % ("deterministic " if temp == "temperature=0" else "", temp)


def _tag_kind(tag: str) -> str:
    """``pass^3`` for a pass^k tag; the tag itself otherwise (``1-prompt · temp=0``, ``hand-run``)."""
    kind = tag.split(" ·")[0]
    return kind if kind.startswith("pass^") else tag


def _tag_description(tag: str) -> str:
    """What a protocol tag means, spelled out for prose."""
    kind, _separator, temp = tag.partition(" · temp=")
    temperature = "the server's default temperature" if temp == SERVER_TEMPERATURE else "temperature=%s" % temp
    if kind.startswith("pass^"):
        return "%s everyday phrasings per case at %s, a case passing only when all pass" % (kind[5:], temperature)
    if kind == "1-prompt":
        return "one fixed prompt per case at %s" % temperature
    return "probes run by hand"


def _temperature_rank(temperature: str) -> Tuple[int, float]:
    """Sort key for the temperature part of a tag: the server default first, then numbers ascending."""
    try:
        return (1, float(temperature))
    except ValueError:
        return (0 if temperature == SERVER_TEMPERATURE else 2, 0.0)


def _tag_counts(records: Sequence[Dict[str, Any]]) -> List[Tuple[str, int]]:
    """(protocol tag, records) in display order: pass^k by k, one-prompt, then hand-run.

    Inside a kind the server default temperature comes first and the others ascending.
    """
    counts: Dict[str, int] = {}
    for rec in records:
        tag = protocol_tag(rec)
        counts[tag] = counts.get(tag, 0) + 1

    def rank(tag: str) -> Tuple[int, int, Tuple[int, float], str]:
        kind, _separator, temperature = tag.partition(" · temp=")
        if kind.startswith("pass^"):
            return (0, int(kind[5:]), _temperature_rank(temperature), tag)
        return (1 if kind == "1-prompt" else 2, 0, _temperature_rank(temperature), tag)

    return sorted(counts.items(), key=lambda item: rank(item[0]))


def _join_and(parts: Sequence[str]) -> str:
    """``a and b`` for two items, ``a, b and c`` for more."""
    if len(parts) <= 2:
        return " and ".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def trial_tally(rec: Dict[str, Any]) -> Tuple[int, int]:
    """(trials passed, trials owed) summed over a record's cases; (0, 0) for a one-prompt record."""
    tallies = [(case.get("trials_passed"), case.get("trials_total")) for case in rec.get("cases", [])]
    tallies = [(passed, total) for passed, total in tallies if _is_int(passed) and _is_int(total)]
    return sum(passed for passed, _total in tallies), sum(total for _passed, total in tallies)


def pass_pow_k_rate(rec: Dict[str, Any]) -> Optional[float]:
    """The recorded pass^k rate, else the case rate (a case passes only when every trial does)."""
    for key in ("pass_pow_k_rate", "auto_tool_pass_rate"):
        value = rec.get(key)
        if _is_finite_number(value):
            return float(value)
    return None


def single_trial_rate(rec: Dict[str, Any]) -> Optional[float]:
    """The recorded single-trial rate, else the share of the counted trials that passed."""
    value = rec.get("single_trial_pass_rate")
    if _is_finite_number(value):
        return float(value)
    passed, total = trial_tally(rec)
    return round(100.0 * passed / total, 1) if total else None


def trial_contrast(rec: Dict[str, Any]) -> Optional[str]:
    """``35 of 36 trials passed (97.2%)`` when single trials did better than whole
    cases, so a pass^k verdict is read next to what it hides; None otherwise."""
    passed, total = trial_tally(rec)
    powk, single = pass_pow_k_rate(rec), single_trial_rate(rec)
    if total < 2 or powk is None or single is None or abs(single - powk) < 0.05:
        return None
    return "%s of %s trials passed (%s%%)" % (fmt(passed), fmt(total), fmt(single))


def trial_tally_text(case: Dict[str, Any]) -> str:
    """``3/3`` for a case with counted trials, empty for a one-prompt case record."""
    passed, total = case.get("trials_passed"), case.get("trials_total")
    if _is_int(passed) and _is_int(total) and total > 0:
        return "%s/%s" % (fmt(passed), fmt(total))
    return ""


HAND_RUN_COMPARABILITY = (
    "Records were probed with different case counts (12-case harness versus hand-run probes), so pass "
    "counts are not directly comparable between rows. This is an initial investigation, not a "
    "calibrated benchmark."
)


def comparability_text(records: Sequence[Dict[str, Any]]) -> str:
    """How far pass counts may be compared, said honestly for whatever was measured.

    One protocol for every record: directly comparable (and still not a speed
    ranking).  Two harness protocols side by side (pass^k and the one-prompt
    baseline): the same 12 cases, but a pass^k case has to pass on every
    phrasing, so counts are compared within a protocol only.  Any hand-run
    record: different case counts.
    """
    groups = _tag_counts(records)
    if not records or any(tag == "hand-run" for tag, _count in groups):
        return HAND_RUN_COMPARABILITY
    if len(groups) == 1:
        tag = groups[0][0]
        if tag == LEGACY_PROTOCOL_TAG:
            text = ("Every record was measured with the same 12-case harness, so probe pass counts are directly "
                    "comparable between rows. Throughput comes from separate benchmark sessions")
        else:
            text = ("Every record was measured with the same 12 cases under %s (%s), so probe pass counts are directly "
                    "comparable between rows. Throughput comes from separate benchmark sessions"
                    % (_tag_kind(tag), _tag_description(tag)))
        unmeasured = sum(1 for rec in records if _coding(rec) is None)
        if unmeasured:
            text += " and %d of %d records have no measured coding tok/s" % (unmeasured, len(records))
        return text + ", so the order of the table is a reading aid and not a speed ranking."
    kinds = [_tag_kind(tag) for tag, _count in groups]

    def named(index):
        # ``pass^3`` alone names the protocol unless the table holds it at more than one temperature.
        tag, count = groups[index]
        return "%s as %s (%s)" % (fmt(count), kinds[index] if kinds.count(kinds[index]) == 1 else tag, _tag_description(tag))

    protocols = _join_and([named(index) for index in range(len(groups))])
    text = ("Every record ran the same 12 cases under different protocols, %s, so pass counts are compared within a "
            "protocol and not across." % protocols)
    if any(kind.startswith("pass^") for kind in kinds) and any(kind.startswith("1-prompt") for kind in kinds):
        text += " A pass^k case has to pass on every phrasing, a 1-prompt case once."
    if LEGACY_PROTOCOL_TAG in dict(groups):
        text += " Records kept on the earlier 1-prompt · temp=0 protocol are archived baselines."
    return text + " This is an initial investigation, not a calibrated benchmark."


def hero_copy(good: Dict[str, Any], bad: Dict[str, Any]) -> str:
    same = ["Same base model"]
    if good["engine"] == bad["engine"]:
        same.append("same %s engine" % esc(bad["engine"]))
    same.append("same Mac" if bad["platform"] == "apple-silicon" else "same machine")
    first = ", ".join(same) + "."
    if protocol_tag(good) != protocol_tag(bad):
        first += " Probes ran as %s for the passing build and as %s for the failing one." % (
            protocol_tag(good), protocol_tag(bad))
    missing, tool = _null_tool_cases(bad)
    if bad["passed_cases"] == 0 and missing:
        second = ('Under <code>tool_choice="auto"</code>, one build passed %s/%s probes while the other '
                  "returned zero tool calls (%s/%s observed)." % (
                      fmt(good["passed_cases"]), fmt(good["total_cases"]),
                      fmt(bad["passed_cases"]), fmt(bad["total_cases"])))
    elif missing and missing == tool:
        second = ('Under <code>tool_choice="auto"</code>, one build passed %s/%s probes while the other '
                  "passed %s/%s and parsed %d of %d tool calls." % (
                      fmt(good["passed_cases"]), fmt(good["total_cases"]),
                      fmt(bad["passed_cases"]), fmt(bad["total_cases"]), tool - missing, tool))
    else:
        second = ('Under <code>tool_choice="auto"</code>, one build passed %s/%s probes while the other '
                  "passed %s/%s." % (fmt(good["passed_cases"]), fmt(good["total_cases"]),
                                     fmt(bad["passed_cases"]), fmt(bad["total_cases"])))
    return first + " " + second


def _variant_label(rec: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> str:
    """The build name inside a display name's parenthetical, less its publisher when that is
    the publisher ``context`` already names ("OBLITERATUS V13 @6c732bc1" beside an OBLITERATUS
    failure reads as "V13 @6c732bc1")."""
    display = rec["display_name"]
    label = display[display.rfind("(") + 1:-1] if "(" in display and display.endswith(")") else display
    publisher = short_name(rec)
    if (context is not None and publisher and publisher == short_name(context)
            and label.startswith(publisher + " ")):
        label = label[len(publisher) + 1:]
    return label.strip() or display


def fix_text(fix: Dict[str, Any], bad: Dict[str, Any]) -> str:
    """One line on the record that proved ``bad`` was repaired.  Only facts the two records
    carry: its build name, its pass count, how many identical runs, the chat template
    SHA-256 when both records measured the same one, and both protocols when they differ."""
    text = "%s passed %s/%s" % (_variant_label(fix, bad), fmt(fix["passed_cases"]), fmt(fix["total_cases"]))
    runs = fix.get("repeat_runs")
    if _is_int(runs) and runs > 1:
        text += " in %d of %d runs" % (runs, runs)
    template_sha = fix.get("chat_template_sha256")
    if isinstance(template_sha, str) and template_sha and template_sha == bad.get("chat_template_sha256"):
        text += ", identical chat template SHA256 %s" % template_sha
    if protocol_tag(fix) != protocol_tag(bad):
        text += ", measured as %s against %s" % (protocol_tag(fix), protocol_tag(bad))
    return text


def held_rows(good: Dict[str, Any], bad: Dict[str, Any],
              fix: Optional[Dict[str, Any]] = None) -> List[Tuple[str, str]]:
    if good.get("measurement_mode") == bad.get("measurement_mode") and protocol_tag(good) == protocol_tag(bad):
        probes = "%s for both builds" % _mode_text(good)
    elif _mode_text(good) == _mode_text(bad):  # same kind of run, so the tags name what differs
        probes = "%s for the passing build, %s for the failing one" % (protocol_tag(good), protocol_tag(bad))
    else:
        probes = "%s for the passing build, %s for the failing one" % (_mode_text(good), _mode_text(bad))
    runs = (good.get("repeat_runs"), bad.get("repeat_runs"))
    if _is_int(runs[0]) and runs[0] > 1 and runs[0] == runs[1]:
        probes += ", %d runs each" % runs[0]
    rows = [
        ("Model", _base_name(good["display_name"])),
        ("Machine", bad["hardware"]),
        ("Engine", bad["engine"]),
        ("Quant", bad["quant"] if good["quant"] == bad["quant"] else _quant_base(bad["quant"])),
        ("Probes", probes),
    ]
    if fix is not None:
        rows.append(("Fix verified", fix_text(fix, bad)))
    rows.append(("Scope", SCOPE_TEXT))
    return rows


def same_text(good: Dict[str, Any], bad: Dict[str, Any]) -> str:
    parts = ["Same base model"]
    if good["engine"] == bad["engine"]:
        parts.append("engine")
    if _quant_base(good["quant"]) == _quant_base(bad["quant"]):
        parts.append("quant")
    parts.append("Mac" if bad["platform"] == "apple-silicon" else "machine")
    if len(parts) > 2:
        return "%s, %s and %s" % (parts[0], ", ".join(parts[1:-1]), parts[-1])
    return "%s and %s" % (parts[0], parts[1])


# ---------------------------------------------------------------------------
# Scatter plot
# ---------------------------------------------------------------------------

def _nice_ceiling(value: float) -> int:
    for limit, step in ((200, 20), (1000, 50), (5000, 200)):
        if value <= limit:
            break
    else:
        step = 500
    return max(step, int(math.ceil(value / step)) * step)


def plot_ticks(xmax: int) -> List[int]:
    for step in (5, 10, 20, 25, 40, 50, 100, 200, 250, 500, 1000):
        if 3 <= xmax // step <= 4:
            return list(range(step, xmax, step))
    return list(range(max(1, xmax // 4), xmax, max(1, xmax // 4)))


def plot_model(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Everything the plot needs: plotted records, the x domain for wide and
    narrow screens, tick marks, the story line and on which side of its point
    each label sits."""
    plotted = [rec for rec in records if _coding(rec) is not None]
    top = max((_coding(rec) for rec in plotted), default=0.0)
    xmax = _nice_ceiling(top * PLOT_HEADROOM)
    xmax_narrow = _nice_ceiling(top * PLOT_HEADROOM_NARROW)
    good, bad = pick_story(records)
    line = _coding(bad) if good and bad else None
    side: Dict[str, str] = {}
    for rec in plotted:
        x = _coding(rec)
        right_of_line = line is not None and x >= line + 0.06 * xmax
        near_left_edge = line is None and x < 0.28 * xmax
        side[rec["slug"]] = "be" if (right_of_line or near_left_edge) else "le"
    return {
        "plotted": plotted,
        "xmax": xmax,
        "xmax_narrow": xmax_narrow,
        "ticks": plot_ticks(xmax),
        "good": good,
        "bad": bad,
        "line": line,
        "labels": len(plotted) <= PLOT_LABEL_MAX,
        "side": side,
    }


def _plot_y(rec: Dict[str, Any]) -> float:
    total = rec["total_cases"]
    ratio = rec["passed_cases"] / total if total else 0.5
    return 87.5 - 75.0 * ratio


def plot_html(records: Sequence[Dict[str, Any]]) -> str:
    model = plot_model(records)
    line = model["line"]
    items: List[str] = []
    if line is not None:
        pair = esc("%s %s" % (model["good"]["slug"], model["bad"]["slug"]))
        # The centre note sits halfway between the two story labels, wherever their pass
        # rates put them, so it never crowds the one that moved off the bottom band.
        middle = (_plot_y(model["good"]) + _plot_y(model["bad"])) / 2.0
        items.append('<span class="drop" data-pair="%s" style="--v:%s;top:12.5%%;height:75%%"></span>'
                     % (pair, _g(line)))
        items.append('<p class="same" data-pair="%s" style="--v:%s;top:%s">%s</p>'
                     % (pair, _g(line), "%.2f%%" % middle, esc(same_text(model["good"], model["bad"]))))
    for rec in model["plotted"]:
        x, y = _coding(rec), _plot_y(rec)
        failed = rec["verdict"] == "FAIL"
        protocol = " (%s)" % protocol_tag(rec) if protocol_tag(rec) != LEGACY_PROTOCOL_TAG else ""
        tip = esc("%s: %s coding tok/s, %s of %s probes passed under tool_choice=auto%s"
                  % (rec["display_name"], display(x), fmt(rec["passed_cases"]), fmt(rec["total_cases"]), protocol))
        items.append('<span class="pt%s" data-slug="%s" style="--v:%s;top:%s" title="%s"></span>'
                     % (" no" if failed else "", esc(rec["slug"]), _g(x), "%.2f%%" % y, tip))
        if model["labels"]:
            items.append('<p class="lbl %s%s" data-slug="%s" style="--v:%s;top:%s"><b>%s of %s</b>%s, %s</p>'
                         % (model["side"][rec["slug"]], " no" if failed else "", esc(rec["slug"]), _g(x),
                            "%.2f%%" % y, fmt(rec["passed_cases"]), fmt(rec["total_cases"]),
                            esc(short_name(rec)), display(x)))
    items.append('<p class="none"%s>No records to plot</p>' % ("" if model["plotted"] else ""))
    ticks = "".join('<span style="--v:%g">%s</span>' % (tick, tick) for tick in model["ticks"])
    alt = "; ".join("%s: %s coding tok/s, %s of %s probes passed%s" % (
        rec["display_name"], display(_coding(rec)), fmt(rec["passed_cases"]), fmt(rec["total_cases"]),
        " (%s)" % protocol_tag(rec) if protocol_tag(rec) != LEGACY_PROTOCOL_TAG else "")
        for rec in model["plotted"])
    area_style = ' style="--line-v:%s"' % _g(line) if line is not None else ""
    # Records without a measured coding tok/s are left out rather than drawn at zero; say so.
    unplotted = len(records) - len(model["plotted"])
    note = ('<span class="pnote">Plotted: %d of %d configurations with measured coding tok/s</span>'
            % (len(model["plotted"]), len(records))) if unplotted and model["plotted"] else ""
    return "\n".join([
        '<figure class="plot" aria-labelledby="plot-cap">',
        '<figcaption id="plot-cap">Coding speed against tool-call probes passed' + note
        + ('<span class="vh">. Plotted: %s</span>' % esc(alt) if alt else "")
        + "</figcaption>",
        '<div class="pl" style="--x-desk:%d;--x-narrow:%d">' % (model["xmax"], model["xmax_narrow"]),
        '<span class="yl y1">All pass</span><span class="yl y0">None pass</span>',
        '<div class="area" id="area"%s>%s</div>' % (area_style, "".join(items)),
        '<div class="xs" aria-hidden="true">%s<em>Coding tok/s</em></div>' % ticks,
        "</div>",
        "</figure>",
    ])


# ---------------------------------------------------------------------------
# Shared page chrome
# ---------------------------------------------------------------------------

# Runs before the stylesheet so the stored choice (else the OS preference) is
# applied before the first paint: no flash of the wrong theme.
THEME_JS = (
    '(function(){var d=document.documentElement,t=null;try{t=localStorage.getItem("' + THEME_KEY + '")}catch(e){}'
    'if(t!=="dark"&&t!=="light"){t=window.matchMedia&&matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light"}'
    'd.setAttribute("data-theme",t);d.className+=" js"})()'
)


def _head(page_title: str, description: str, canonical: str, css_href: str,
          og_type: str, extra_head: str = "") -> str:
    return "\n".join([
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>" + esc(page_title) + "</title>",
        '<meta name="description" content="' + esc(description) + '">',
        '<meta name="color-scheme" content="light dark">',
        '<meta name="theme-color" content="#ffffff" media="(prefers-color-scheme: light)">',
        '<meta name="theme-color" content="#0f1c27" media="(prefers-color-scheme: dark)">',
        '<link rel="icon" href="data:,">',
        '<link rel="canonical" href="' + esc(canonical) + '">',
        '<meta property="og:type" content="' + og_type + '">',
        '<meta property="og:title" content="' + esc(page_title) + '">',
        '<meta property="og:description" content="' + esc(description) + '">',
        '<meta property="og:url" content="' + esc(canonical) + '">',
        "<script>" + THEME_JS + "</script>",
        '<link rel="stylesheet" href="' + esc(css_href) + '">',
        extra_head,
    ])


def _header(root: str) -> str:
    index = root + "index.html"
    return "\n".join([
        '<header class="top"><div class="wrap">',
        '<a class="wm" href="' + index + '">' + SITE_TITLE + "</a>",
        '<nav aria-label="Site"><a href="' + index + '#leaderboard">Leaderboard</a>'
        '<a href="' + index + '#methodology">Methodology</a>'
        '<a href="' + root + 'data.json">Data</a>'
        '<a href="' + root + 'llms.txt">llms.txt</a></nav>',
        '<button type="button" class="btn" id="theme" aria-label="Switch theme">'
        '<span class="t-l" aria-hidden="true"></span></button>',
        "</div></header>",
    ])


def _time(date: str) -> str:
    if DATE_RE.match(date):
        return '<time datetime="%s">%s</time>' % (esc(date), esc(date))
    return esc(date)


def protocol_footer_note(records: Sequence[Dict[str, Any]]) -> str:
    """One footer sentence naming the protocols behind the rows and what each one asks of a model."""
    tags = [tag for tag, _count in _tag_counts(records)]
    if not tags:
        return ""
    if tags == [LEGACY_PROTOCOL_TAG]:
        return " Protocol: every record was probed with one fixed prompt per case at temperature=0."
    if len(tags) == 1 and tags[0] != "hand-run":
        return " Protocol: %s (%s)." % (_tag_kind(tags[0]), _tag_description(tags[0]))
    return " Protocols: " + "; ".join("%s (%s)" % (_tag_kind(tag), _tag_description(tag)) for tag in tags) + "."


def _footer(root: str, records: Sequence[Dict[str, Any]]) -> str:
    data_as_of = max((rec["tested_at"] for rec in records), default="n/a")
    return "\n".join([
        '<footer id="footer"><div class="wrap">',
        '<p class="f-l"><a href="' + root + 'data.json">data.json</a>'
        '<a href="' + root + 'llms.txt">llms.txt</a>'
        '<a href="' + root + 'robots.txt">robots.txt</a>'
        '<a href="' + root + 'sitemap.xml">sitemap.xml</a>'
        '<a href="' + root + 'index.html#methodology">Report a reproducible failure</a></p>',
        "<p>Data as of " + _time(data_as_of) + "." + esc(protocol_footer_note(records)) + " "
        + esc(scope_note(records))
        + " Static site with no CDN and no tracking. To report a reproducible failure, rerun the probe"
          " command in the methodology and keep the JSON record it writes.</p>",
        "</div></footer>",
    ])


# ---------------------------------------------------------------------------
# Record parts (shared by the leaderboard rows and the report pages)
# ---------------------------------------------------------------------------

def verdict_html(rec: Dict[str, Any]) -> str:
    return '<b class="vd vd-%s">%s</b>' % (rec["verdict"].lower(), rec["verdict"])


def pips(rec: Dict[str, Any]) -> str:
    total, passed = rec["total_cases"], rec["passed_cases"]
    if total > PLOT_MAX_PIPS:  # keep the strip readable: same proportion, fewer pips
        passed = int(round(PLOT_MAX_PIPS * passed / total))
        total = PLOT_MAX_PIPS
    pips_html = "".join('<i class="%s"></i>' % ("on" if index < passed else "off") for index in range(total))
    return '<span class="pips" aria-hidden="true">%s</span>' % pips_html


def cell(cls: str, label: str, inner: str) -> str:
    """A row cell that carries its own label for the stacked layout."""
    return '<div class="c %s"><span class="k">%s</span>%s</div>' % (cls, esc(label), inner)


def _case_known_keys() -> set:
    return (set(CASE_KEYS) | set(CASE_OPTIONAL_INTS)
            | {"raw_content_preview", "note", "skipped_auto_passed", "trial_results"})


def case_note(case: Dict[str, Any], with_tokens: bool = False) -> str:
    """A case's note, its reason (unless a plain "ok") and any extra recorded fields."""
    parts: List[str] = []
    if case.get("note"):
        parts.append(esc(case["note"]))
    reason = case.get("reason")
    if isinstance(reason, str) and reason and reason != "ok" and not reason.startswith("ok ("):
        parts.append(esc(reason))
    if with_tokens:
        prompt, completion = case.get("prompt_tokens"), case.get("completion_tokens")
        if prompt is not None or completion is not None:
            parts.append("%s prompt, %s completion tokens" % (display(prompt), display(completion)))
    extras = ["%s=%s" % (key, fmt(value)) for key, value in case.items()
              if key not in _case_known_keys() and value is not None]
    if extras:
        parts.append('<span class="case-x">%s</span>' % esc("; ".join(extras)))
    return " ".join(parts)


def _temperature_phrase(temperature: Any) -> str:
    """``the server default temperature`` or ``temperature=0``."""
    return "the server default temperature" if isinstance(temperature, str) else "temperature=%s" % temperature_text(temperature)


def probe_note(rec: Dict[str, Any]) -> str:
    if not rec["cases"]:
        return ""
    effort = rec["reasoning_effort"]
    if rec.get("measurement_mode") == PASS_POW_K_MODE:
        trials, temperature = probe_protocol(rec)
        return ("Full 12-case pass^%d run: %d everyday phrasings per case at %s, a case passing only when all "
                "%d pass. Latency and token figures are per-trial means. Reasoning effort %s."
                % (trials, trials, _temperature_phrase(temperature), trials, effort))
    if rec.get("measurement_mode") == HARNESS_MODE:
        if "trials_per_case" not in rec and "temperature_mode" not in rec:
            return "Full 12-case harness run, reasoning effort %s." % effort  # a v1 record
        return "Full 12-case harness run: 1 prompt per case at %s. Reasoning effort %s." % (
            _temperature_phrase(probe_protocol(rec)[1]), effort)
    return ("Hand-run record. Only these %s probes were run, not the full 12-case harness."
            % fmt(rec["total_cases"]))


def probes_html(rec: Dict[str, Any]) -> str:
    if not rec["cases"]:
        return '<p class="mut">No probe data behind this record.</p>'
    latencies = [case["latency_ms"] for case in rec["cases"] if _is_int(case.get("latency_ms"))]
    slowest = max(latencies) if latencies else 0
    items: List[str] = []
    for case in rec["cases"]:
        passed = bool(case.get("passed"))
        tally = trial_tally_text(case)
        if case.get("skipped_auto_passed"):
            note = "Forced run skipped because auto passed"
            if tally:
                note += " on %s of %s phrasings" % (fmt(case.get("trials_passed")), fmt(case.get("trials_total")))
        else:
            note = case_note(case)
            if passed and tally:
                note = ("%s %s" % (tally, note)).strip()
        latency = ""
        if _is_int(case.get("latency_ms")):
            width = 100.0 * case["latency_ms"] / slowest if slowest else 0.0
            latency = ('<span class="lat"><span class="lb" aria-hidden="true"><i style="width:%.1f%%"></i></span>%d ms</span>'
                       % (width, case["latency_ms"]))
        items.append('<li class="%s">%s<span class="vh">%s: </span><code>%s</code>%s%s</li>' % (
            "ok" if passed else "bad", ICON_OK if passed else ICON_NO,
            "Pass" if passed else "Fail", brk(case["case_id"]), latency,
            ('<span class="note">%s</span>' % note) if note else ""))
    return '<ol class="probes">' + "".join(items) + "</ol>"


def trials_html(case: Dict[str, Any]) -> str:
    """The per-phrasing list of a pass^k case: which wording passed, which failed and why.

    Open by default when the case failed, so the broken phrasing is visible
    without a click; folded to one line while every phrasing passed.
    """
    results = case.get("trial_results")
    if not isinstance(results, list) or not results:
        return ""
    items: List[str] = []
    for trial in results:
        if not isinstance(trial, dict):
            continue
        passed = bool(trial.get("passed"))
        latency = trial.get("latency_ms")
        items.append(
            '<li class="%s"><b>Trial %s</b> %s%s<span class="phr">%s</span>%s%s</li>' % (
                "ok" if passed else "bad", fmt(trial.get("trial")), "passed" if passed else "failed",
                ' <span class="tl">%s ms</span>' % fmt(latency) if _is_int(latency) else "",
                esc(trial.get("prompt")),
                ('<span class="why">%s</span>' % esc(trial.get("reason"))) if not passed and trial.get("reason") else "",
                ('<pre class="raw"><code>%s</code></pre>' % esc(trial["raw_content_preview"]))
                if trial.get("raw_content_preview") else "",
            ))
    passed_count = sum(1 for trial in results if isinstance(trial, dict) and trial.get("passed"))
    if case.get("skipped_auto_passed"):
        summary = "Forced run skipped: auto passed on every phrasing"
    elif case.get("category") == "canary":
        summary = "Forced tool_choice=required replay of phrasing %s, the first that failed under auto: %s" % (
            fmt(results[0].get("trial")), "passed" if passed_count else "failed")
    else:
        summary = "%s phrasings, %s passed" % (fmt(len(results)), fmt(passed_count))
    return '<details class="trials"%s><summary>%s</summary><ol>%s</ol></details>' % (
        "" if case.get("passed") else " open", esc(summary), "".join(items))


def _raw_case(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for case in rec.get("cases", []):
        if case.get("raw_content_preview"):
            return case
    return None


def evidence_html(rec: Dict[str, Any]) -> str:
    """Needs / Got failure evidence card.  ``Needs`` is a described pattern, not
    a captured output, and the card says so."""
    raw_case = _raw_case(rec)
    if not raw_case:
        return '<p class="mut">No raw output here. Raw text is kept only when a probe fails.</p>'
    needs = ('<span class="tk sp">&lt;|start|&gt;</span><wbr><span class="tk">assistant</span> '
             '<span class="tk need">to=&lt;tool&gt;</span>')
    return "\n".join([
        '<div class="diff">',
        '<div class="dl"><span class="dk">Needs</span><code>' + needs + "</code></div>",
        '<div class="dl got"><span class="dk">Got</span><code>' + tokens(raw_case["raw_content_preview"]) + "</code></div>",
        "</div>",
        "<p class=\"cap\">Got: raw <code>content</code> from <code>" + brk(raw_case["case_id"]) + "</code>. "
        "Needs: the routing header a working build emits, a described pattern and not a captured output. "
        "The dashed mark is our annotation.</p>",
    ])


def settings_html(rec: Dict[str, Any]) -> str:
    forced = rec.get("forced_fallback_passed")
    if forced is True:
        forced_html = "<b>Parsed.</b> The forced fallback passed"
    elif forced is False:
        forced_html = "<b>Failed too</b>"
    elif _is_harness_record(rec):
        # The fallback is only ever about case 1, so the row says what it is that passed.
        if probe_protocol(rec)[0] > 1:
            forced_html = "Not needed, single_leading_zero passed under auto on every phrasing"
        else:
            forced_html = "Not needed, single_leading_zero passed under auto"
    else:
        forced_html = "No forced run recorded"
    failed = rec["verdict"] == "FAIL"
    auto = "<b>%s of %s passed.</b>" % (fmt(rec["passed_cases"]), fmt(rec["total_cases"]))
    contrast = trial_contrast(rec)
    if contrast:
        auto += " " + esc(contrast) + "."
    if failed and _mentions_null_calls(rec):
        auto += " <code>tool_calls</code> was null"
    return ('<dl class="set"><div class="%s"><dt><code>tool_choice="auto"</code></dt><dd>%s</dd></div>'
            '<div><dt><code>tool_choice="required"</code></dt><dd>%s</dd></div></dl>'
            % ("bad" if failed else "ok", auto, forced_html))


def metrics_html(rec: Dict[str, Any]) -> str:
    rows = "".join('<div><dt>%s</dt><dd>%s</dd></div>'
                   % (esc(label), n_html(rec["metrics"][key], key, unit))
                   for key, label, unit in metric_rows(rec))
    if not rows:
        rows = "<div><dt>Metrics</dt><dd>" + n_html(None) + "</dd></div>"
    return '<dl class="met">' + rows + "</dl>"


def spec_rows(rec: Dict[str, Any]) -> List[Tuple[str, str]]:
    rows = [
        ("Model ID", "<code>" + brk(rec["model_id"]) + "</code>"),
        ("Variant", esc(variant_label(rec["variant_type"]))),
        ("Quant", "<code>" + brk(rec["quant"]) + "</code>"),
        ("Draft model", brk(rec["draft_model"]) or '<span class="mut">n/a</span>'),
        ("Hardware", esc(rec["hardware"])),
        ("Platform", esc(platform_label(rec["platform"]))),
        ("RAM", n_html(rec["ram_gib"], None, "GiB")),
        ("Reasoning effort", esc(rec["reasoning_effort"])),
        ("Measured by", "<code>" + esc(rec.get("measurement_mode") or "n/a") + "</code>"),
        ("Protocol", esc(protocol_text(rec))),
        ("Tested", _time(rec["tested_at"])),
    ]
    trials, _temperature = probe_protocol(rec)
    if trials > 1:
        trials_passed, trials_total = trial_tally(rec)
        # The forced canary replay is a trial, not a phrasing: the single-trial count is named accordingly.
        how = "%s phrasings" % fmt(trials) if phrasing_count(rec) == trials else "%s trials" % fmt(trials)
        rows.append(("pass^%d rate" % trials, "%s%% (%s of %s cases, all %s)" % (
            fmt(pass_pow_k_rate(rec)), fmt(rec["passed_cases"]), fmt(rec["total_cases"]), how)))
        rows.append(("Single-trial rate", "%s%% (%s of %s trials)" % (
            fmt(single_trial_rate(rec)), fmt(trials_passed), fmt(trials_total))))
    runs = rec.get("repeat_runs")
    if _is_int(runs) and runs > 1:
        rows.append(("Repeat runs", "%d consecutive, identical case outcomes" % runs))
    template_sha = rec.get("chat_template_sha256")
    if isinstance(template_sha, str) and template_sha:
        rows.append(("Chat template", "<code>tokenizer.chat_template</code> SHA256 <code>" + esc(template_sha) + "</code>"))
    if rec.get("evidence_url"):
        evidence = rec["evidence_url"]
        if re.match(r"^https?://", evidence):
            rows.append(("Evidence", '<a href="' + esc(evidence) + '" rel="noopener">' + esc(evidence) + "</a>"))
        else:
            rows.append(("Evidence", esc(evidence)))
    return rows


def spec_html(rec: Dict[str, Any]) -> str:
    rows = "".join("<div><dt>%s</dt><dd>%s</dd></div>" % (esc(label), value) for label, value in spec_rows(rec))
    return '<dl class="spec">' + rows + "</dl>"


def links_html(rec: Dict[str, Any], detail_url: str) -> str:
    links = ['<a href="%s">Full report</a>' % esc(detail_url)]
    if rec.get("evidence_url") and re.match(r"^https?://", rec["evidence_url"]):
        links.append('<a href="%s" rel="noopener">Evidence post</a>' % esc(rec["evidence_url"]))
    return '<p class="links">' + "".join(links) + "</p>"


def drawer_html(rec: Dict[str, Any]) -> str:
    """Collapsed panel under a row.  It is in the HTML from the start; CSS folds
    it when JS is available and shows it in full otherwise."""
    detail_url = "models/%s.html" % rec["slug"]
    return "\n".join([
        '<div class="slide" id="d-%s"><div><div class="det">' % esc(rec["slug"]),
        '<div><h3 class="det-h">Probes</h3>' + probes_html(rec) + '<p class="pn">' + esc(probe_note(rec)) + "</p></div>",
        '<div><h3 class="det-h">Diagnosis</h3><p>' + esc(rec.get("diagnosis")) + "</p>"
        + evidence_html(rec) + settings_html(rec) + "</div>",
        '<div><h3 class="det-h">Throughput</h3>' + metrics_html(rec) + "</div>",
        '<div class="wide">' + spec_html(rec) + links_html(rec, detail_url) + "</div>",
        "</div></div></div>",
    ])


# ---------------------------------------------------------------------------
# Hero and leaderboard
# ---------------------------------------------------------------------------

def _held(rows: Sequence[Tuple[str, str]]) -> str:
    body = "".join("<div><dt>%s</dt><dd>%s</dd></div>" % (esc(label), esc(value)) for label, value in rows)
    return '<dl class="held">' + body + "</dl>"


def hero_html(records: Sequence[Dict[str, Any]]) -> str:
    good, bad = pick_story(records)
    if good and bad:
        title = ('<span class="h-k">Coding tok/s, %s build</span>%s tok/s &#8800;<br>usable agent'
                 % (esc(short_name(bad)), esc(headline(_coding(bad)))))
        copy = hero_copy(good, bad)
        rows = held_rows(good, bad, pick_fix(records, bad))
    elif records:
        passes = sum(1 for rec in records if rec["verdict"] == "PASS")
        fails = sum(1 for rec in records if rec["verdict"] == "FAIL")
        title = ('<span class="h-k">Local models, real hardware</span>%d configuration%s probed<br>under tool_choice="auto"'
                 % (len(records), "" if len(records) == 1 else "s"))
        tail = (" Probe counts differ between records, so this is an initial investigation and not a like-for-like ranking.")
        if _all_harness(records):
            tags = [tag for tag, _count in _tag_counts(records)]
            if tags == [LEGACY_PROTOCOL_TAG]:
                tail = (" Every record ran the same 12-case harness, so pass counts are comparable; throughput comes "
                        "from separate benchmark sessions, so this is not a like-for-like speed ranking.")
            elif len(tags) == 1:
                tail = (" Every record ran the same 12 cases under %s, so pass counts are comparable; throughput "
                        "comes from separate benchmark sessions, so this is not a like-for-like speed ranking."
                        % _tag_kind(tags[0]))
            else:
                tail = (" Every record ran the same 12 cases under different protocols (%s), so pass counts are "
                        "compared within a protocol; throughput comes from separate benchmark sessions, so this is "
                        "not a like-for-like speed ranking." % ", ".join(tags))
        copy = ('Each record is one tested configuration (model build, quant and engine) under '
                '<code>tool_choice="auto"</code>. %d passed every probe and %d failed.%s' % (passes, fails, tail))
        rows = [
            ("Records", fmt(len(records))),
            ("Machines", fmt(len(_rigs(records)))),
            ("Engines", ", ".join(sorted({rec["engine"] for rec in records if rec["engine"]}, key=str.lower)) or "n/a"),
            ("Probes", _probes_text(records)),
            ("Scope", SCOPE_TEXT),
        ]
    else:
        title = '<span class="h-k">Local models, real hardware</span>No records yet'
        copy = ("Run the probe described in the methodology on real hardware, then add the JSON record it "
                "writes to the data directory.")
        rows = [("Records", "0"), ("Scope", SCOPE_TEXT)]
    return "\n".join([
        '<section class="hero" aria-labelledby="hero-title"><div class="wrap">',
        '<div class="say"><h1 id="hero-title">' + title + "</h1>",
        "<p>" + copy + "</p>",
        _held(rows),
        "</div>",
        plot_html(records),
        "</div></section>",
    ])


def bar_html(records: Sequence[Dict[str, Any]], engines: Sequence[str]) -> str:
    """Filter bar.  Only platforms and engines that actually have records appear."""
    platforms = sorted({rec["platform"] for rec in records})

    def seg(key: str, label: str, options: Sequence[Tuple[str, str]], ram: bool = False) -> str:
        label_id = "l-" + key
        buttons = "".join(
            '<button type="button" data-v="%s" aria-pressed="%s">%s%s</button>'
            % (esc(value), "true" if index == 0 else "false", esc(text),
               '<span class="vh"> GB</span>' if ram and value != "0" else "")
            for index, (value, text) in enumerate(options))
        return ('<div class="f"><span class="fl" id="%s">%s</span>'
                '<div class="seg" role="group" aria-labelledby="%s" data-seg="%s">%s</div></div>'
                % (label_id, esc(label), label_id, key, buttons))

    parts = [
        '<div class="f f-search"><label class="fl" for="search">Search</label>'
        '<input class="inp" id="search" type="search" placeholder="Model, engine, quant" autocomplete="off" spellcheck="false"></div>',
        '<button type="button" class="btn more-b" data-more aria-expanded="false" aria-controls="more">'
        'Filters<span data-count></span>' + CHEV + "</button>",
        '<div class="more" id="more">',
    ]
    if len(platforms) > 1:
        parts.append(seg("platform", "Platform", [("all", "All")] + [(code, platform_label(code)) for code in platforms]))
    parts.append(seg("verdict", "Verdict", [("all", "All"), ("PASS", "Pass"), ("PARTIAL", "Partial"), ("FAIL", "Fail")]))
    options = ['<option value="">All engines</option>'] + ["<option>" + esc(engine) + "</option>" for engine in engines]
    parts.append('<div class="f f-engine"><label class="fl" for="engine">Engine</label>'
                 '<select class="inp" id="engine">' + "".join(options) + "</select></div>")
    parts.append(seg("ram", "Your RAM (GB)", [("0", "Any")] + [(str(size), str(size)) for size in RAM_CHOICES], ram=True))
    parts.append("</div>")
    return '<div class="bar" data-bar>' + "".join(parts) + "</div>"


def status_text(records: Sequence[Dict[str, Any]]) -> str:
    if not records:
        return "No records"
    return "%d record%s" % (len(records), "" if len(records) == 1 else "s")


def column_header() -> str:
    return ('<div class="hd" aria-hidden="true"><span>Model</span><span>Coding tok/s</span>'
            '<span>Probes passed under auto</span><span class="r">Long decode<br>tok/s</span>'
            '<span class="r">First token<br>seconds</span><span class="r">Harmonic<br>mean tok/s</span>'
            '<span class="r">RAM<br>GiB</span><span>Engine</span><span></span></div>')


def protocol_badge(rec: Dict[str, Any]) -> str:
    """The protocol a row was measured with, under its pass count: ``pass^3 · temp=default``
    or ``1-prompt · temp=0``, plus the trial tally when whole cases and single
    trials disagree (``35 of 36 trials passed (97.2%)``)."""
    tags = ['<span class="tag">%s</span>' % esc(protocol_tag(rec))]
    contrast = trial_contrast(rec)
    if contrast:
        tags.append('<span class="tag tag-t">%s</span>' % esc(contrast))
    return "".join(tags)


def row_html(rec: Dict[str, Any], model: Dict[str, Any]) -> str:
    slug = rec["slug"]
    metrics = rec["metrics"]
    detail_url = "models/%s.html" % slug
    search = " ".join([rec["display_name"], rec["model_id"], rec["variant_type"], rec["engine"],
                       rec["quant"], rec["draft_model"], rec["hardware"], rec["platform"],
                       rec["reasoning_effort"], slug, protocol_tag(rec)]).lower()
    attrs = " ".join([
        'data-platform="%s"' % esc(rec["platform"]),
        'data-verdict="%s"' % esc(rec["verdict"]),
        'data-engine="%s"' % esc(rec["engine"]),
        'data-ram="%s"' % esc(fmt(rec["ram_gib"])),
        'data-search="%s"' % esc(search),
    ])
    coding = _coding(rec)
    track = ""
    if coding is not None and model["xmax"]:
        track = '<span class="trk" aria-hidden="true"><i style="width:%.1f%%"></i></span>' % (100.0 * coding / model["xmax"])
    toggle = ('<button type="button" class="tg" data-toggle aria-expanded="false" aria-controls="d-%s">'
              '<span class="tg-t">Probes and raw output</span><span class="vh"> for %s</span>%s</button>'
              % (esc(slug), esc(rec["display_name"]), CHEV))
    cells = [
        cell("c-m", "Model", '<h4 class="nm-h" id="n-%s"><a class="nm" href="%s">%s</a></h4><span class="sub2">%s</span>'
             % (esc(slug), esc(detail_url), esc(rec["display_name"]), esc(variant_label(rec["variant_type"])))),
        cell("c-s", "Coding tok/s", '<div class="sp1">' + n_html(metrics.get("coding_tok_s"), "coding_tok_s") + track + "</div>"),
        cell("c-v", "Probes passed under auto", '<div class="pb">' + pips(rec)
             + '<span class="pw">' + verdict_html(rec) + '<span class="pc n">%s of %s</span></span>'
             % (fmt(rec["passed_cases"]), fmt(rec["total_cases"])) + protocol_badge(rec) + "</div>"),
        cell("cn", "Long decode tok/s", n_html(metrics.get("long_decode_tok_s"), "long_decode_tok_s", "tok/s")),
        cell("cn", "First token seconds", n_html(metrics.get("ttft_s"), "ttft_s", "s")),
        cell("cn", "Harmonic mean tok/s", n_html(metrics.get("hmean_tok_s"), "hmean_tok_s", "tok/s")),
        cell("cn", "RAM GiB", n_html(rec["ram_gib"], None, "GiB") + '<span data-fit></span>'),
        cell("c-e", "Engine", '<span class="eng">' + esc(rec["engine"]) + "</span>"),
        cell("c-t", "", toggle),
    ]
    return ('<article class="rec" id="%s" data-rec="%s" %s aria-labelledby="n-%s"><div class="row" data-hit>%s</div>%s</article>'
            % (esc(slug), esc(slug), attrs, esc(slug), "".join(cells), drawer_html(rec)))


def list_html(records: Sequence[Dict[str, Any]]) -> str:
    if not records:
        return ('<div class="grp"><p class="rig-empty">No records yet. Run the probe in the methodology '
                "to add the first one.</p></div>")
    model = plot_model(records)
    groups: List[Tuple[str, List[Dict[str, Any]]]] = []
    for rec in records:
        for group in groups:
            if group[0] == rec["hardware"]:
                group[1].append(rec)
                break
        else:
            groups.append((rec["hardware"], [rec]))
    out = []
    for hardware, own in groups:
        count = "%d record%s" % (len(own), "" if len(own) == 1 else "s")
        rows = "".join(row_html(rec, model) for rec in own)
        out.append('<div class="grp"><h3 class="rig"><b>%s</b><span>%s</span></h3>%s</div>'
                   % (esc(hardware), count, rows))
    return "".join(out)


def leaderboard_html(records: Sequence[Dict[str, Any]], engines: Sequence[str]) -> str:
    empty_text = ("No models match these filters." if records
                  else "No records yet. Run the probe in the methodology to add the first one.")
    reset = '<button type="button" class="btn" data-reset>Reset filters</button>' if records else ""
    return "\n".join([
        '<section id="leaderboard" aria-labelledby="lb-title"><div class="wrap">',
        '<h2 class="vh" id="lb-title">Leaderboard: tested configurations, sorted by verdict, test date, then harmonic-mean throughput</h2>',
        bar_html(records, engines),
        '<p class="st"><span id="status" aria-live="polite">' + status_text(records) + "</span>"
        ' <button type="button" class="lk" data-reset hidden>Reset</button></p>',
        column_header(),
        '<div id="list">' + list_html(records) + "</div>",
        '<div class="empty" id="empty"%s><p id="empty-t">%s</p>%s</div>' % ("" if records else " hidden", empty_text, reset),
        "</div></section>",
    ])


def protocol_intro(records: Sequence[Dict[str, Any]]) -> str:
    """The methodology's protocol sentence: what the records on the page were measured with."""
    auto = '<code>tool_choice="auto"</code>'
    groups = _tag_counts(records)
    tags = [tag for tag, _count in groups]
    if not tags or tags == [LEGACY_PROTOCOL_TAG]:
        return "Every request uses %s at <code>temperature=0</code>" % auto
    if len(tags) == 1:
        if tags[0] == "hand-run":
            return "Every request uses %s" % auto
        trials, temperature = probe_protocol(records[0])
        phrasings = phrasing_count(records[0])
        if trials > 1:
            if phrasings == trials:
                return ("Every request uses %s at %s, and every case is asked %s times, once per everyday phrasing "
                        "(<code>%s</code>): a case passes only when all %s phrasings pass"
                        % (auto, _temperature_phrase(temperature), fmt(trials), _tag_kind(tags[0]), fmt(trials)))
            return ("Every request uses %s at %s, and every case is asked %s times over %s everyday phrasings "
                    "(<code>%s</code>): a case passes only when all %s trials pass"
                    % (auto, _temperature_phrase(temperature), fmt(trials), fmt(phrasings), _tag_kind(tags[0]),
                       fmt(trials)))
        return "Every request uses %s at %s, one prompt per case" % (auto, _temperature_phrase(temperature))
    measured = ["%s record%s %s measured as %s (%s)" % (fmt(count), "" if count == 1 else "s",
                                                       "was" if count == 1 else "were", _tag_kind(tag),
                                                       _tag_description(tag))
                for tag, count in groups]
    return "Every request uses %s. %s" % (auto, "; ".join(measured))


def _order_note(records: Sequence[Dict[str, Any]]) -> str:
    """The Order rule's last sentence: how alike the records behind the table are."""
    if not _all_harness(records):
        return "Records were probed with different case counts."
    tags = [tag for tag, _count in _tag_counts(records)]
    if len(tags) > 1:
        return "Every record ran the same 12 cases; the protocol differs per row."
    if tags == [LEGACY_PROTOCOL_TAG]:
        return "Every record ran the same 12-case harness."
    return "Every record ran the same 12 cases under %s." % _tag_kind(tags[0])


def methodology_html(records: Sequence[Dict[str, Any]]) -> str:
    case_items = "".join(
        '<li><span class="c-n">%d</span><code>%s</code><span class="c-c">%s</span><span class="c-w">%s</span></li>'
        % (number, brk(case_id), esc(category.replace("_", " ")), esc(catches))
        for number, case_id, category, catches in PROBE_CASES)

    def count(mode: str) -> str:
        n = _mode_counts(records).get(mode, 0)
        return "%d record%s" % (n, "" if n == 1 else "s")

    rigs = _rigs(records)
    machines = "; ".join(rigs) if rigs else "none yet"
    means = (" In a pass^k record the per-case latency and token figures are means over the phrasings; "
             "every phrasing keeps its own figures in the record."
             if any(rec.get("measurement_mode") == PASS_POW_K_MODE for rec in records) else "")
    # A measurement mode is explained only when it has records: no "0 records" noise on an all-legacy table.
    pass_pow_k = ("<code>12case-pass-pow-k</code> (" + count(PASS_POW_K_MODE) + ") covers all 12 cases, several "
                  "phrasings each. ") if _mode_counts(records)[PASS_POW_K_MODE] else ""
    return "\n".join([
        '<section id="methodology" aria-labelledby="m-title"><div class="wrap">',
        '<div class="m-top"><div class="m-intro"><h2 id="m-title">How the 12 probes work</h2>',
        "<p>Each model configuration gets OpenAI-compatible tools and is asked to do what an agent does: "
        "call one tool, call two at once, read a result, respect a schema, and stay quiet when no tool is "
        "needed. " + protocol_intro(records) + "; the two "
        "restraint cases are negative controls in which calling a tool would be the wrong answer.</p>",
        '<dl class="rules">',
        "<div><dt>Verdict</dt><dd>PASS when every case passes. FAIL when no case outside restraint and "
        "canary passes, or when the pass rate is under 50%. Anything else is PARTIAL.</dd></div>",
        "<div><dt>Protocols</dt><dd><code>pass^k</code> asks each case as k everyday phrasings at the "
        "server's default temperature and passes a case only when all k pass; the record keeps the prompt, "
        "latency and reason of every phrasing. The earlier protocol sent one fixed prompt per case at "
        "<code>temperature=0</code> (<code>--trials 1 --temperature 0</code>) and is kept as the "
        "<code>1-prompt · temp=0</code> baseline. Each row is tagged with its protocol.</dd></div>",
        "<div><dt>RAM fit</dt><dd>A model fits when <code>ram_gib &lt;= RAM * 0.78</code>. The rest is "
        "headroom for the OS and runtime.</dd></div>",
        "<div><dt>Order</dt><dd>Verdict, then newest test date, then harmonic-mean throughput. The order "
        "is a reading aid, not a ranking. " + _order_note(records) + "</dd></div>",
        "<div><dt>Data</dt><dd>Nothing is interpolated. Missing values show as n/a." + means + " "
        "<code>12case-harness</code> (" + count(HARNESS_MODE) + ") always covers all 12 cases. " + pass_pow_k
        + "<code>manual-verified-probe</code> (" + count(HAND_RUN_MODE) + ") lists only the probes "
        "that were run by hand.</dd></div>",
        "<div><dt>Scope</dt><dd>A verdict describes one tested configuration: this model build, this quant "
        'and this engine, under <code>tool_choice="auto"</code>. It is not a verdict on the base model.</dd></div>',
        "</dl></div>",
        '<div class="m-cli"><div class="cli-h"><h3>Run it on your machine</h3>'
        '<button type="button" class="btn" data-copy="cli">Copy command</button></div>'
        '<pre id="cli">' + esc(PROBE_CLI) + "</pre></div></div>",
        '<h3 class="m-h">The 12 cases</h3><ol class="cases">' + case_items + "</ol>",
        '<div class="honesty"><h3>What these results do and do not show</h3><ul>',
        "<li>" + esc(comparability_text(records)) + "</li>",
        "<li>A failure is only attributed to the base model when a diagnosis isolates it. A broken "
        '<code>tool_choice="auto"</code> call can also come from the chat template, the parser, the quant '
        "or the engine; until that is isolated, this site records only that a failure was observed under "
        "this configuration.</li>",
        "<li>Coding tok/s is copied from the benchmark session recorded with each model. The probe harness "
        "does not measure speed, and speed is never combined with probe results into one score.</li>",
        "<li>All records so far come from these machines: " + esc(machines) + ". No other hardware has "
        "been measured.</li>",
        "</ul></div>",
        "</div></section>",
    ])


def render_index(records: Sequence[Dict[str, Any]], site_url: str,
                 engines: Sequence[str]) -> str:
    n = len(records)
    data_as_of = max((rec["tested_at"] for rec in records), default="n/a")
    when = data_as_of if DATE_RE.match(data_as_of) else None

    title = 'Local Tool Bench: tool_choice="auto" tool calling for local LLMs, measured on real hardware'
    description = ("Initial investigation of local LLM configurations (model build, quant and engine) probed "
                   'for tool calling under tool_choice=auto on real hardware, with coding tok/s reported '
                   "separately from probe pass rates. Data as of " + data_as_of + ".")

    website = {
        "@context": "https://schema.org", "@type": "WebSite",
        "name": SITE_TITLE, "url": site_url + "/", "description": tagline(records),
        "publisher": _org(),
    }
    itemlist = {
        "@context": "https://schema.org", "@type": "ItemList",
        "name": SITE_TITLE + " tested configurations", "numberOfItems": n,
        "itemListElement": [
            {"@type": "ListItem", "position": index + 1, "name": rec["display_name"],
             "url": "%s/models/%s.html" % (site_url, rec["slug"])}
            for index, rec in enumerate(records)
        ],
    }
    variable_measured: List[str] = []
    for rec in records:
        for key in rec["metrics"]:
            if key not in variable_measured:
                variable_measured.append(key)
    dataset = {
        "@context": "https://schema.org", "@type": "Dataset",
        "name": SITE_TITLE + ": local LLM tool calling results",
        "description": "Initial investigation: tool_choice=\"auto\" compatibility results for %d local model "
                       "configuration(s) (model build, quant and engine), with throughput metrics kept "
                       "separate from probe verdicts and raw failure diagnostics." % n,
        "url": site_url + "/",
        "dateModified": when,
        "keywords": ["local LLM", "tool calling", "tool_choice", "GGUF", "leaderboard"] + sorted(engines),
        "creator": _org(),
        "isAccessibleForFree": True,
        "variableMeasured": variable_measured,
        "distribution": {
            "@type": "DataDownload", "contentUrl": site_url + "/data.json",
            "encodingFormat": "application/json",
        },
    }
    head_extra = "\n".join([jsonld(website), jsonld(itemlist), jsonld(dataset)])

    return "\n".join([
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        _head(title, description, site_url + "/", "style.css", "website", head_extra),
        "</head>",
        "<body>",
        '<a class="skip" href="#main">Skip to content</a>',
        _header(""),
        '<main id="main" tabindex="-1">',
        hero_html(records),
        leaderboard_html(records, engines),
        methodology_html(records),
        "</main>",
        _footer("", records),
        '<script src="app.js"></script>',
        "</body>",
        "</html>",
        "",
    ])


# ---------------------------------------------------------------------------
# Detail report pages
# ---------------------------------------------------------------------------

def metrics_table(rec: Dict[str, Any]) -> str:
    rows = "".join(
        '<tr><td data-label="Metric">%s</td><td data-label="Key" class="col-key"><code>%s</code></td>'
        '<td data-label="Value" class="cell-num">%s</td></tr>'
        % (esc(label), esc(key), n_html(rec["metrics"][key], key, unit))
        for key, label, unit in metric_rows(rec))
    if not rows:
        rows = '<tr><td colspan="3">No metrics recorded.</td></tr>'
    return "\n".join([
        '<table class="tbl met-t">',
        '<caption class="vh">Throughput and quality metrics recorded for this configuration</caption>',
        '<thead><tr><th scope="col">Metric</th><th scope="col" class="col-key">Metric key</th>'
        '<th scope="col" class="cell-num">Value</th></tr></thead>',
        "<tbody>" + rows + "</tbody>",
        "</table>",
    ])


def cases_table(rec: Dict[str, Any]) -> str:
    rows = []
    for number, case in enumerate(rec["cases"], 1):
        passed = bool(case.get("passed"))
        note = "Forced run skipped because auto passed" if case.get("skipped_auto_passed") else case_note(case, with_tokens=True)
        raw = case.get("raw_content_preview")
        raw_html = '<pre class="raw"><code>' + esc(raw) + "</code></pre>" if raw else '<span class="mut">n/a</span>'
        result = verdict_html({"verdict": "PASS" if passed else "FAIL"})
        tally = trial_tally_text(case)
        if tally and case.get("category") != "canary":
            result += '<span class="trl">%s of %s phrasings</span>' % (fmt(case.get("trials_passed")), fmt(case.get("trials_total")))
        rows.append(
            '<tr class="%s"><td class="cell-n">%d</td>'
            '<td data-label="Case" class="cell-case"><code>%s</code></td>'
            '<td data-label="Category">%s</td>'
            '<td data-label="Result" class="cell-result">%s</td>'
            '<td data-label="Latency" class="cell-num">%s</td>'
            '<td data-label="Tokens in / out" class="cell-num">%s / %s</td>'
            '<td data-label="Note">%s</td>'
            '<td data-label="Raw snippet" class="cell-raw">%s</td></tr>'
            % ("pass" if passed else "fail", number, brk(case["case_id"]), esc(case["category"]), result,
               (("%d ms" % case["latency_ms"]) if _is_int(case.get("latency_ms")) else '<span class="mut">n/a</span>'),
               display(case.get("prompt_tokens")), display(case.get("completion_tokens")),
               (note or '<span class="mut">n/a</span>') + trials_html(case), raw_html))
    return "\n".join([
        '<table class="tbl case-t">',
        '<caption class="vh">Every probe run against this configuration</caption>',
        '<thead><tr><th scope="col" class="col-n">#</th><th scope="col">Case</th><th scope="col">Category</th>'
        '<th scope="col">Result</th><th scope="col" class="cell-num">Latency</th><th scope="col">Tokens (in / out)</th>'
        "<th scope=\"col\">Note</th><th scope=\"col\">Raw snippet</th></tr></thead>",
        "<tbody>" + "".join(rows) + "</tbody>",
        "</table>",
    ])


def render_detail(rec: Dict[str, Any], records: Sequence[Dict[str, Any]], site_url: str) -> str:
    slug = rec["slug"]
    index = [r["slug"] for r in records].index(slug)
    prev_rec = records[index - 1] if index > 0 else None
    next_rec = records[index + 1] if index + 1 < len(records) else None
    page_url = "%s/models/%s.html" % (site_url, slug)
    metrics = rec["metrics"]
    mode = rec.get("measurement_mode") or "n/a"

    coding = display(metrics.get("coding_tok_s"), "coding_tok_s")
    hmean = display(metrics.get("hmean_tok_s"), "hmean_tok_s")
    speed = ("No throughput metrics recorded." if coding == "n/a" and hmean == "n/a"
             else "Coding %s tok/s, harmonic mean %s tok/s." % (coding, hmean))
    trials, _temperature = probe_protocol(rec)
    # pass^k records say so wherever the pass count is stated: a 12/12 there means 12 cases at k of k phrasings.
    measured_as = ", measured as %s" % protocol_text(rec) if trials > 1 else ""
    title = '%s: %s under tool_choice="auto" · %s' % (rec["display_name"], rec["verdict"], SITE_TITLE)
    description = ("%s: %s, %s/%s probes passed under tool_choice=auto on %s%s. Engine %s, quant %s. %s Tested %s." % (
        rec["display_name"], rec["verdict"], fmt(rec["passed_cases"]), fmt(rec["total_cases"]), rec["hardware"],
        " (%s)" % protocol_tag(rec) if trials > 1 else "", rec["engine"], rec["quant"], speed, rec["tested_at"]))
    summary = ("%s: %s of %s probes passed under tool_choice=auto (auto pass rate %s%%) on %s as one tested "
               "configuration (%s, %s, %s)%s. %s"
               % (rec["verdict"], fmt(rec["passed_cases"]), fmt(rec["total_cases"]),
                  fmt(rec["auto_tool_pass_rate"]), rec["hardware"], rec["display_name"], rec["quant"],
                  rec["engine"], measured_as, rec["diagnosis"]))
    dataset = {
        "@context": "https://schema.org", "@type": "Dataset",
        "name": '%s: tool_choice="auto" probe record' % rec["display_name"],
        "description": summary,
        "url": page_url,
        "dateModified": rec["tested_at"],
        "keywords": ["local LLM", "tool calling", "tool_choice", rec["variant_type"], rec["platform"], rec["engine"]],
        "creator": _org(),
        "identifier": rec["model_id"],
        "isAccessibleForFree": True,
        "distribution": {
            "@type": "DataDownload", "contentUrl": site_url + "/data.json",
            "encodingFormat": "application/json",
        },
    }
    if metrics:
        dataset["variableMeasured"] = list(metrics.keys())
    tech = {
        "@context": "https://schema.org", "@type": "TechArticle",
        "headline": '%s: tool_choice="auto" %s on %s' % (rec["display_name"], rec["verdict"], rec["hardware"]),
        "description": summary,
        "datePublished": rec["tested_at"],
        "dateModified": rec["tested_at"],
        "author": _org(),
        "publisher": _org(),
        "articleBody": summary,
        "about": rec["display_name"],
        "mentions": rec["engine"],
        "mainEntityOfPage": page_url,
    }
    head_extra = jsonld(dataset) + "\n" + jsonld(tech)

    pager = []
    if prev_rec:
        pager.append('<a class="pager-prev" href="%s.html">&larr; %s</a>'
                     % (esc(prev_rec["slug"]), esc(prev_rec["display_name"])))
    pager.append('<a class="pager-back" href="../index.html#leaderboard">Back to leaderboard</a>')
    if next_rec:
        pager.append('<a class="pager-next" href="%s.html">%s &rarr;</a>'
                     % (esc(next_rec["slug"]), esc(next_rec["display_name"])))

    evidence = rec.get("evidence_url") or ""
    evidence_link = ""
    if evidence and re.match(r"^https?://", evidence):
        evidence_link = '<p class="evidence">Evidence: <a href="' + esc(evidence) + '" rel="noopener">' + esc(evidence) + "</a></p>"

    return "\n".join([
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        _head(title, description, page_url, "../style.css", "article", head_extra),
        "</head>",
        "<body>",
        '<a class="skip" href="#main">Skip to content</a>',
        _header("../"),
        '<main id="main" class="rep" tabindex="-1"><div class="wrap">',
        '<nav class="crumb" aria-label="Breadcrumb"><a href="../index.html#leaderboard">Leaderboard</a>'
        '<span aria-hidden="true">/</span><span aria-current="page">' + esc(rec["display_name"]) + "</span></nav>",
        "<article>",
        '<p class="eyebrow">Report · tested ' + _time(rec["tested_at"]) + " · measured by <code>" + esc(mode) + "</code></p>",
        "<h1>" + esc(rec["display_name"]) + "</h1>",
        '<p class="lede">' + verdict_html(rec) + ' <span class="pc n">' + fmt(rec["passed_cases"]) + " of "
        + fmt(rec["total_cases"]) + '</span> probes passed under <code>tool_choice="auto"</code> on '
        + esc(rec["hardware"]) + (". Measured as " + esc(protocol_text(rec)) if trials > 1 else "")
        + ". This verdict describes the tested configuration (model build, quant and "
        "engine), not the base model in general.</p>",
        '<p class="id-line">Model ID <code>' + brk(rec["model_id"]) + "</code></p>",
        '<section id="configuration" aria-labelledby="h-config"><h2 id="h-config">Configuration</h2>'
        + spec_html(rec) + "</section>",
        '<section id="diagnosis" aria-labelledby="h-diag"><h2 id="h-diag">Diagnosis</h2>'
        '<p class="diag">' + esc(rec.get("diagnosis")) + "</p>" + evidence_link + settings_html(rec) + "</section>",
        '<section id="evidence" aria-labelledby="h-evid"><h2 id="h-evid">Raw failure evidence</h2>'
        + evidence_html(rec) + "</section>",
        '<section id="cases" aria-labelledby="h-cases"><h2 id="h-cases">Case-by-case results</h2>'
        '<p class="sec-note">Measured by <code>' + esc(mode) + "</code>. " + esc(probe_note(rec)) + "</p>"
        + cases_table(rec) + "</section>",
        '<section id="metrics" aria-labelledby="h-metrics"><h2 id="h-metrics">Metrics</h2>'
        '<p class="sec-note">Copied verbatim from the benchmark session recorded with this model; the probe '
        "harness does not measure speed.</p>" + metrics_table(rec) + "</section>",
        '<section id="provenance" aria-labelledby="h-prov"><h2 id="h-prov">Provenance</h2>'
        '<p class="diag">' + esc(rec.get("source_note")) + "</p></section>",
        "</article>",
        '<nav class="pager" aria-label="Model reports">' + "".join(pager) + "</nav>",
        "</div></main>",
        _footer("../", records),
        '<script src="../app.js"></script>',
        "</body>",
        "</html>",
        "",
    ])


# ---------------------------------------------------------------------------
# data.json, llms.txt, robots.txt, sitemap.xml
# ---------------------------------------------------------------------------

def render_data_json(records: Sequence[Dict[str, Any]], site_url: str) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "site_url": site_url,
        "model_count": len(records),
        "models": list(records),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _llm_metrics(rec: Dict[str, Any]) -> str:
    parts = []
    for key, value in rec["metrics"].items():
        unit = metric_unit(key)
        if key in ("zh_tok_s", "en_tok_s", "long_decode_tok_s", "cold_prefill_tok_s",
                   "low_coding_tok_s", "low_zh_tok_s"):
            unit = ""  # follows "Coding x tok/s," in the same list
        parts.append("%s %s%s" % (metric_label(key), fmt(value), unit))
    return ", ".join(parts)


def render_llms_txt(records: Sequence[Dict[str, Any]], site_url: str) -> str:
    data_as_of = max((rec["tested_at"] for rec in records), default="n/a")
    tags = [tag for tag, _count in _tag_counts(records)]
    if _all_harness(records) and len(tags) == 1:
        if tags == [LEGACY_PROTOCOL_TAG]:
            compared = ("Every record ran the same 12-case harness, so probe pass counts are directly comparable; "
                        "throughput comes from separate benchmark sessions, so the table is not a like-for-like speed "
                        "ranking.")
        else:
            compared = ("Every record ran the same 12 cases under %s (%s), so probe pass counts are directly "
                        "comparable; throughput comes from separate benchmark sessions, so the table is not a "
                        "like-for-like speed ranking." % (_tag_kind(tags[0]), _tag_description(tags[0])))
    elif _all_harness(records):
        compared = ("Records ran the same 12 cases under different protocols (%s), so pass counts are compared "
                    "within a protocol and not across; throughput comes from separate benchmark sessions, so the "
                    "table is not a like-for-like speed ranking." % ", ".join(tags))
    else:
        compared = ("Records use different probe counts (12-case harness versus hand-run probes), so they are not "
                    "a like-for-like ranking.")
    lines = [
        "# " + SITE_TITLE,
        "",
        '> tool_choice="auto" compatibility results for local LLM configurations (model build, quant and engine), '
        "measured on real hardware, not just tok/s. Data as of %s." % data_as_of,
        "",
        "Scope: " + scope_note(records) + " Each record is one tested configuration under tool_choice=\"auto\"; "
        "a verdict is not a verdict on the base model. " + compared + " Coding tok/s comes from each model's "
        "benchmark session, not from the probe harness, and is reported separately from probe pass rates; "
        "records without a measured coding tok/s are not plotted.",
        "",
        "The harness defines 12 cases (single calls, parallel calls, multi-turn round trips, strict schemas, "
        "optional arguments, restraint, numeric types, ambiguous tool selection and a forced-vs-auto canary). "
        "Protocols: pass^k asks each case as k everyday phrasings at the server's default temperature and passes "
        "a case only when all k pass (measurement_mode 12case-pass-pow-k, with trial_results per phrasing); the "
        "earlier 12case-harness protocol sent one fixed prompt per case at temperature=0 and is kept as the "
        "1-prompt · temp=0 baseline. "
        "Verdict rule: PASS when every case passes; FAIL when zero non-restraint cases pass or the auto pass "
        "rate is below 50%; otherwise PARTIAL. Manual-verified-probe records list only the probes actually run, "
        "and nothing is interpolated or invented.",
        "",
        "## Models (%d)" % len(records),
        "",
    ]
    if not records:
        lines.append("No models recorded yet.")
    for rec in records:
        url = "%s/models/%s.html" % (site_url, rec["slug"])
        lines.append("- [%s](%s): %s %s/%s probes. Variant: %s (%s). Engine: %s. Quant: %s. Draft model: %s. Tested: %s." % (
            rec["display_name"], url, rec["verdict"], fmt(rec["passed_cases"]), fmt(rec["total_cases"]),
            variant_label(rec["variant_type"]), rec["variant_type"], rec["engine"], rec["quant"],
            rec["draft_model"], rec["tested_at"]))
        lines.append("  Hardware: %s, %s GiB RAM. Platform: %s. Reasoning effort: %s. %s." % (
            rec["hardware"], fmt(rec["ram_gib"]), platform_label(rec["platform"]), rec["reasoning_effort"],
            _llm_metrics(rec) or "No throughput metrics recorded"))  # the sentence adds the period
        extra = []
        fallback = rec.get("forced_fallback_passed")
        if fallback is not None:
            extra.append("forced_fallback_passed=%s" % ("true" if fallback else "false"))
        extra.append("measurement_mode=%s" % (rec.get("measurement_mode") or "n/a"))
        if rec.get("measurement_mode") in (HARNESS_MODE, PASS_POW_K_MODE):
            extra.append("protocol: %s" % protocol_tag(rec))
            if probe_protocol(rec)[0] > 1:
                trials_passed, trials_total = trial_tally(rec)
                extra.append("pass^k rate %s%%, single-trial rate %s%% (%s of %s trials)" % (
                    fmt(pass_pow_k_rate(rec)), fmt(single_trial_rate(rec)), fmt(trials_passed), fmt(trials_total)))
        extra.append("probes run: %s" % ", ".join(
            "%s (%s%s)" % (case["case_id"], "pass" if case.get("passed") else "fail",
                           (", " + trial_tally_text(case)) if trial_tally_text(case) and case.get("category") != "canary" else "")
            for case in rec["cases"]))
        lines.append("  %s" % "; ".join(extra) + ".")
        lines.append("  Diagnosis: %s" % rec["diagnosis"])
        if rec.get("evidence_url"):
            lines.append("  Evidence: %s" % rec["evidence_url"])
        lines.append("")
    case_ids = ", ".join("%d) %s" % (number, case_id) for number, case_id, _c, _d in PROBE_CASES)
    lines.extend([
        "## Methodology",
        "",
        "The harness offers OpenAI-compatible tools and checks 12 cases under tool_choice=auto: " + case_ids + ". "
        "Verdict rule: PASS when every case passes; FAIL when zero non-restraint cases pass or the auto pass rate "
        "is below 50%; otherwise PARTIAL. RAM fit rule: a model fits R GB when ram_gib <= R * 0.78.",
        "",
        "Reproduce a run:",
        "",
        PROBE_CLI,
        "",
        "## Data",
        "",
        "- [Leaderboard](%s/): full comparison table, filters and failure diagnostics." % site_url,
        "- [data.json](%s/data.json): all records verbatim, schema_version %s." % (site_url, SCHEMA_VERSION),
        "",
    ])
    return clean_text("\n".join(lines))


def render_robots(site_url: str) -> str:
    return "User-agent: *\nAllow: /\nSitemap: %s/sitemap.xml\n" % site_url


def render_sitemap(records: Sequence[Dict[str, Any]], site_url: str) -> str:
    ns = "http://www.sitemaps.org/schemas/sitemap/0.9"
    ET.register_namespace("", ns)
    root = ET.Element("{%s}urlset" % ns)
    data_as_of = max((rec["tested_at"] for rec in records), default=None)
    entries = [(site_url + "/", data_as_of)]
    for rec in records:
        entries.append(("%s/models/%s.html" % (site_url, rec["slug"]), rec["tested_at"]))
    for loc, lastmod in entries:
        url = ET.SubElement(root, "{%s}url" % ns)
        ET.SubElement(url, "{%s}loc" % ns).text = loc
        if lastmod:
            ET.SubElement(url, "{%s}lastmod" % ns).text = lastmod
    if hasattr(ET, "indent"):
        ET.indent(root)
    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + body + "\n"


# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------

STYLE_CSS = r"""/* Local Tool Bench: Lab Spec Sheet. Light and dark themes. No external resources. */
:root { --bg:#ffffff; --sf:#edf3f7; --field:#ffffff; --hover:#f1f5f8; --ink:#0b1b28; --ink2:#33475a; --mut:#54677a; --ln:#d3dee6; --ln2:#a5b7c5; --grid:#dbe6ee; --ok:#0d5bbf; --bad:#cf2411; --on-bad:#fff; --part:#855000; --fit:#0d5bbf; --fit-bg:#e6f0fb; --focus:#0d5bbf; --warn:#6b4500; --warn-bg:#fbeecb; --cond:"Avenir Next Condensed", "Roboto Condensed", "Arial Narrow", "Helvetica Neue", Arial, sans-serif; --sans:"Avenir Next", "Segoe UI", Roboto, Helvetica, Arial, sans-serif; --mono:ui-monospace, "SF Mono", Menlo, Consolas, monospace; --max:1320px; --pad:24px; color-scheme:light; }
[data-theme="dark"] { --bg:#0f1c27; --sf:#172935; --field:#142530; --hover:#1a2d3a; --ink:#eaf2f8; --ink2:#c0d0dc; --mut:#93a8b8; --ln:#263b4a; --ln2:#48606f; --grid:#223745; --ok:#7fb6ff; --bad:#ff8069; --on-bad:#2b0d06; --part:#ecb65a; --fit:#9cc6ff; --fit-bg:#17324d; --focus:#9cc6ff; --warn:#f2d28a; --warn-bg:#3a2f16; color-scheme:dark; }

/* ---------- base ---------- */
*, *::before, *::after { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; scroll-padding-top: 64px; }
@media (prefers-reduced-motion: no-preference) { html { scroll-behavior: smooth; } }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.5 var(--sans); -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility; }
/* Safety net only. Every rule below keeps its content inside the viewport by itself; this just guarantees
   that a stray long token can never produce a horizontal scrollbar. */
html, body { overflow-x: clip; }
h1, h2, h3, h4, p, dl, dd, ol, ul, pre, figure { margin: 0; padding: 0; }
ol, ul { list-style: none; }
h1, h2, h3, h4 { text-wrap: balance; }
code, pre { font-family: var(--mono); font-size: .92em; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; }
pre code { font: inherit; }
a { color: inherit; text-decoration: underline; text-decoration-color: var(--ln2); text-decoration-thickness: 1px; text-underline-offset: .2em; }
a:hover { text-decoration-color: currentColor; }
:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
[hidden] { display: none !important; }
button, input, select { font: inherit; color: inherit; margin: 0; }
button { cursor: pointer; }
.n { font-variant-numeric: lining-nums tabular-nums; }
.mut { color: var(--mut); }
.vh { position: absolute; width: 1px; height: 1px; margin: -1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
.skip { position: absolute; left: 12px; top: -60px; z-index: 60; padding: 8px 12px; background: var(--ink); color: var(--bg); }
.skip:focus { top: 8px; }

/* ---------- controls ---------- */
.f { display: flex; flex-direction: column; gap: 5px; min-width: 0; }
.fl { font-size: 12px; line-height: 1.2; color: var(--mut); white-space: nowrap; }
.seg { display: inline-flex; border: 1px solid var(--ln2); background: var(--field); overflow: hidden; }
.seg button { height: 30px; padding: 0 10px; border: 0; border-left: 1px solid var(--ln); background: none; color: var(--ink2); font-size: 13px; line-height: 1; white-space: nowrap; }
.seg button:first-child { border-left: 0; }
.seg button:hover { color: var(--ink); background: var(--hover); }
.seg button[aria-pressed="true"], .seg button[aria-pressed="true"]:hover { background: var(--ink); color: var(--bg); }
.seg button:disabled { color: var(--mut); cursor: default; }
.seg button:focus-visible { outline-offset: -3px; }
.inp { height: 32px; width: 100%; min-width: 0; padding: 0 10px; border: 1px solid var(--ln2); background: var(--field); font-size: 13px; }
.inp::placeholder { color: var(--mut); opacity: 1; }
select.inp { padding-right: 6px; cursor: pointer; }
.btn { height: 30px; padding: 0 12px; border: 1px solid var(--ln2); background: var(--field); color: var(--ink); font-size: 13px; line-height: 1; white-space: nowrap; }
.btn:hover { border-color: var(--ink); }
.lk { padding: 0; border: 0; background: none; text-decoration: underline; text-underline-offset: .2em; }

/* ---------- page frame ---------- */
.wrap { max-width: var(--max); margin: 0 auto; padding: 0 var(--pad); }
.top { border-bottom: 2px solid var(--ink); }
.top .wrap { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 24px; min-height: 44px; padding-top: 6px; padding-bottom: 6px; }
.wm { font: 700 20px var(--cond); text-decoration: none; white-space: nowrap; margin-right: auto; }
.top nav { display: flex; flex-wrap: wrap; gap: 2px 20px; font-size: 14px; }
.top nav a { color: var(--ink2); text-decoration: none; }
.top nav a:hover { color: var(--ink); text-decoration: underline; }
#theme { min-width: 62px; }
#theme .t-l::before { content: "Dark"; }
[data-theme="dark"] #theme .t-l::before { content: "Light"; }
html:not(.js) #theme { display: none; }

/* ---------- hero ---------- */
.hero .wrap { display: grid; grid-template-columns: minmax(0, 440px) minmax(0, 1fr); gap: 20px 44px; padding-top: 8px; padding-bottom: 8px; }
h1 { font: 700 52px/.95 var(--cond); letter-spacing: -.01em; }
.h-k { display: block; margin-bottom: 8px; font: 600 11px/1.2 var(--sans); letter-spacing: .12em; text-transform: uppercase; color: var(--mut); }
.say > p { margin-top: 10px; line-height: 1.45; color: var(--ink2); }
.held { margin-top: 10px; border-top: 1px solid var(--ink); font-size: 13px; }
.held > div { display: grid; grid-template-columns: 84px minmax(0, 1fr); gap: 10px; padding: 1px 0; border-bottom: 1px solid var(--ln); }
.held dt { color: var(--mut); }
.held dd { overflow-wrap: anywhere; }

/* ---------- scatter plot ---------- */
.plot { margin: 0; display: flex; flex-direction: column; min-width: 0; border: 1px solid var(--ln2); padding: 10px 14px 8px; }
.plot figcaption { font-weight: 600; font-size: 14px; }
.pnote { display: block; margin-top: 1px; font-weight: 400; font-size: 12.5px; line-height: 1.3; color: var(--mut); }
.pl { --xmax: var(--x-desk); position: relative; flex: 1; min-height: 205px; margin-top: 6px; padding: 0 0 38px 66px; display: flex; }
.area { position: relative; flex: 1; min-width: 0; border-left: 1px solid var(--ink); border-bottom: 1px solid var(--ink); background-image: linear-gradient(to right, var(--grid) 1px, transparent 1px), linear-gradient(to bottom, var(--grid) 1px, transparent 1px); background-size: calc(100% * 10 / var(--xmax)) 100%, 100% 12.5%; }
.yl { position: absolute; left: 0; font-size: 12.5px; line-height: 16px; color: var(--mut); }
.y1 { top: 20px; }
.y0 { bottom: 58px; }
.xs { position: absolute; left: 66px; right: 0; bottom: 0; height: 36px; font-size: 12.5px; color: var(--mut); }
.xs span { position: absolute; top: 3px; left: calc(100% * var(--v) / var(--xmax)); transform: translateX(-50%); font-variant-numeric: tabular-nums; }
.xs em { position: absolute; left: 0; bottom: 0; font-style: normal; }
.pt { position: absolute; left: calc(100% * var(--v) / var(--xmax)); width: 14px; height: 14px; margin: -7px 0 0 -7px; border-radius: 50%; background: var(--ok); }
.pt.no { border-radius: 0; transform: rotate(45deg); background: var(--bad); }
.lbl { position: absolute; left: calc(100% * var(--v) / var(--xmax)); font-size: 13px; line-height: 1.3; white-space: nowrap; background: var(--bg); }
.lbl b { display: block; font: 700 19px/1.15 var(--cond); }
/* A label's box ends clear of its own marker (the FAIL diamond reaches 9.9px left of centre): the text
   keeps its 16px distance because the padding shrinks by the same amount the box moves. */
.lbl.le { transform: translate(calc(-100% - 11px), -50%); text-align: right; padding-right: 5px; }
.lbl.be { transform: translate(-60%, 12px); }
.lbl.no { color: var(--bad); }
.lbl.no b { font-size: 30px; line-height: 1; }
.drop { position: absolute; left: calc(100% * var(--v) / var(--xmax)); width: 0; border-left: 2px dashed var(--ink); }
.same { position: absolute; left: calc(100% * var(--v) / var(--xmax)); transform: translate(-100%, -50%); padding: 2px 14px 2px 0; font-size: 13px; color: var(--ink2); text-align: right; white-space: nowrap; background: var(--bg); }
.none { position: absolute; inset: 0; display: grid; place-items: center; color: var(--mut); }

/* ---------- leaderboard ---------- */
#leaderboard { border-top: 1px solid var(--ln); }
#leaderboard .wrap { padding-top: 0; padding-bottom: 52px; }
.bar { display: flex; align-items: flex-end; gap: 14px; padding-top: 4px; }
.more { display: flex; flex: 1 1 auto; flex-wrap: wrap; align-items: flex-end; gap: 10px 14px; min-width: 0; }
.f-search { flex: 1 1 160px; max-width: 520px; }
.f-engine { width: 132px; }
.more-b { display: none; }
.st { display: flex; flex-wrap: wrap; gap: 2px 14px; margin: 1px 0; font-size: 13px; color: var(--mut); min-height: 19.5px; }
.r { text-align: right; }
.hd, .row { gap: 0 14px; }
.hd { display: grid; align-items: end; padding: 3px 0 5px; font-size: 12px; line-height: 1.3; color: var(--mut); border-bottom: 1px solid var(--ink); }
.rig { display: flex; flex-wrap: wrap; gap: 0 14px; align-items: baseline; margin: 0; padding: 4px 10px; background: var(--ink); color: var(--bg); font-size: 13px; }
.rig b { font: 700 16px/1.3 var(--cond); }
.rig-empty { margin: 0; padding: 14px 10px; border-bottom: 1px solid var(--ln2); color: var(--mut); }
[data-rec] { border-bottom: 1px solid var(--ln2); color: var(--ink); }
.row:hover { background: var(--hover); }
[data-rec].fits { background: var(--fit-bg); }
.sp1 { display: grid; grid-template-columns: 50px minmax(0, 1fr); gap: 8px; align-items: center; }
.sp1 .n { font: 700 21px/1.2 var(--cond); }
.trk { height: 12px; background: var(--sf); }
.trk i { display: block; height: 100%; background: var(--ink); }
.pb { display: grid; grid-template-columns: 84px minmax(0, 1fr); gap: 1px 10px; align-items: center; justify-content: start; }
.pb .pips i { flex: 1 1 0; height: 16px; background: var(--ok); }
.pb .pips .off { background: repeating-linear-gradient(135deg, var(--bad) 0 2px, transparent 2px 5px); border: 1.5px solid var(--bad); }
.pw { display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px 5px; min-width: 0; }
.vd { font: 700 17px/1.2 var(--cond); color: var(--ok); }
.vd-fail { padding: 1px 7px; background: var(--bad); color: var(--on-bad); }
.vd-partial { color: var(--part); }
.pc { font-size: 13px; color: var(--ink2); white-space: nowrap; }
/* Protocol micro-tags span the whole probes cell under the verdict, so the row keeps its height. */
.tag { grid-column: 1 / -1; min-width: 0; max-width: 100%; font-size: 11px; line-height: 1.25; color: var(--mut); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tag-t { color: var(--ink2); font-weight: 600; }
.trl { display: block; margin-top: 2px; font-size: 12px; font-weight: 400; color: var(--mut); }
/* Per-phrasing results of a pass^k case (report pages): open when the case failed, one line when it passed. */
.trials { margin-top: 6px; max-width: 100%; min-width: 0; font-size: 13px; }
.trials summary { color: var(--ink2); }
.trials summary:hover { color: var(--ink); }
.trials ol { margin-top: 6px; display: grid; gap: 6px; }
.trials li { padding: 5px 10px; border-left: 2px solid var(--ln2); line-height: 1.45; color: var(--ink2); overflow-wrap: anywhere; min-width: 0; }
.trials li.ok { border-left-color: var(--ok); }
.trials li.bad { border-left-color: var(--bad); }
.trials li > b { color: var(--ink); }
.trials .tl { color: var(--mut); font-variant-numeric: tabular-nums; }
.trials .phr { display: block; }
.trials .why { display: block; color: var(--bad); }
.trials pre.raw { margin-top: 6px; }
.cn .n { font: 600 18px/1.2 var(--cond); }
.row .cn small { display: none; }
[data-fit] { display: block; font-size: 12px; font-weight: 600; color: var(--fit); }
[data-fit]:empty { display: none; }
.nofit [data-fit] { font-weight: 400; color: var(--mut); }
.nofit .nm { font-weight: 500; }
.pips { display: flex; gap: 2px; }
.pips i { flex: none; width: 6px; height: 10px; background: var(--ink); }
.row { display: grid; align-items: center; }
.k { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
.c { position: relative; min-width: 0; }
.cn { white-space: nowrap; }
.c small { font-size: 12px; color: var(--mut); }
.sub2 { display: block; font-size: 13px; line-height: 1.4; color: var(--mut); overflow-wrap: break-word; }
.nm-h { margin: 0; font-size: 15px; font-weight: 600; line-height: 1.3; }
.nm { font-weight: 600; line-height: 1.3; text-decoration: none; overflow-wrap: anywhere; }
a.nm:hover { text-decoration: underline; }
.eng { overflow-wrap: anywhere; }

/* ---------- record parts ---------- */
.ic { width: 12px; height: 12px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.chev { width: 14px; height: 14px; fill: none; stroke: currentColor; stroke-width: 1.4; stroke-linecap: round; stroke-linejoin: round; transition: transform .18s; }
[data-open] .chev { transform: rotate(180deg); }
.tg { display: inline-flex; align-items: center; justify-content: center; gap: 8px; width: 28px; height: 28px; padding: 0; border: 0; background: none; color: var(--mut); }
.tg-t { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
.tg:hover { color: var(--ink); background: var(--hover); }
[data-hit] { cursor: pointer; }
.slide { display: grid; grid-template-rows: 0fr; visibility: hidden; transition: grid-template-rows .22s ease-out, visibility .22s; }
[data-open] > .slide { grid-template-rows: 1fr; visibility: visible; }
.slide > div { min-height: 0; min-width: 0; overflow: hidden; }
.nofit { --ink: var(--mut); --ink2: var(--mut); }
.det { display: grid; min-width: 0; cursor: auto; font-size: 14px; }
.det > * { min-width: 0; }
.det-h { font: 700 18px/1.2 var(--cond); padding-bottom: 5px; border-bottom: 2px solid var(--ink); margin-bottom: 8px; }
.det h3.det-h + .met, .det h3.det-h + .probes { margin-top: -8px; }
.det p { color: var(--ink2); max-width: 70ch; }
.det .cap, .det .pn { font-size: 13px; color: var(--mut); margin-top: 8px; }
.probes li { display: grid; grid-template-columns: 12px minmax(0, 1fr) auto; gap: 1px 9px; align-items: center; }
.probes .ok .ic { color: var(--ok); }
.probes .bad .ic, .probes .bad code { color: var(--bad); }
.probes code { font-size: 13px; overflow-wrap: anywhere; }
.probes .note { grid-column: 2 / -1; font-size: 13px; line-height: 1.4; color: var(--mut); }
.lat { font-size: 12.5px; color: var(--mut); font-variant-numeric: tabular-nums; white-space: nowrap; }
.lb { display: none; }
.tk { white-space: nowrap; }
.tk.long { white-space: normal; overflow-wrap: break-word; }
.sp { color: var(--mut); }
.need { color: var(--ink); border-bottom: 2px solid var(--ink); }
.gap { display: inline-block; white-space: nowrap; user-select: none; font-family: var(--sans); font-size: .82em; font-weight: 600; line-height: 1.35; padding: 0 .5em; margin: 0 .25em; color: var(--bad); border: 1.5px dashed var(--bad); }
.dl { display: grid; grid-template-columns: 44px minmax(0, 1fr); gap: 10px; padding: 9px 12px; line-height: 1.75; }
.dl + .dl { border-top: 1px solid var(--ln); }
.dl code { font-size: 13px; }
.dk { font-size: 13px; color: var(--mut); }
.got .dk { color: var(--bad); font-weight: 600; }
.diff { margin-top: 12px; border: 1px solid var(--ink); }
.set { margin-top: 14px; }
.set > div { display: grid; grid-template-columns: minmax(0, 1fr); gap: 2px 14px; padding: 7px 0; border-top: 1px solid var(--ln); }
.set dt code { white-space: nowrap; font-size: 13px; }
.set .bad dd b, .set .bad dd code { color: var(--bad); }
.met dt { color: var(--mut); }
.met > div { display: flex; justify-content: space-between; gap: 12px; padding: 5px 0; border-bottom: 1px solid var(--ln); }
.met .n { font-weight: 600; }
.met small { font-size: 12px; color: var(--mut); }
.wide { grid-column: 1 / -1; }
.spec { columns: 2; column-gap: 36px; padding-top: 10px; border-top: 1px solid var(--ln2); font-size: 13px; }
.spec > div { display: grid; grid-template-columns: 124px minmax(0, 1fr); gap: 10px; padding: 5px 0; break-inside: avoid; }
.spec dt { color: var(--mut); }
.spec dd { overflow-wrap: anywhere; min-width: 0; }
.links { display: flex; flex-wrap: wrap; gap: 4px 20px; margin-top: 16px; }
.links a { font-weight: 600; }
.case-x { font-family: var(--mono); font-size: 12px; overflow-wrap: anywhere; }
.empty { padding: 44px 16px; text-align: center; color: var(--ink2); }
.empty button { margin-top: 12px; }

/* ---------- methodology ---------- */
.m-top { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 32px 56px; }
.m-intro > p { margin-top: 12px; color: var(--ink2); max-width: 64ch; }
.rules { margin-top: 20px; }
.rules > div { display: grid; grid-template-columns: 76px minmax(0, 1fr); gap: 14px; padding: 10px 0; border-top: 1px solid var(--ln); font-size: 14px; }
.rules dt { font-weight: 600; }
.rules dd { color: var(--ink2); }
.cli-h { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 10px; }
.m-cli pre { padding: 16px; font-size: 12.5px; line-height: 1.7; white-space: pre-wrap; overflow-wrap: break-word; background: var(--sf); border: 1px solid var(--ln); }
.m-h { margin: 40px 0 10px; }
.cases li { display: grid; grid-template-columns: 24px 216px 92px minmax(0, 1fr); gap: 4px 14px; padding: 9px 0; border-top: 1px solid var(--ln); font-size: 14px; }
.c-n, .c-c { color: var(--mut); font-variant-numeric: tabular-nums; }
.c-w { color: var(--ink2); }
.honesty { margin-top: 32px; padding: 16px; border: 1px solid var(--ln2); background: var(--sf); max-width: 84ch; }
.honesty h3 { font: 700 18px/1.2 var(--cond); margin-bottom: 8px; }
.honesty li { position: relative; padding: 6px 0 6px 18px; color: var(--ink2); font-size: 14px; }
.honesty li::before { content: ""; position: absolute; left: 2px; top: 14px; width: 6px; height: 6px; background: var(--ink); }
#methodology { border-top: 2px solid var(--ink); }
#methodology .wrap { padding-top: 36px; padding-bottom: 48px; }
#methodology h2 { font: 700 34px/1.1 var(--cond); }
#methodology h3 { font: 700 20px/1.2 var(--cond); }

/* ---------- footer ---------- */
#footer { border-top: 2px solid var(--ink); font-size: 13px; color: var(--mut); }
#footer .wrap { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px 24px; padding-top: 20px; padding-bottom: 76px; }
.f-l { display: flex; flex-wrap: wrap; gap: 4px 18px; }
#footer .wrap > p { max-width: 64ch; }

/* ---------- report page ---------- */
.rep { padding-top: 18px; padding-bottom: 56px; }
.crumb { display: flex; flex-wrap: wrap; gap: 8px; font-size: 13px; color: var(--mut); }
.crumb [aria-current] { overflow-wrap: anywhere; }
.eyebrow { margin-top: 22px; font-size: 12px; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: var(--mut); }
.rep h1 { margin-top: 10px; font-size: clamp(34px, 4.2vw, 52px); line-height: 1; overflow-wrap: anywhere; }
.lede { margin-top: 14px; max-width: 72ch; font-size: 16px; line-height: 1.5; color: var(--ink2); }
.id-line { margin-top: 10px; font-size: 13px; color: var(--mut); }
.id-line code { overflow-wrap: anywhere; }
.rep section { margin-top: 34px; }
.rep h2 { font: 700 24px/1.15 var(--cond); padding-bottom: 6px; border-bottom: 2px solid var(--ink); margin-bottom: 14px; }
.rep .spec { border-top: 0; padding-top: 0; }
.sec-note { margin: -4px 0 12px; font-size: 14px; color: var(--mut); max-width: 80ch; }
.diag { font-size: 16px; line-height: 1.6; color: var(--ink2); max-width: 76ch; }
.evidence { margin-top: 12px; font-size: 14px; overflow-wrap: anywhere; }
.tbl { width: 100%; border-collapse: collapse; border-top: 1px solid var(--ink); border-bottom: 1px solid var(--ink); font-size: 14px; }
.tbl th { text-align: left; font-size: 11.5px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--mut); padding: 8px 14px 6px 0; border-bottom: 1px solid var(--ink); vertical-align: bottom; }
.tbl td { padding: 9px 14px 9px 0; border-bottom: 1px solid var(--ln); vertical-align: top; color: var(--ink2); }
.tbl tr:last-child td { border-bottom: 0; }
.tbl th.cell-num, .tbl td.cell-num { text-align: right; }
.tbl td.cell-num .n { font-weight: 600; }
.tbl td.col-key code { color: var(--mut); font-size: 12px; }
.tbl td.cell-case code { color: var(--ink); }
.tbl td.cell-result { white-space: nowrap; }
td pre.raw { margin-top: 4px; max-width: 420px; }
pre.raw { background: var(--sf); border: 1px solid var(--ln); padding: 10px 12px; font-size: 13px; line-height: 1.6; color: var(--ink); white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word; min-width: 0; max-width: 100%; }
.pager { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px 24px; margin-top: 48px; padding-top: 16px; border-top: 1px solid var(--ln2); font-size: 14px; }
.pager a { overflow-wrap: anywhere; }

/* ---------- wide table layout (1140px and up) ---------- */
@media (min-width: 1140px) {
  .hd, .row { grid-template-columns: minmax(0, 1fr) 168px 196px 78px 74px 78px 58px 92px 28px; }
  .row { padding: 8px 0; }
  .row, .hd { padding-left: 10px; padding-right: 6px; }
  .cn { text-align: right; }
  .det { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 24px 36px; padding: 14px 10px 24px; border-top: 1px dashed var(--ln2); }
  /* The column header stays pinned while a long table scrolls: numeric columns never lose their labels. */
  .hd { position: sticky; top: 0; z-index: 10; background: var(--bg); }
}

/* ---------- stacked layout (below 1140px) ---------- */
@media (max-width: 1139px) {
  .hero .wrap { grid-template-columns: minmax(0, 1fr); }
  .row { grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px 14px; align-items: start; padding: 16px 10px; }
  .c-m, .c-s, .c-v, .c-e, .c-t { grid-column: 1 / -1; }
  .row .cn small { display: inline; }
  .k { position: static; display: block; width: auto; height: auto; clip-path: none; font-size: 12px; line-height: 1.4; color: var(--mut); white-space: normal; }
  .c-m > .k, .c-v > .k, .c-t > .k { display: none; }
  .hd { display: none; }
  .bar { flex-wrap: wrap; }
  .more-b { display: inline-flex; align-items: center; gap: 6px; align-self: flex-end; }
  .more { display: none; flex: 1 0 100%; }
  [data-open] > .more { display: flex; }
  .seg button { height: 38px; }
  .inp, .btn { height: 40px; }
  .inp { font-size: 16px; }
  .tg { width: 100%; height: 40px; border: 1px solid var(--ln2); color: var(--ink2); font-size: 14px; }
  .tg-t { position: static; width: auto; height: auto; clip-path: none; }
  .m-top { grid-template-columns: minmax(0, 1fr); }
  .det { grid-template-columns: minmax(0, 1fr); gap: 20px; padding: 14px 10px 20px; border-top: 1px dashed var(--ln2); }
}

/* ---------- narrow screens (below 640px) ---------- */
@media (max-width: 639px) {
  :root { --pad: 16px; }
  .top nav { order: 3; flex: 1 0 100%; gap: 2px 16px; }
  h1 { font-size: 48px; }
  .hero .wrap { gap: 18px 0; }
  .more .f { width: 100%; }
  .seg { display: flex; width: 100%; }
  .seg button { flex: 1 1 auto; padding: 0 6px; }
  .set > div { grid-template-columns: minmax(0, 1fr); }
  .m-cli pre { font-size: 12px; padding: 12px; }
  .cases li { grid-template-columns: 20px minmax(0, 1fr) auto; }
  .c-w { grid-column: 2 / -1; }
  .spec { columns: 1; }
  .spec > div { grid-template-columns: 108px minmax(0, 1fr); }
  .row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .held > div { grid-template-columns: 76px minmax(0, 1fr); }
  .honesty { padding: 12px; }
  /* Scatter plot. A wider x domain leaves room to the right of the story line. */
  .plot { padding: 10px 10px 8px; }
  .pl { --xmax: var(--x-narrow); min-height: 252px; padding-left: 0; margin-top: 26px; }
  .xs { left: 0; }
  .y1 { top: -20px; }
  .y0 { bottom: 0; left: 0; }
  .xs em { left: auto; right: 0; }
  .lbl { font-size: 12px; }
  .lbl b { font-size: 17px; }
  .lbl.no b { font-size: 26px; }
  /* Right-hand labels hang below their marker instead of over it: there is no room to its right, and the
     marker would otherwise vanish under the label's opaque background. */
  .lbl.be { left: auto; right: 6px; transform: translateY(10px); text-align: right; white-space: normal; overflow-wrap: anywhere; max-width: calc(100% - (100% * var(--line-v, 0) / var(--xmax)) - 14px); }
  /* Left-hand labels end at their point and can never start left of the plot (11px = the marker clearance). */
  .lbl.le { white-space: normal; overflow-wrap: anywhere; max-width: calc(100% * var(--v) / var(--xmax) - 11px); }
  .same { width: 130px; white-space: normal; }
}

/* ---------- stacked tables (below 720px) ---------- */
@media (max-width: 719px) {
  .tbl { display: block; border: 0; }
  .tbl thead { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
  .tbl tbody { display: block; }
  .tbl tr { display: block; background: var(--field); border: 1px solid var(--ln2); margin: 0 0 10px; padding: 4px 14px 6px; }
  .tbl td { display: grid; grid-template-columns: minmax(104px, 34%) minmax(0, 1fr); gap: 10px; padding: 8px 0; border-bottom: 1px solid var(--ln); text-align: left; white-space: normal; }
  .tbl td:last-child { border-bottom: 0; }
  .tbl td.cell-n { display: none; }
  .tbl td[data-label]::before { content: attr(data-label); font-size: 11px; line-height: 1.5; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--mut); padding-top: 3px; overflow-wrap: anywhere; min-width: 0; }
  .tbl td.cell-raw { grid-template-columns: minmax(0, 1fr); gap: 0; }
  .tbl td.cell-raw::before { margin-bottom: 6px; }
  /* Stacked cells: the phrasing tally sits under the verdict badge, the phrasing list spans the card. */
  .tbl td .trl { grid-column: 2; }
  .tbl td .trials { grid-column: 1 / -1; margin-top: 10px; }
  .tbl .col-key { display: none; }
  .pager { flex-direction: column; }
  .rep h1 { overflow-wrap: anywhere; }
}

@media (prefers-reduced-motion: reduce) { .slide, .chev { transition: none; } }

/* ---------- without JavaScript everything is readable: panels open, controls hidden ---------- */
html:not(.js) .bar, html:not(.js) .st, html:not(.js) [data-toggle], html:not(.js) .lb { display: none; }
html:not(.js) .slide { grid-template-rows: 1fr; visibility: visible; }
"""

APP_JS = r"""/* Local Tool Bench: progressive enhancement for the leaderboard and the report pages.
   Vanilla JS, no dependencies. Every page is complete without this file. */
(function () {
  "use strict";

  var doc = document;
  var root = doc.documentElement;
  var THEME_KEY = "ltb-theme";
  var FIT_RATIO = 0.78;

  function $(selector, scope) { return (scope || doc).querySelector(selector); }
  function $$(selector, scope) { return Array.prototype.slice.call((scope || doc).querySelectorAll(selector)); }
  function storedTheme() {
    try { return window.localStorage.getItem(THEME_KEY); } catch (err) { return null; }
  }

  /* ----- theme (leaderboard and report pages) ----- */
  function isDark() { return root.getAttribute("data-theme") === "dark"; }
  function syncTheme() {
    var btn = doc.getElementById("theme");
    if (!btn) { return; }
    var next = isDark() ? "light" : "dark";
    btn.setAttribute("aria-label", "Switch to " + next + " theme");
    btn.setAttribute("title", "Switch to " + next + " theme");
  }
  function setTheme(theme) {
    root.setAttribute("data-theme", theme);
    try { window.localStorage.setItem(THEME_KEY, theme); } catch (err) { /* private mode: keep the in-page choice */ }
    syncTheme();
  }
  if (window.matchMedia) {
    /* Follow the OS preference for as long as the visitor has not made a choice. */
    var query = window.matchMedia("(prefers-color-scheme: dark)");
    var followSystem = function (ev) {
      if (!storedTheme()) { root.setAttribute("data-theme", ev.matches ? "dark" : "light"); syncTheme(); }
    };
    if (query.addEventListener) { query.addEventListener("change", followSystem); }
    else if (query.addListener) { query.addListener(followSystem); }
  }
  syncTheme();

  /* ----- copy command ----- */
  function flash(btn, text) {
    var label = btn.getAttribute("data-label") || btn.textContent;
    btn.setAttribute("data-label", label);
    btn.textContent = text;
    window.clearTimeout(btn._timer);
    btn._timer = window.setTimeout(function () { btn.textContent = label; }, 1800);
  }
  function copyFallback(btn, text) {
    var area = doc.createElement("textarea"), ok = false;
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    doc.body.appendChild(area);
    area.select();
    try { ok = doc.execCommand("copy"); } catch (err) { ok = false; }
    area.parentNode.removeChild(area);
    flash(btn, ok ? "Copied" : "Copy failed");
  }
  function copy(btn) {
    var target = doc.getElementById(btn.getAttribute("data-copy") || "");
    if (!target) { btn.hidden = true; return; }
    var text = target.textContent;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () { flash(btn, "Copied"); }, function () { copyFallback(btn, text); });
    } else {
      copyFallback(btn, text);
    }
  }

  /* ----- leaderboard ----- */
  function createBoard(list) {
    var plot = doc.getElementById("area");
    var rows = $$("[data-rec]", list);
    var state = fresh();

    function fresh() { return { platform: "all", verdict: "all", engine: "", query: "", ram: 0 }; }

    function syncSeg(key) {
      var seg = doc.querySelector('[data-seg="' + key + '"]');
      if (!seg) { return; }
      $$("button", seg).forEach(function (btn) {
        btn.setAttribute("aria-pressed", String(btn.getAttribute("data-v") === String(state[key])));
      });
    }

    function setOpen(el, open) {
      if (open) { el.setAttribute("data-open", ""); } else { el.removeAttribute("data-open"); }
      var toggle = $("[data-toggle]", el);
      if (toggle) { toggle.setAttribute("aria-expanded", String(open)); }
    }

    /* A label that would run into an earlier label, the dashed line or the centre note is hidden; its
       point stays and the table row right below carries the same figures.  The stylesheet already keeps
       the labels apart, so this only guards unusual data or widths.  A label hidden this way is let back
       in on the next pass, so a momentary narrow viewport never loses it for good; the filters own
       `hidden` for every label that is not plotted.  The story pair's labels are placed first, so where
       a third label runs into one of them at a narrow width, the third hides (its point may then sit
       under the pair's label) and both builds of the pair stay named.  A filter that drops either build
       hides the pair's line and note, and with them the priority. */
    function clearLabelCollisions() {
      if (!plot) { return; }
      var kept = [];
      $$(".lbl[data-collision]", plot).forEach(function (label) { label.hidden = false; });
      $$(".drop, .same", plot).forEach(function (el) { if (!el.hidden) { kept.push(el.getBoundingClientRect()); } });
      var pair = [], first = [], rest = [];
      $$("[data-pair]", plot).forEach(function (el) {
        if (!el.hidden) { pair = pair.concat(el.getAttribute("data-pair").split(" ")); }
      });
      $$(".lbl", plot).forEach(function (label) {
        (pair.indexOf(label.getAttribute("data-slug")) !== -1 ? first : rest).push(label);
      });
      first.concat(rest).forEach(function (label) {
        label.removeAttribute("data-collision");
        if (label.hidden) { return; }
        var box = label.getBoundingClientRect();
        var hit = kept.some(function (other) {
          return box.left < other.right && other.left < box.right && box.top < other.bottom && other.top < box.bottom;
        });
        if (hit) { label.setAttribute("data-collision", ""); } else { kept.push(box); }
      });
      $$("[data-collision]", plot).forEach(function (label) { label.hidden = true; });
    }

    function syncPlot(visible) {
      if (!plot) { return; }
      var shown = {};
      visible.forEach(function (slug) { shown[slug] = true; });
      $$("[data-slug]", plot).forEach(function (el) {
        var shownHere = !!shown[el.getAttribute("data-slug")];
        el.hidden = !shownHere;
        if (!shownHere) { el.removeAttribute("data-collision"); }  // only the collision guard may un-hide a label
      });
      $$("[data-pair]", plot).forEach(function (el) {
        var pair = el.getAttribute("data-pair").split(" ");
        el.hidden = !(shown[pair[0]] && shown[pair[1]]);
      });
      var none = $(".none", plot);
      if (none) { none.hidden = visible.length > 0; }
      clearLabelCollisions();
    }

    function apply() {
      var needle = state.query.trim().toLowerCase();
      var limit = state.ram * FIT_RATIO;
      var visible = [], fit = 0;
      rows.forEach(function (el) {
        var ok = (state.platform === "all" || el.getAttribute("data-platform") === state.platform) &&
                 (state.verdict === "all" || el.getAttribute("data-verdict") === state.verdict) &&
                 (!state.engine || el.getAttribute("data-engine") === state.engine) &&
                 (!needle || (el.getAttribute("data-search") || "").indexOf(needle) !== -1);
        var ram = parseFloat(el.getAttribute("data-ram")), known = !isNaN(ram);
        var fits = known && ram <= limit;
        el.hidden = !ok;
        el.classList.toggle("fits", state.ram > 0 && fits);
        el.classList.toggle("nofit", state.ram > 0 && known && !fits);
        $$("[data-fit]", el).forEach(function (flag) {
          flag.textContent = !state.ram ? "" : !known ? "RAM n/a" : fits ? "Fits" : "Too big";
        });
        if (!ok) { setOpen(el, false); } else { visible.push(el.getAttribute("data-rec")); if (state.ram && fits) { fit += 1; } }
      });
      $$(".grp", list).forEach(function (group) {
        group.hidden = !$$("[data-rec]", group).some(function (el) { return !el.hidden; });
      });
      var filtered = state.platform !== "all" || state.verdict !== "all" || !!state.engine || !!needle;
      var text = !rows.length ? "No records" : filtered ? visible.length + " of " + rows.length + " records" : rows.length + " records";
      if (state.ram && rows.length) {
        text += ". " + (fit || "None") + (fit === 1 ? " fits " : " fit ") + state.ram + " GB (limit " + limit.toFixed(2) + " GiB)";
      }
      var status = doc.getElementById("status");
      if (status) { status.textContent = text; }
      $$("[data-reset]").forEach(function (btn) { btn.hidden = !(filtered || state.ram > 0); });
      var empty = doc.getElementById("empty");
      if (empty) { empty.hidden = visible.length > 0; }
      var count = (state.platform !== "all" ? 1 : 0) + (state.verdict !== "all" ? 1 : 0) + (state.engine ? 1 : 0) + (state.ram > 0 ? 1 : 0);
      $$("[data-count]").forEach(function (el) { el.textContent = count ? "(" + count + ")" : ""; });
      syncPlot(visible);
    }

    function reset() {
      state = fresh();
      syncSeg("platform");
      syncSeg("verdict");
      syncSeg("ram");
      var engine = doc.getElementById("engine");
      if (engine) { engine.value = ""; }
      var search = doc.getElementById("search");
      if (search) { search.value = ""; search.focus(); }
      apply();
    }

    function click(target, btn) {
      if (btn) {
        var seg = btn.closest("[data-seg]");
        if (seg) {
          if (btn.disabled) { return; }
          var key = seg.getAttribute("data-seg");
          state[key] = key === "ram" ? Number(btn.getAttribute("data-v")) : btn.getAttribute("data-v");
          syncSeg(key);
          apply();
          return;
        }
        if (btn.hasAttribute("data-toggle")) {
          var rec = btn.closest("[data-rec]");
          if (rec) { setOpen(rec, !rec.hasAttribute("data-open")); }
          return;
        }
        if (btn.hasAttribute("data-reset")) { reset(); return; }
        if (btn.hasAttribute("data-more")) {
          var bar = btn.closest("[data-bar]"), on = !bar.hasAttribute("data-open");
          if (on) { bar.setAttribute("data-open", ""); } else { bar.removeAttribute("data-open"); }
          btn.setAttribute("aria-expanded", String(on));
          return;
        }
      }
      /* The whole row is a pointer shortcut. Keyboard users have the button. */
      var hit = target.closest("[data-hit]");
      if (hit && !target.closest("a, button, input, select, label") && !String(window.getSelection ? window.getSelection() : "")) {
        var el = hit.closest("[data-rec]");
        if (el) { setOpen(el, !el.hasAttribute("data-open")); }
      }
    }

    function openFromHash() {
      var id = "";
      try { id = decodeURIComponent(window.location.hash.slice(1)); } catch (err) { id = ""; }
      var el = id && doc.getElementById(id);
      if (el && el.hasAttribute("data-rec")) { setOpen(el, true); }
    }

    var engineSelect = doc.getElementById("engine");
    if (engineSelect) { engineSelect.addEventListener("change", function () { state.engine = engineSelect.value; apply(); }); }
    var searchInput = doc.getElementById("search");
    if (searchInput) { searchInput.addEventListener("input", function () { state.query = searchInput.value; apply(); }); }
    window.addEventListener("hashchange", openFromHash);
    var relayout = window.requestAnimationFrame || function (fn) { fn(); };
    window.addEventListener("resize", function () { relayout(clearLabelCollisions); });

    return { click: click, apply: apply, openFromHash: openFromHash };
  }

  var list = doc.getElementById("list");
  var board = list ? createBoard(list) : null;

  doc.addEventListener("click", function (ev) {
    var target = ev.target;
    if (!(target && target.closest)) { return; }
    var btn = target.closest("button");
    if (btn && btn.id === "theme") { setTheme(isDark() ? "light" : "dark"); return; }
    if (btn && btn.hasAttribute("data-copy")) { copy(btn); return; }
    if (board) { board.click(target, btn); }
  });
  $$("[data-copy]").forEach(function (btn) {
    if (!doc.getElementById(btn.getAttribute("data-copy") || "")) { btn.hidden = true; }
  });

  if (board) {
    board.apply();
    board.openFromHash();
  }
})();
"""


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def render_site(records: Sequence[Dict[str, Any]], site_url: str) -> Dict[str, str]:
    engines: List[str] = []
    for rec in records:
        if rec["engine"] and rec["engine"] not in engines:
            engines.append(rec["engine"])
    engines.sort(key=str.lower)
    files = {
        "index.html": render_index(records, site_url, engines),
        "data.json": render_data_json(records, site_url),
        "llms.txt": render_llms_txt(records, site_url),
        "robots.txt": render_robots(site_url),
        "sitemap.xml": render_sitemap(records, site_url),
        # GitHub Pages must serve the directory untouched: no Jekyll pass over it.
        ".nojekyll": "",
        "style.css": STYLE_CSS,
        "app.js": APP_JS,
    }
    for rec in records:
        files["models/%s.html" % rec["slug"]] = render_detail(rec, records, site_url)
    for rel, text in files.items():
        if EM_DASH in text:
            raise SchemaError("internal error: em dash found in %s" % rel)
    return files


def build(data_dir: Any, out_dir: Any, site_url: Optional[str] = None) -> List[str]:
    """Generate the whole site into ``out_dir``; returns the written paths (sorted).

    Everything is rendered in memory first, so a validation failure writes nothing.
    """
    url = resolve_site_url(site_url)
    records = load_results(data_dir)
    files = render_site(records, url)
    out_dir = os.fspath(out_dir)
    written: List[str] = []
    for rel in sorted(files):
        path = os.path.join(out_dir, rel)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(files[rel])
        written.append(path)
    return sorted(written)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_site.py",
        description="Generate the static local-tool-bench leaderboard site from result JSON records.")
    parser.add_argument("--data-dir", required=True, help="directory containing result *.json records")
    parser.add_argument("--out-dir", required=True, help="output directory for the static site")
    parser.add_argument("--site-url", default=None,
                        help="public origin for canonical/sitemap/JSON-LD URLs (default: $SITE_URL, then %s)"
                             % DEFAULT_SITE_URL)
    args = parser.parse_args(argv)
    try:
        written = build(args.data_dir, args.out_dir, args.site_url)
    except SchemaError as exc:
        print("build_site: validation failed: %s" % exc, file=sys.stderr)
        return 1
    except OSError as exc:
        print("build_site: could not write site: %s" % exc, file=sys.stderr)
        return 1
    for path in written:
        print(path)
    print("Wrote %d files to %s" % (len(written), args.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
