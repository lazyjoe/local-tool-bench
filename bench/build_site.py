#!/usr/bin/env python3
"""Static site generator for local-tool-bench.

Reads validated result records (``data/results/*.json``) and writes a
self-contained static site into the output directory:

* ``index.html``           editorial light-mode leaderboard (filters, RAM fit,
                           failure diagnostic callout, methodology)
* ``models/<slug>.html``   one report page per record (JSON-LD Dataset +
                           TechArticle)
* ``data.json``            all records, verbatim, in display order
* ``llms.txt``             plain-text summary for AI search engines
* ``robots.txt`` / ``sitemap.xml``
* ``style.css`` / ``app.js`` (vanilla, no dependencies, no CDN)

Every figure on the site comes from the records; missing values render as
``n/a``.  Standard library only; runs on Python 3.9 and later.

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
DEFAULT_SITE_URL = "https://local-tool-bench.example"
TAGLINE = 'Real-hardware tool_choice="auto" compatibility for local LLMs: not just tok/s.'

VERDICT_RANK = {"PASS": 0, "PARTIAL": 1, "FAIL": 2}
VARIANT_TYPES = ("linear-ablation", "lora-abliterated", "stock-uncensored", "stock")
PLATFORMS = ("apple-silicon", "cuda", "rocm")
MEASUREMENT_MODES = ("manual-verified-probe", "12case-harness")

# Top-level schema keys, in order.  ``measurement_mode`` is optional.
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
CASE_OPTIONAL_INTS = ("latency_ms", "prompt_tokens", "completion_tokens")

FIT_RATIO = 0.78
RAM_CHOICES = (16, 24, 32, 64, 128)

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
NULL_CALLS_RE = re.compile(r"tool_calls\s*[=:]\s*(?:none|null|empty|\[\])|no tool_calls", re.I)
EM_DASH = "\u2014"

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


def num_html(value: Any) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return '<span class="na">n/a</span>'
    return '<span class="num">' + esc(fmt(value)) + "</span>"


def soft(value: Any) -> str:
    """Escape a value and add <wbr> break opportunities after _ + / so long
    identifiers wrap at natural seams (text content is unchanged)."""
    out = esc(value)
    for seam in ("_", "+", "/"):
        out = out.replace(seam, seam + "<wbr>")
    return out


def badge(verdict: str, extra: str = "") -> str:
    cls = {"PASS": "badge-pass", "PARTIAL": "badge-partial", "FAIL": "badge-fail"}[verdict]
    return '<span class="badge %s%s">%s</span>' % (cls, extra, esc(verdict))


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


def td(label: str, inner: str, cls: str = "") -> str:
    """Table cell that carries its label for the stacked-card layout."""
    class_attr = ' class="%s"' % cls if cls else ""
    return ('<td%s data-label="%s"><span class="v">%s</span></td>'
            % (class_attr, esc(label), inner))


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
# Shared page chrome
# ---------------------------------------------------------------------------

def _head(page_title: str, description: str, canonical: str, css_href: str,
          og_type: str, extra_head: str = "") -> str:
    return "\n".join([
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>" + esc(page_title) + "</title>",
        '<meta name="description" content="' + esc(description) + '">',
        '<meta name="color-scheme" content="light">',
        '<meta name="theme-color" content="#faf9f6">',
        '<link rel="icon" href="data:,">',
        '<link rel="canonical" href="' + esc(canonical) + '">',
        '<meta property="og:type" content="' + og_type + '">',
        '<meta property="og:title" content="' + esc(page_title) + '">',
        '<meta property="og:description" content="' + esc(description) + '">',
        '<meta property="og:url" content="' + esc(canonical) + '">',
        '<link rel="stylesheet" href="' + esc(css_href) + '">',
        extra_head,
    ])


def _header(root: str) -> str:
    index = root + "index.html"
    return (
        '<header class="site-header">\n<div class="wrap header-inner">\n'
        '<a class="wordmark" href="' + index + '">' + SITE_TITLE + "</a>\n"
        '<nav class="site-nav" aria-label="Site">\n'
        '<a href="' + index + '#leaderboard">Leaderboard</a>\n'
        '<a href="' + index + '#methodology">Methodology</a>\n'
        '<a href="' + root + 'data.json">Data</a>\n'
        '<a href="' + root + 'llms.txt">llms.txt</a>\n'
        "</nav>\n</div>\n</header>"
    )


def _footer(root: str, data_as_of: str) -> str:
    when = ("<time datetime=\"%s\">%s</time>" % (esc(data_as_of), esc(data_as_of))
            if DATE_RE.match(data_as_of) else esc(data_as_of))
    return (
        '<footer class="site-footer">\n<div class="wrap footer-inner">\n'
        '<p class="footer-links">'
        '<a href="' + root + 'data.json">data.json</a>'
        '<a href="' + root + 'llms.txt">llms.txt</a>'
        '<a href="' + root + 'robots.txt">robots.txt</a>'
        '<a href="' + root + 'sitemap.xml">sitemap.xml</a>'
        "</p>\n"
        "<p>Data as of " + when + ". Static site. No CDN, no tracking, no build step.</p>\n"
        "</div>\n</footer>"
    )


def _eyebrow(text: str) -> str:
    return '<p class="eyebrow">' + text + "</p>"


def _case_note(case: Dict[str, Any]) -> str:
    """note (if any) followed by the reason when it is not a plain \"ok\"."""
    parts: List[str] = []
    if case.get("note"):
        parts.append(esc(case["note"]))
    reason = case.get("reason")
    if isinstance(reason, str) and reason and reason != "ok":
        parts.append(esc(reason))
    return " ".join(parts)


def _case_extras(case: Dict[str, Any]) -> List[str]:
    known = set(CASE_KEYS) | set(CASE_OPTIONAL_INTS) | {"raw_content_preview", "note"}
    return ["%s=%s" % (key, fmt(value)) for key, value in case.items() if key not in known]


# ---------------------------------------------------------------------------
# Index page
# ---------------------------------------------------------------------------

def _stats_strip(counts: Dict[str, int], n: int, total_probes: int) -> str:
    items = [
        ("Models tested", str(n)),
        (badge("PASS"), str(counts["PASS"])),
        (badge("PARTIAL"), str(counts["PARTIAL"])),
        (badge("FAIL"), str(counts["FAIL"])),
        ("Verified probes", str(total_probes)),
    ]
    out = ['<dl class="stats">']
    for label, value in items:
        dt = label if label.startswith("<span") else esc(label)
        out.append('<div class="stat"><dt>' + dt + '</dt><dd class="num">' + esc(value) + "</dd></div>")
    out.append("</dl>")
    return "\n".join(out)


def pick_failure_callout(records: Sequence[Dict[str, Any]]
                         ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """First sorted FAIL record that has a case with a raw content preview."""
    for rec in records:
        if rec.get("verdict") != "FAIL":
            continue
        for case in rec.get("cases", []):
            if case.get("raw_content_preview"):
                return rec, case
    return None, None


def _mentions_null_calls(rec: Dict[str, Any]) -> bool:
    for case in rec.get("cases", []):
        if not case.get("passed") and NULL_CALLS_RE.search(str(case.get("reason", ""))):
            return True
    return False


def _callout(rec: Dict[str, Any], case: Dict[str, Any]) -> str:
    probes = "%s/%s probes" % (fmt(rec["passed_cases"]), fmt(rec["total_cases"]))
    auto_note = ("tool_calls null, " + probes) if _mentions_null_calls(rec) else probes
    fallback = rec.get("forced_fallback_passed")
    if fallback is True:
        fb_badge, fb_text = badge("PASS"), "forced fallback passed"
    elif fallback is False:
        fb_badge, fb_text = badge("FAIL"), "forced fallback also failed"
    else:
        fb_badge, fb_text = '<span class="na">n/a</span>', "no forced run recorded"
    detail_url = "models/" + rec["slug"] + ".html"
    return "\n".join([
        '<aside class="callout" id="failure-callout" aria-labelledby="failure-callout-title">',
        '<div class="wrap">',
        '<div class="callout-box">',
        '<div class="callout-head">',
        _eyebrow("Failure diagnostic · silent break"),
        badge("FAIL"),
        "</div>",
        '<h2 id="failure-callout-title">Silent <code>tool_choice="auto"</code> break: ' + esc(rec["display_name"]) + "</h2>",
        '<div class="callout-grid">',
        "<div>",
        '<p class="label">Raw content returned under <code>tool_choice="auto"</code></p>',
        '<pre class="raw"><code>' + esc(case.get("raw_content_preview")) + "</code></pre>",
        '<p class="case-line">Probe <code>' + esc(case.get("case_id")) + "</code></p>",
        "</div>",
        "<div>",
        '<table class="mini"><thead><tr><th scope="col">Setting</th><th scope="col">Result</th></tr></thead><tbody>',
        '<tr><th scope="row"><code>tool_choice="auto"</code></th><td>'
        + badge("FAIL") + ' <span class="note">' + esc(auto_note) + "</span></td></tr>",
        '<tr><th scope="row"><code>tool_choice="required"</code></th><td>'
        + fb_badge + ' <span class="note">' + esc(fb_text) + "</span></td></tr>",
        "</tbody></table>",
        '<p class="diag">' + esc(rec.get("diagnosis")) + "</p>",
        '<p class="callout-link"><a href="' + esc(detail_url) + '">Open the full report</a></p>',
        "</div>",
        "</div>",
        "</div>",
        "</div>",
        "</aside>",
    ])


def _filters(records: Sequence[Dict[str, Any]], engines: Sequence[str]) -> str:
    present = {rec["platform"] for rec in records}
    # Base platforms are always listed (zero-record platforms get "(coming soon)");
    # anything else appears only when the data actually contains it.
    base = ("apple-silicon", "cuda")
    platform_order = list(base) + sorted(p for p in present if p not in base)
    pills = ['<button type="button" class="pill" data-platform="all" aria-pressed="true">All</button>']
    for code in platform_order:
        label = platform_label(code) + ("" if code in present else " (coming soon)")
        disabled = "" if code in present else " disabled"
        pills.append('<button type="button" class="pill" data-platform="%s" aria-pressed="false"%s>%s</button>'
                     % (esc(code), disabled, esc(label)))
    verdicts = ['<button type="button" class="pill" data-verdict="all" aria-pressed="true">All</button>']
    for verdict in ("PASS", "PARTIAL", "FAIL"):
        verdicts.append('<button type="button" class="pill" data-verdict="%s" aria-pressed="false">%s</button>'
                        % (verdict, verdict))
    options = ['<option value="">All engines</option>']
    for engine in engines:
        options.append('<option value="' + esc(engine) + '">' + esc(engine) + "</option>")
    ram = ['<button type="button" class="seg" data-ram="0" aria-pressed="true">Any</button>']
    for size in RAM_CHOICES:
        ram.append('<button type="button" class="seg" data-ram="%d" aria-pressed="false">%d GB</button>'
                   % (size, size))
    return "\n".join([
        '<div class="filters" id="filters">',
        '<div class="filter-row">',
        '<div class="filter-group"><span class="filter-label" id="lbl-platform">Platform</span>'
        '<div class="pill-row" id="platform-pills" role="group" aria-labelledby="lbl-platform">'
        + "".join(pills) + "</div></div>",
        '<div class="filter-group"><span class="filter-label" id="lbl-verdict">Verdict</span>'
        '<div class="pill-row" id="verdict-pills" role="group" aria-labelledby="lbl-verdict">'
        + "".join(verdicts) + "</div></div>",
        '<div class="filter-group"><label class="filter-label" for="engine">Engine</label>'
        '<select id="engine" class="select">' + "".join(options) + "</select></div>",
        '<div class="filter-group filter-grow"><label class="filter-label" for="search">Search</label>'
        '<input type="search" id="search" class="search" placeholder="Model, engine, quant, hardware" '
        'autocomplete="off" spellcheck="false"></div>',
        "</div>",
        '<div class="filter-row filter-row-fit">',
        '<div class="filter-group"><span class="filter-label" id="lbl-ram">Can it fit &amp; run?</span>'
        '<div class="segmented" id="ram-pills" role="group" aria-labelledby="lbl-ram">' + "".join(ram) + "</div></div>",
        '<p class="fit-status" id="fit-status" aria-live="polite">Pick a RAM size to highlight the models that fit and run.</p>',
        "</div>",
        '<p class="filter-status"><span id="filter-status" aria-live="polite"></span> '
        '<button type="button" class="link-btn reset-filters" id="reset-filters" hidden>Reset filters</button></p>',
        "</div>",
    ])


def _leaderboard_row(rec: Dict[str, Any]) -> str:
    slug = rec["slug"]
    metrics = rec["metrics"]
    detail_url = "models/" + slug + ".html"
    search = " ".join([rec["display_name"], rec["model_id"], rec["variant_type"], rec["engine"],
                       rec["quant"], rec["draft_model"], rec["hardware"], rec["platform"],
                       rec["reasoning_effort"], slug]).lower()
    attrs = " ".join([
        'id="row-%s"' % esc(slug),
        'data-platform="%s"' % esc(rec["platform"]),
        'data-verdict="%s"' % esc(rec["verdict"]),
        'data-engine="%s"' % esc(rec["engine"]),
        'data-ram="%s"' % esc(fmt(rec["ram_gib"])),
        'data-search="%s"' % esc(search),
        'data-slug="%s"' % esc(slug),
    ])
    model_cell = ('<a class="model-name" href="' + esc(detail_url) + '">' + esc(rec["display_name"]) + "</a>"
                  '<span class="tag">' + esc(variant_label(rec["variant_type"])) + "</span>"
                  '<span class="model-id">' + soft(rec["model_id"]) + "</span>")
    engine_cell = ('<span class="engine">' + esc(rec["engine"]) + "</span>"
                   '<span class="quant">' + soft(rec["quant"]) + "</span>")
    hw_cell = ('<span class="hw">' + esc(rec["hardware"]) + "</span>"
               '<span class="ram">' + num_html(rec["ram_gib"]) + ' <span class="unit">GiB</span>'
               '<span class="fit-chip" hidden>Fits</span></span>')
    verdict_cell = (badge(rec["verdict"], " badge-sm")
                    + '<span class="probes">' + num_html(rec["passed_cases"]) + " / "
                    + num_html(rec["total_cases"]) + " probes</span>")
    pair_cell = ('<span class="pair"><span>' + num_html(metrics.get("long_decode_tok_s"))
                 + ' <span class="unit">tok/s</span></span><span>'
                 + num_html(metrics.get("ttft_s")) + ' <span class="unit">s TTFT</span></span></span>')
    actions = ('<button type="button" class="expand" aria-expanded="false" aria-controls="detail-%s">'
               '<span class="chev" aria-hidden="true"></span><span class="expand-label">Expand</span></button>'
               '<a class="detail-link" href="%s">Detail</a>' % (esc(slug), esc(detail_url)))
    cells = [
        td("Model / Variant", model_cell, "cell-model"),
        td("Engine & Quant", engine_cell),
        td("Hardware & RAM", hw_cell),
        td('tool_choice="auto" verdict', verdict_cell, "cell-verdict"),
        td("Coding tok/s", num_html(metrics.get("coding_tok_s")), "cell-num"),
        td("Long decode / TTFT", pair_cell, "cell-num"),
        td("HMean tok/s", num_html(metrics.get("hmean_tok_s")), "cell-num cell-key"),
        '<td class="cell-actions">' + actions + "</td>",
    ]
    return "<tr class=\"row-main\" " + attrs + ">" + "".join(cells) + "</tr>"


def _leaderboard_detail(rec: Dict[str, Any]) -> str:
    items = []
    for case in rec["cases"]:
        extras = _case_extras(case)
        note = _case_note(case)
        if extras:
            note = (note + " " if note else "") + '<span class="case-extra">' + esc("; ".join(extras)) + "</span>"
        state = "pass" if case.get("passed") else "fail"
        items.append('<li class="%s"><span class="dot" aria-hidden="true"></span>'
                     '<span class="visually-hidden">%s: </span><code>%s</code>'
                     '<span class="case-note">%s</span></li>'
                     % (state, "pass" if state == "pass" else "fail", soft(case["case_id"]), note))
    mode = rec.get("measurement_mode") or "n/a"
    detail_url = "models/" + rec["slug"] + ".html"
    return "\n".join([
        '<tr class="row-detail" id="detail-%s" hidden><td colspan="8">' % esc(rec["slug"]),
        '<div class="row-detail-inner">',
        "<div>",
        "<h3>Diagnosis</h3>",
        "<p>" + esc(rec.get("diagnosis")) + "</p>",
        '<p class="row-meta">Measurement mode <code>' + esc(mode) + "</code> · Reasoning effort "
        + esc(rec["reasoning_effort"]) + "</p>",
        "</div>",
        "<div>",
        "<h3>Probes run <span class=\"num\">" + esc(fmt(rec["passed_cases"])) + " / "
        + esc(fmt(rec["total_cases"])) + "</span></h3>",
        '<ul class="case-list">' + "".join(items) + "</ul>",
        "</div>",
        "</div>",
        '<p class="row-more"><a href="' + esc(detail_url) + '">Full report: case table, metrics and provenance</a></p>',
        "</td></tr>",
    ])


def _leaderboard_table(records: Sequence[Dict[str, Any]]) -> str:
    head = "\n".join([
        "<thead><tr>",
        '<th scope="col" class="col-model">Model / Variant</th>',
        "<th scope=\"col\" class=\"col-engine\">Engine &amp; Quant</th>",
        "<th scope=\"col\" class=\"col-hw\">Hardware &amp; RAM</th>",
        '<th scope="col" class="col-verdict"><code>tool_choice="auto"</code> verdict</th>',
        '<th scope="col" class="col-num col-coding">Coding tok/s</th>',
        '<th scope="col" class="col-num col-pair">Long decode / TTFT</th>',
        '<th scope="col" class="col-num col-hmean">HMean tok/s</th>',
        '<th scope="col" class="col-actions"><span class="visually-hidden">Actions</span></th>',
        "</tr></thead>",
    ])
    bodies = []
    last = len(records) - 1
    for index, rec in enumerate(records):
        cls = "model is-last" if index == last else "model"
        bodies.append('<tbody class="%s">%s%s</tbody>' % (cls, _leaderboard_row(rec), _leaderboard_detail(rec)))
    if not records:
        bodies.append('<tbody class="tbody-empty"><tr class="row-empty"><td colspan="8">'
                      '<div class="empty">No models have been recorded yet.</div></td></tr></tbody>')
    bodies.append('<tbody class="tbody-empty"><tr id="empty-state" class="row-empty" hidden><td colspan="8">'
                  '<div class="empty">No models match the current filters. '
                  '<button type="button" class="link-btn reset-filters">Reset filters</button></div>'
                  "</td></tr></tbody>")
    return "\n".join([
        '<table id="leaderboard-table" class="table-stack">',
        '<caption class="visually-hidden">Models sorted by verdict, test date and harmonic-mean throughput</caption>',
        head,
        "".join(bodies),
        "</table>",
    ])


def _methodology(records: Sequence[Dict[str, Any]]) -> str:
    rows = []
    for number, case_id, category, catches in PROBE_CASES:
        cells = [
            '<td class="cell-n"><span class="v num">' + str(number) + "</span></td>",
            '<td class="cell-case"><span class="v"><code>' + case_id + "</code></span></td>",
            td("Category", '<span class="tag">' + esc(category) + "</span>", "cell-cat"),
            td("What it catches", esc(catches), "cell-catches"),
        ]
        rows.append("<tr>" + "".join(cells) + "</tr>")
    modes = {mode: 0 for mode in MEASUREMENT_MODES}
    for rec in records:
        mode = rec.get("measurement_mode")
        modes[mode] = modes.get(mode, 0) + 1
    mode_lines = []
    for mode in MEASUREMENT_MODES:
        if mode == "manual-verified-probe":
            text = "run by hand on real hardware; list only the probes actually executed, which is fewer than the 12 harness cases."
        else:
            text = "produced by the probe script above; always cover all 12 cases, including the forced-vs-auto canary."
        mode_lines.append('<li><code>' + mode + "</code> (" + str(modes.get(mode, 0)) + " records): " + text + "</li>")
    for mode, count in modes.items():
        if mode not in MEASUREMENT_MODES:
            mode_lines.append("<li><code>" + esc(fmt(mode)) + "</code> (" + str(count) + " records).</li>")
    return "\n".join([
        '<section id="methodology" class="section section-methodology">',
        '<div class="wrap">',
        _eyebrow("02 · Methodology"),
        "<h2>What the 12-case probe harness tests</h2>",
        '<p class="section-lede">Each model is offered OpenAI-compatible tools and asked, turn by turn, to do '
        "the things an agent actually does: call one tool, call two at once, read a tool result and answer, "
        "respect a schema, leave optional arguments alone, and stay quiet when no tool is needed. "
        'Every request runs under <code>tool_choice="auto"</code>, which is exactly where silent breaks hide.</p>',
        '<div class="rules">',
        "<div><h3>Verdict rule</h3><p>PASS when every case passes. FAIL when zero cases outside the restraint "
        "and canary categories pass, or when the auto pass rate drops below 50%. Everything else is PARTIAL.</p></div>",
        "<div><h3>Fit rule</h3><p>A model fits a machine with R GB of RAM when <code>ram_gib &lt;= R * 0.78</code>, "
        "reserving the rest as headroom for the operating system and the inference runtime.</p></div>",
        "<div><h3>Sort order</h3><p>Rows are ordered by verdict, then newest test date, then harmonic-mean "
        "throughput. Figures are reproduced exactly as recorded; missing values show as n/a.</p></div>",
        "</div>",
        '<div class="cmd-head"><h3>Reproduce a run</h3>'
        '<button type="button" class="copy" data-copy-target="probe-command"><span class="copy-label">Copy command</span></button></div>',
        '<div class="cmd"><pre id="probe-command"><code>' + esc(PROBE_CLI) + "</code></pre></div>",
        '<h3 class="cases-title">The 12 cases</h3>',
        '<table class="cases table-stack">',
        '<caption class="visually-hidden">The 12 probe cases and the regression each one catches</caption>',
        "<thead><tr><th scope=\"col\" class=\"col-n\">#</th><th scope=\"col\">Case</th>"
        '<th scope="col">Category</th><th scope="col">What it catches</th></tr></thead>',
        "<tbody>" + "".join(rows) + "</tbody>",
        "</table>",
        '<h3 class="cases-title">Measurement modes + data honesty</h3>',
        '<ul class="modes">' + "".join(mode_lines) + "</ul>",
        "<p>Nothing is interpolated, averaged or invented. Manual records name only the probes that were "
        "actually run, tok/s figures are copied verbatim from the benchmark session, and failed probes keep "
        "their raw output so a break can be diagnosed instead of guessed at.</p>",
        "</div>",
        "</section>",
    ])


def render_index(records: Sequence[Dict[str, Any]], site_url: str,
                 engines: Sequence[str]) -> str:
    n = len(records)
    counts = {"PASS": 0, "PARTIAL": 0, "FAIL": 0}
    for rec in records:
        counts[rec["verdict"]] += 1
    total_probes = sum(rec["total_cases"] for rec in records)
    data_as_of = max((rec["tested_at"] for rec in records), default="n/a")

    title = 'Local Tool Bench: real-hardware tool_choice="auto" compatibility for local LLMs'
    description = ("Leaderboard of local LLMs tested for tool calling under tool_choice=auto on real hardware: "
                   "verdicts, probe pass counts, coding and harmonic-mean throughput, long-decode speed and "
                   "TTFT. Data as of " + data_as_of + ".")
    eyebrow = ("Local LLM leaderboard · Data as of "
               '<time datetime="%s">%s</time>' % (esc(data_as_of), esc(data_as_of))
               if DATE_RE.match(data_as_of) else "Local LLM leaderboard")
    when = data_as_of if DATE_RE.match(data_as_of) else None

    website = {
        "@context": "https://schema.org", "@type": "WebSite",
        "name": SITE_TITLE, "url": site_url + "/", "description": TAGLINE,
        "publisher": _org(),
    }
    itemlist = {
        "@context": "https://schema.org", "@type": "ItemList",
        "name": SITE_TITLE + " leaderboard", "numberOfItems": n,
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
        "description": "Real-hardware tool_choice=\"auto\" compatibility results for %d local model(s), "
                       "with throughput metrics, verdicts and raw failure diagnostics." % n,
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
    head_extra = "\n".join([
        '<script>document.documentElement.className += " js";</script>',
        jsonld(website), jsonld(itemlist), jsonld(dataset),
    ])

    callout_rec, callout_case = pick_failure_callout(records)
    callout = _callout(callout_rec, callout_case) if callout_rec and callout_case else ""

    hero = "\n".join([
        '<section class="hero">',
        '<div class="wrap">',
        _eyebrow(eyebrow),
        '<h1>Real-hardware <code>tool_choice="auto"</code> compatibility for local LLMs: not just tok/s.</h1>',
        '<p class="lede">A model can post impressive tok/s and still silently drop every tool call under '
        'tool_choice="auto", which turns an agent into a chatbot that only looks like it works. '
        "Every record here was measured on real hardware, lists exactly which probes were run, and keeps the "
        "raw failure snippets so a break can be diagnosed rather than guessed at.</p>",
        _stats_strip(counts, n, total_probes),
        "</div>",
        "</section>",
    ])

    leaderboard = "\n".join([
        '<section id="leaderboard" class="section section-leaderboard">',
        '<div class="wrap">',
        '<div class="section-head">',
        "<div>" + _eyebrow("01 · Results") + "<h2>Leaderboard</h2></div>",
        '<p class="section-note">Sorted by verdict, test date, then harmonic-mean throughput.</p>',
        "</div>",
        _filters(records, engines),
        _leaderboard_table(records),
        "</div>",
        "</section>",
    ])

    return "\n".join([
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        _head(title, description, site_url + "/", "style.css", "website", head_extra),
        "</head>",
        "<body>",
        '<a class="skip-link" href="#main">Skip to content</a>',
        _header(""),
        '<main id="main" tabindex="-1">',
        hero,
        callout,
        leaderboard,
        _methodology(records),
        "</main>",
        _footer("", data_as_of),
        '<script src="app.js"></script>',
        "</body>",
        "</html>",
        "",
    ])


# ---------------------------------------------------------------------------
# Detail pages
# ---------------------------------------------------------------------------

def _meta_dl(rec: Dict[str, Any]) -> str:
    items: List[Tuple[str, str]] = [
        ("Variant", esc(variant_label(rec["variant_type"])) + ' <span class="tag">' + esc(rec["variant_type"]) + "</span>"),
        ("Engine", esc(rec["engine"])),
        ("Quant", '<span class="mono">' + soft(rec["quant"]) + "</span>"),
        ("Draft model", soft(rec["draft_model"])),
        ("Hardware", esc(rec["hardware"])),
        ("Platform", esc(platform_label(rec["platform"])) + ' <span class="tag">' + esc(rec["platform"]) + "</span>"),
        ("RAM", num_html(rec["ram_gib"]) + ' <span class="unit">GiB</span>'),
        ("Reasoning effort", esc(rec["reasoning_effort"])),
        ("Tested", '<time datetime="%s">%s</time>' % (esc(rec["tested_at"]), esc(rec["tested_at"]))),
        ("Measurement mode", "<code>" + esc(rec.get("measurement_mode") or "n/a") + "</code>"),
    ]
    fallback = rec.get("forced_fallback_passed")
    if fallback is True:
        fallback_html = badge("PASS") + ' <span class="note">tool_choice=required parsed a valid call</span>'
    elif fallback is False:
        fallback_html = badge("FAIL") + ' <span class="note">tool_choice=required also failed</span>'
    else:
        fallback_html = '<span class="na">n/a</span> <span class="note">no forced run recorded</span>'
    items.append(("Probes", num_html(rec["passed_cases"]) + " / " + num_html(rec["total_cases"])
                  + ' <span class="note">auto pass rate ' + esc(fmt(rec["auto_tool_pass_rate"])) + "%</span>"))
    items.append(("Forced fallback", fallback_html))
    evidence = rec.get("evidence_url") or ""
    if evidence:
        if re.match(r"^https?://", evidence):
            items.append(("Evidence", '<a href="' + esc(evidence) + '" rel="noopener">' + esc(evidence) + "</a>"))
        else:
            items.append(("Evidence", '<span class="mono">' + esc(evidence) + "</span>"))
    return ('<dl class="meta">'
            + "".join("<div><dt>%s</dt><dd>%s</dd></div>" % (esc(label), value) for label, value in items)
            + "</dl>")


def _metrics_table(rec: Dict[str, Any]) -> str:
    rows = []
    for key, value in rec["metrics"].items():
        rows.append("<tr><td>" + esc(metric_label(key)) + "</td>"
                    '<td class="col-key mono-key">' + esc(key) + "</td>"
                    + '<td class="cell-num">' + num_html(value) + "</td></tr>")
    if not rows:
        rows.append('<tr><td colspan="3">No metrics recorded.</td></tr>')
    return "\n".join([
        '<table class="metrics">',
        '<caption class="visually-hidden">Throughput and quality metrics recorded for this model</caption>',
        "<thead><tr><th scope=\"col\">Metric</th><th scope=\"col\" class=\"col-key\">Metric key</th>"
        '<th scope="col" class="col-num">Value</th></tr></thead>',
        "<tbody>" + "".join(rows) + "</tbody>",
        "</table>",
    ])


def _cases_table(rec: Dict[str, Any]) -> str:
    rows = []
    for case in rec["cases"]:
        passed = bool(case.get("passed"))
        result = ('<span class="badge badge-pass badge-sm">PASS</span>' if passed
                  else '<span class="badge badge-fail badge-sm">FAIL</span>')
        note = _case_note(case)
        extras = _case_extras(case)
        if extras:
            note = (note + " " if note else "") + '<span class="case-extra">' + esc("; ".join(extras)) + "</span>"
        tokens = num_html(case.get("prompt_tokens")) + " / " + num_html(case.get("completion_tokens"))
        raw = case.get("raw_content_preview")
        raw_html = '<pre class="raw"><code>' + esc(raw) + "</code></pre>" if raw else '<span class="na">n/a</span>'
        cells = [
            td("Case", "<code>" + soft(case["case_id"]) + "</code>", "cell-case"),
            td("Category", esc(case["category"])),
            td("Result", result, "cell-result"),
            td("Latency", num_html(case.get("latency_ms")) + ' <span class="unit">ms</span>'),
            td("Tokens p / c", tokens),
            td("Note / reason", note if note else '<span class="na">n/a</span>', "cell-note"),
            td("Raw snippet", raw_html, "cell-raw"),
        ]
        rows.append('<tr class="%s">%s</tr>' % ("pass" if passed else "fail", "".join(cells)))
    return "\n".join([
        '<table class="cases-detail table-stack">',
        '<caption class="visually-hidden">Every probe run against this model</caption>',
        "<thead><tr><th scope=\"col\">Case</th><th scope=\"col\">Category</th><th scope=\"col\">Result</th>"
        '<th scope="col" class="col-num">Latency</th><th scope="col">Tokens (p / c)</th>'
        '<th scope="col">Note / reason</th><th scope="col">Raw snippet</th></tr></thead>',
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

    title = "%s: %s on tool_choice=\"auto\" · %s" % (rec["display_name"], rec["verdict"], SITE_TITLE)
    description = ("%s: %s, %s/%s probes passed under tool_choice=auto on %s. Engine %s, quant %s. Coding %s tok/s, "
                   "HMean %s tok/s. Data as of %s." % (
                       rec["display_name"], rec["verdict"], fmt(rec["passed_cases"]), fmt(rec["total_cases"]),
                       rec["hardware"], rec["engine"], rec["quant"], fmt(metrics.get("coding_tok_s")),
                       fmt(metrics.get("hmean_tok_s")), rec["tested_at"]))
    summary = ("%s: %s of %s probes passed under tool_choice=auto (auto pass rate %s%%). %s"
               % (rec["verdict"], fmt(rec["passed_cases"]), fmt(rec["total_cases"]),
                  fmt(rec["auto_tool_pass_rate"]), rec["hardware"]))
    dataset = {
        "@context": "https://schema.org", "@type": "Dataset",
        "name": "%s: tool_choice=\"auto\" probe record" % rec["display_name"],
        "description": summary,
        "url": page_url,
        "dateModified": rec["tested_at"],
        "keywords": ["local LLM", "tool calling", "tool_choice", rec["variant_type"], rec["platform"], rec["engine"]],
        "creator": _org(),
        "identifier": rec["model_id"],
        "variableMeasured": list(metrics.keys()),
        "isAccessibleForFree": True,
        "distribution": {
            "@type": "DataDownload", "contentUrl": site_url + "/data.json",
            "encodingFormat": "application/json",
        },
    }
    tech = {
        "@context": "https://schema.org", "@type": "TechArticle",
        "headline": '%s: tool_choice="auto" %s on %s' % (rec["display_name"], rec["verdict"], rec["hardware"]),
        "description": summary,
        "datePublished": rec["tested_at"],
        "dateModified": rec["tested_at"],
        "author": _org(),
        "publisher": _org(),
        "articleBody": summary + " " + rec["diagnosis"],
        "about": rec["display_name"],
        "mentions": rec["engine"],
        "mainEntityOfPage": page_url,
    }
    head_extra = jsonld(dataset) + "\n" + jsonld(tech)

    pager = []
    if prev_rec:
        pager.append('<a class="pager-prev" href="../models/%s.html">&larr; %s</a>'
                     % (esc(prev_rec["slug"]), esc(prev_rec["display_name"])))
    pager.append('<a class="pager-back" href="../index.html#leaderboard">Back to leaderboard</a>')
    if next_rec:
        pager.append('<a class="pager-next" href="../models/%s.html">%s &rarr;</a>'
                     % (esc(next_rec["slug"]), esc(next_rec["display_name"])))

    evidence = rec.get("evidence_url") or ""
    evidence_html = ""
    if evidence and re.match(r"^https?://", evidence):
        evidence_html = ('<p class="evidence">Evidence: <a href="' + esc(evidence) + '" rel="noopener">'
                         + esc(evidence) + "</a></p>")

    return "\n".join([
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        _head(title, description, page_url, "../style.css", "article", head_extra),
        "</head>",
        "<body>",
        '<a class="skip-link" href="#main">Skip to content</a>',
        _header("../"),
        '<main id="main" class="wrap report" tabindex="-1">',
        '<nav class="breadcrumb" aria-label="Breadcrumb"><ol>'
        '<li><a href="../index.html">Leaderboard</a></li>'
        '<li aria-current="page">' + esc(rec["display_name"]) + "</li></ol></nav>",
        "<article>",
        _eyebrow("Model report · Tested <time datetime=\"%s\">%s</time>" % (esc(rec["tested_at"]), esc(rec["tested_at"]))),
        "<h1>" + esc(rec["display_name"]) + "</h1>",
        '<p class="report-sub">' + badge(rec["verdict"]) + "<span>"
        + num_html(rec["passed_cases"]) + " / " + num_html(rec["total_cases"])
        + ' probes under <code>tool_choice="auto"</code> · auto pass rate '
        + num_html(rec["auto_tool_pass_rate"]) + "%</span></p>",
        '<p class="model-id-line">Model ID <code>' + soft(rec["model_id"]) + "</code></p>",
        _meta_dl(rec),
        '<section id="metrics"><h2>Metrics</h2>' + _metrics_table(rec) + "</section>",
        '<section id="cases"><h2>Case-by-case results</h2><p class="section-lede">Measurement mode '
        + "<code>" + esc(mode) + "</code>. " + esc(fmt(rec["passed_cases"])) + " of "
        + esc(fmt(rec["total_cases"])) + " probes passed; latency and token counts show n/a when the record does not carry them.</p>"
        + _cases_table(rec) + "</section>",
        '<section id="diagnosis"><h2>Diagnosis</h2>'
        '<p class="diag-quote">' + esc(rec.get("diagnosis")) + "</p>" + evidence_html
        + '<h3>Source note</h3><p class="source">' + esc(rec.get("source_note")) + "</p></section>",
        "</article>",
        '<nav class="pager" aria-label="Model reports">' + "".join(pager) + "</nav>",
        "</main>",
        _footer("../", max(r["tested_at"] for r in records)),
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
    lines = [
        "# " + SITE_TITLE,
        "",
        "> Real-hardware tool_choice=\"auto\" compatibility for local LLMs, not just tok/s. Data as of %s." % data_as_of,
        "",
        "Models are probed on real hardware for tool_choice=\"auto\" behaviour. The harness defines 12 cases (single calls, "
        "parallel calls, multi-turn round trips, strict schemas, optional arguments, restraint, numeric types, "
        "ambiguous tool selection and a forced-vs-auto canary). Verdict rule: PASS when every case passes; "
        "FAIL when zero non-restraint cases pass or the auto pass rate is below 50%; otherwise PARTIAL. "
        "Manual-verified-probe records list only the probes actually run, and nothing is interpolated or invented.",
        "",
        "## Models (%d)" % len(records),
        "",
    ]
    if not records:
        lines.append("No models recorded yet.")
    for rec in records:
        url = "%s/models/%s.html" % (site_url, rec["slug"])
        ram = fmt(rec["ram_gib"])
        lines.append("- [%s](%s): %s %s/%s probes. Variant: %s (%s). Engine: %s. Quant: %s. Draft model: %s. Tested: %s." % (
            rec["display_name"], url, rec["verdict"], fmt(rec["passed_cases"]), fmt(rec["total_cases"]),
            variant_label(rec["variant_type"]), rec["variant_type"], rec["engine"], rec["quant"],
            rec["draft_model"], rec["tested_at"]))
        lines.append("  Hardware: %s, %s GiB RAM. Platform: %s. Reasoning effort: %s. %s." % (
            rec["hardware"], ram, platform_label(rec["platform"]), rec["reasoning_effort"], _llm_metrics(rec)))
        extra = []
        fallback = rec.get("forced_fallback_passed")
        if fallback is not None:
            extra.append("forced_fallback_passed=%s" % ("true" if fallback else "false"))
        extra.append("measurement_mode=%s" % (rec.get("measurement_mode") or "n/a"))
        extra.append("probes run: %s" % ", ".join(
            "%s (%s)" % (c["case_id"], "pass" if c.get("passed") else "fail") for c in rec["cases"]))
        lines.append("  %s" % "; ".join(extra) + ".")
        lines.append("  Diagnosis: %s" % rec["diagnosis"])
        if rec.get("evidence_url"):
            lines.append("  Evidence: %s" % rec["evidence_url"])
        lines.append("")
    case_ids = ", ".join("%d) %s" % (number, case_id) for number, case_id, _c, _d in PROBE_CASES)
    lines.extend([
        "## Methodology",
        "",
        "The harness offers OpenAI-compatible tools and checks 12 cases under tool_choice=auto: " + case_ids + ".",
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

STYLE_CSS = r"""/* Local Tool Bench: editorial light-mode stylesheet. No external resources. */
:root {
  --paper: #faf9f6;
  --paper-2: #f3f1ec;
  --ink: #15171a;
  --ink-2: #3a3e44;
  --muted: #5b6069;
  --rule: #e2dfd8;
  --accent: #0b4fa8;
  --accent-tint: #eaf1fa;
  --accent-rule: #b9cfe8;
  --pass: #1b7f4d; --pass-tint: #eef6f1; --pass-rule: #bfdcc9;
  --partial: #a15c00; --partial-tint: #fbf3e4; --partial-rule: #ecd3a8;
  --fail: #b3261e; --fail-tint: #fbeeed; --fail-rule: #ecc2be;
  --serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  --mono: ui-monospace, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
  --max: 1120px;
}

*, *::before, *::after { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; scroll-padding-top: 84px; }
@media (prefers-reduced-motion: no-preference) { html { scroll-behavior: smooth; } }
body {
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font: 16px/1.6 var(--sans);
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}
/* Safety net only. Every rule below keeps its content inside the viewport by itself; this just
   guarantees that a stray long token can never produce a horizontal scrollbar. */
html, body { overflow-x: clip; }
h1, h2, h3, p, dl, dd, figure, pre, ul, ol { margin: 0; }
ul, ol { padding: 0; list-style: none; }
a { color: var(--accent); text-decoration: underline; text-decoration-thickness: 1px; text-underline-offset: .18em; }
a:hover { text-decoration-thickness: 2px; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 2px; }
code, pre, .num, .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
code { font-size: .9em; background: var(--paper-2); padding: .1em .35em; border-radius: 3px; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; }
pre code { background: none; padding: 0; font-size: inherit; color: inherit; }
.na { color: var(--muted); font-family: var(--mono); font-size: .92em; }
.unit { color: var(--muted); font-size: .8em; font-family: var(--sans); }
.wrap { max-width: var(--max); margin: 0 auto; padding: 0 40px; }
.visually-hidden {
  position: absolute !important; width: 1px; height: 1px; margin: -1px; padding: 0;
  overflow: hidden; clip: rect(0 0 0 0); clip-path: inset(50%); white-space: nowrap; border: 0;
}
.skip-link {
  position: absolute; left: 16px; top: -100px; z-index: 100;
  background: var(--ink); color: var(--paper); padding: 8px 12px; border-radius: 4px; font-size: 14px;
}
.skip-link:focus { top: 12px; color: var(--paper); }

/* ---------- Badges and tags (the only place verdict colors appear) ---------- */
.badge {
  display: inline-flex; align-items: center; gap: 6px;
  font: 600 11px/1 var(--sans); letter-spacing: .1em; text-transform: uppercase;
  padding: 5px 8px 4px; border-radius: 3px; border: 1px solid; white-space: nowrap; vertical-align: middle;
}
.badge::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
.badge-sm { font-size: 10px; padding: 4px 7px 3px; gap: 5px; }
.badge-pass { color: var(--pass); background: var(--pass-tint); border-color: var(--pass-rule); }
.badge-partial { color: var(--partial); background: var(--partial-tint); border-color: var(--partial-rule); }
.badge-fail { color: var(--fail); background: var(--fail-tint); border-color: var(--fail-rule); }
.tag {
  display: inline-block; font: 500 10.5px/1 var(--sans); letter-spacing: .08em; text-transform: uppercase;
  color: var(--ink-2); border: 1px solid var(--rule); border-radius: 3px; padding: 4px 6px 3px;
  background: var(--paper); white-space: nowrap; vertical-align: middle;
}

/* ---------- Header ---------- */
.site-header {
  position: sticky; top: 0; z-index: 20;
  background: var(--paper); border-top: 3px solid var(--ink); border-bottom: 1px solid var(--rule);
}
.header-inner {
  display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between;
  gap: 6px 24px; padding-top: 12px; padding-bottom: 12px;
}
.wordmark { font-family: var(--serif); font-size: 20px; font-weight: 600; letter-spacing: -.01em; color: var(--ink); text-decoration: none; }
.wordmark:hover { color: var(--accent); }
.site-nav { display: flex; flex-wrap: wrap; gap: 2px 20px; font-size: 13.5px; font-weight: 500; }
.site-nav a { color: var(--ink-2); text-decoration: none; padding: 2px 0; }
.site-nav a:hover { color: var(--accent); text-decoration: underline; }

/* ---------- Typography ---------- */
.eyebrow {
  font-size: 11.5px; font-weight: 600; letter-spacing: .14em; text-transform: uppercase;
  color: var(--muted); margin: 0 0 12px;
}
.eyebrow time { color: var(--ink-2); white-space: nowrap; }
.section h2, .section-leaderboard h2 { font-family: var(--serif); font-size: 30px; font-weight: 500; letter-spacing: -.01em; line-height: 1.15; }
.section-lede { color: var(--ink-2); max-width: 70ch; margin-top: 14px; font-size: 16.5px; }

/* ---------- Hero ---------- */
.hero { padding: 60px 0 44px; }
.hero h1 {
  font-family: var(--serif); font-weight: 400; font-size: clamp(32px, 4.2vw, 50px);
  line-height: 1.1; letter-spacing: -.015em; max-width: 20em; margin-bottom: 20px;
}
.hero h1 code { font-size: .72em; color: var(--accent); background: none; padding: 0; letter-spacing: -.01em; font-weight: 500; }
.lede { font-size: 19px; line-height: 1.55; color: var(--ink-2); max-width: 64ch; margin-bottom: 40px; }
.stats { display: grid; grid-template-columns: repeat(5, 1fr); border-top: 1px solid var(--ink); border-bottom: 1px solid var(--rule); }
.stat { padding: 16px 20px 14px 0; min-width: 0; }
.stat + .stat { border-left: 1px solid var(--rule); padding-left: 20px; }
.stat dt { display: flex; align-items: center; min-height: 22px; font-size: 11px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin-bottom: 6px; }
.stat dd { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 32px; line-height: 1; font-weight: 500; }

/* ---------- Failure diagnostic callout ---------- */
.callout { padding: 0 0 8px; }
.callout-box { background: #fff; border: 1px solid var(--rule); border-left: 4px solid var(--ink); padding: 28px 32px 28px 28px; min-width: 0; max-width: 100%; }
.callout-head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; margin-bottom: 10px; }
.callout-head .eyebrow { margin: 0; }
.callout h2 { font-family: var(--serif); font-size: 25px; font-weight: 500; line-height: 1.25; letter-spacing: -.01em; margin-bottom: 22px; max-width: 40em; min-width: 0; overflow-wrap: break-word; }
.callout h2 code { font-size: .78em; background: none; padding: 0; font-weight: 500; overflow-wrap: anywhere; }
.callout-grid { display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr); gap: 24px 40px; }
/* Grid items may shrink below their min-content and never exceed the card, so a long unbreakable
   token wraps inside its own box instead of widening the grid item or the page. */
.callout-grid > * { min-width: 0; max-width: 100%; }
.callout .label { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 6px; font-size: 11px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; min-width: 0; max-width: 100%; }
.callout .label code { font-size: 10.5px; letter-spacing: .04em; text-transform: none; overflow-wrap: anywhere; }
.callout .case-line { margin-top: 10px; font-size: 13px; color: var(--muted); }
.callout .case-line code { background: none; padding: 0; font-size: 12px; color: var(--ink-2); overflow-wrap: anywhere; }
.callout pre.raw, td pre.raw { background: var(--paper-2); border: 1px solid var(--rule); padding: 14px 16px; font-size: 13px; line-height: 1.55; color: var(--ink); overflow-wrap: anywhere; word-break: break-word; min-width: 0; max-width: 100%; }
.callout .diag { color: var(--ink-2); font-size: 15px; }
.callout .note { color: var(--ink-2); }
.mini { width: 100%; border-collapse: collapse; border-top: 1px solid var(--ink); border-bottom: 1px solid var(--ink); margin-bottom: 16px; }
.mini th, .mini td { text-align: left; padding: 10px 12px 10px 0; vertical-align: top; border-bottom: 1px solid var(--rule); font-size: 14px; overflow-wrap: anywhere; }
.mini tbody tr:last-child th, .mini tbody tr:last-child td { border-bottom: 0; }
.mini thead th { font-size: 11px; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
.mini tbody th { font-weight: 500; }
/* Fixed badge width so the FAIL / PASS descriptions start at the same x in both rows. */
.mini .badge, .mini td .na { display: inline-flex; align-items: center; min-width: 68px; justify-content: center; text-align: center; }
.callout-link { margin-top: 14px; font-size: 14px; }

/* ---------- Sections ---------- */
.section { padding: 56px 0; }
.section-leaderboard { padding-top: 40px; }
.section-head { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 8px 24px; margin-bottom: 20px; }
.section-note { font-size: 13.5px; color: var(--muted); max-width: 40ch; text-align: right; }

/* ---------- Filters ---------- */
.filters { display: none; border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); padding: 16px 0 14px; margin-bottom: 22px; }
html.js .filters { display: block; }
.filter-row { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 14px 28px; }
.filter-row + .filter-row { margin-top: 14px; padding-top: 14px; border-top: 1px dashed var(--rule); align-items: center; }
.filter-group { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.filter-grow { flex: 1 1 220px; }
.filter-label { display: block; font-size: 11px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }
.pill-row { display: flex; flex-wrap: wrap; gap: 6px; }
.pill {
  font: 500 13px/1 var(--sans); height: 34px; padding: 0 13px; border-radius: 999px;
  border: 1px solid var(--rule); background: #fff; color: var(--ink-2); cursor: pointer;
}
.pill:hover { border-color: var(--ink-2); color: var(--ink); }
.pill[aria-pressed="true"] { background: var(--ink); color: var(--paper); border-color: var(--ink); }
.pill:disabled { color: var(--muted); border-style: dashed; background: transparent; cursor: default; }
.select, .search {
  font: 14px/1 var(--sans); height: 34px; border: 1px solid var(--rule); border-radius: 6px;
  background-color: #fff; color: var(--ink); margin: 0;
}
.select {
  -webkit-appearance: none; appearance: none; padding: 0 32px 0 12px; cursor: pointer;
  background-image: url("data:image/svg+xml;charset=utf-8,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'%3E%3Cpath d='M2.5 4.5l3.5 3.5 3.5-3.5' fill='none' stroke='%235b6069' stroke-width='1.5' stroke-linecap='round'/%3E%3C/svg%3E");
  background-repeat: no-repeat; background-position: right 11px center;
}
.search { padding: 0 12px; width: 100%; max-width: 320px; }
.search::placeholder { color: var(--muted); opacity: 1; }
.segmented { display: inline-flex; border: 1px solid var(--rule); border-radius: 6px; background: #fff; overflow: hidden; }
.seg { font: 500 13px/1 var(--sans); height: 32px; padding: 0 12px; border: 0; border-left: 1px solid var(--rule); background: transparent; color: var(--ink-2); cursor: pointer; white-space: nowrap; }
.seg:first-child { border-left: 0; }
.seg:hover { color: var(--ink); background: var(--paper-2); }
.seg[aria-pressed="true"] { background: var(--accent); color: #fff; }
.fit-status, .filter-status { font-size: 13.5px; color: var(--muted); }
.filter-status { margin-top: 12px; }
.link-btn { font: inherit; font-size: inherit; color: var(--accent); background: none; border: 0; padding: 0; cursor: pointer; text-decoration: underline; text-underline-offset: .18em; }
.link-btn:hover { text-decoration-thickness: 2px; }

/* ---------- Leaderboard table ---------- */
#leaderboard-table { width: 100%; border-collapse: collapse; border-top: 2px solid var(--ink); border-bottom: 2px solid var(--ink); }
#leaderboard-table thead th {
  text-align: left; vertical-align: bottom; padding: 12px 14px 10px 0;
  font-size: 11px; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: var(--muted);
  border-bottom: 1px solid var(--ink);
}
#leaderboard-table thead th code { font-size: 10.5px; background: none; padding: 0; letter-spacing: .06em; }
#leaderboard-table thead th.col-pair { white-space: nowrap; }
#leaderboard-table thead th.col-num, #leaderboard-table td.cell-num { text-align: right; }
#leaderboard-table thead th.col-actions { padding-right: 0; text-align: right; }
#leaderboard-table thead th.col-model { width: 22%; }
#leaderboard-table thead th.col-engine { width: 14%; }
#leaderboard-table thead th.col-hw { width: 15%; }
#leaderboard-table thead th.col-verdict { width: 12%; }
#leaderboard-table thead th.col-coding { width: 7%; }
#leaderboard-table thead th.col-pair { width: 10%; }
#leaderboard-table thead th.col-hmean { width: 7%; }
#leaderboard-table thead th.col-actions { width: 13%; }
#leaderboard-table tbody tr.row-main td { padding: 18px 14px 18px 0; border-bottom: 1px solid var(--rule); vertical-align: top; }
#leaderboard-table tbody.is-last tr.row-main td { border-bottom: 0; }
#leaderboard-table tbody tr.row-main td.cell-actions { padding-right: 0; }
#leaderboard-table tbody.model:hover tr.row-main td { background: var(--paper-2); }
.model-name { display: inline; font-weight: 600; font-size: 15px; line-height: 1.35; color: var(--ink); text-decoration: underline; text-decoration-color: var(--rule); }
.model-name:hover { color: var(--accent); text-decoration-color: currentColor; }
.cell-model .tag { margin-top: 8px; }
.model-id { display: block; margin-top: 5px; font-family: var(--mono); font-size: 12px; line-height: 1.45; color: var(--muted); overflow-wrap: anywhere; }
.engine, .quant, .hw, .ram { display: block; }
.quant { color: var(--muted); font-size: 13.5px; margin-top: 2px; overflow-wrap: anywhere; }
.hw { font-size: 14px; }
.ram { margin-top: 4px; font-size: 14px; }
.fit-chip { display: inline-block; margin-left: 8px; font: 600 10px/1 var(--sans); letter-spacing: .08em; text-transform: uppercase; color: var(--accent); background: var(--accent-tint); border: 1px solid var(--accent-rule); border-radius: 3px; padding: 3px 5px 2px; vertical-align: middle; }
.probes { display: block; margin-top: 7px; font-size: 12.5px; color: var(--muted); }
.pair > span { display: block; white-space: nowrap; }
.pair .unit { display: inline; }
.cell-num { white-space: nowrap; }
.cell-num .num { font-size: 15px; }
.cell-key .num { font-weight: 600; font-size: 16px; }
.cell-actions { white-space: nowrap; text-align: right; }
.expand {
  display: inline-flex; align-items: center; gap: 6px; height: 28px; padding: 0 10px;
  font: 500 12.5px/1 var(--sans); color: var(--ink-2); background: #fff; border: 1px solid var(--rule); border-radius: 4px; cursor: pointer;
}
.expand:hover { border-color: var(--ink-2); color: var(--ink); }
.chev { width: 6px; height: 6px; border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor; transform: rotate(45deg) translate(-1px, -1px); transition: transform .15s; }
.expand[aria-expanded="true"] .chev { transform: rotate(-135deg) translate(-1px, -1px); }
.detail-link { margin-left: 12px; font-size: 12.5px; font-weight: 500; }
html:not(.js) .expand, html:not(.js) .copy { display: none; }
tr.row-detail td { padding: 0 0 20px; border-bottom: 1px solid var(--rule); }
tbody.is-last tr.row-detail td { border-bottom: 0; }
.row-detail-inner { background: var(--paper-2); border: 1px solid var(--rule); padding: 18px 20px; display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr); gap: 20px 32px; }
.row-detail h3 { font-size: 11px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }
.row-detail p { font-size: 14px; color: var(--ink-2); }
.row-meta { margin-top: 8px; font-size: 13px; color: var(--muted) !important; }
.case-list { display: grid; gap: 5px; font-size: 13.5px; }
.case-list li { display: grid; grid-template-columns: 10px auto 1fr; gap: 8px; align-items: baseline; color: var(--ink-2); }
.case-list code { background: #fff; font-size: 12px; overflow-wrap: anywhere; }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--pass); }
li.fail .dot { background: var(--fail); }
.case-note, .case-extra { color: var(--muted); }
.case-extra { font-family: var(--mono); font-size: 12px; overflow-wrap: anywhere; }
.row-more { margin-top: 14px; font-size: 13.5px; }
tr.row-main.fits td { background: var(--accent-tint); }
tr.row-main.fits td.cell-model { box-shadow: inset 3px 0 0 var(--accent); }
tr.row-main.no-fit td { color: var(--muted); }
tr.row-main.no-fit td .model-name, tr.row-main.no-fit td .num, tr.row-main.no-fit td .hw, tr.row-main.no-fit td .engine { color: var(--muted); }
tr.row-main.no-fit td .badge { opacity: .55; }
tr.row-main.no-fit td .fit-chip { display: none; }
.empty { padding: 28px 16px; text-align: center; color: var(--muted); font-size: 14.5px; background: var(--paper-2); }

/* ---------- Methodology ---------- */
.section-methodology { border-top: 1px solid var(--rule); }
.rules { display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px 40px; margin: 32px 0 40px; }
.rules h3, .cmd-head h3, .cases-title { font-size: 11px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }
.rules p { font-size: 14.5px; color: var(--ink-2); }
.cmd-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.cmd { background: var(--paper-2); border: 1px solid var(--rule); margin-bottom: 36px; }
.cmd pre { padding: 16px 18px; font-size: 12.5px; line-height: 1.65; }
.copy {
  font: 500 12.5px/1 var(--sans); height: 28px; padding: 0 10px; border: 1px solid var(--rule); border-radius: 4px;
  background: #fff; color: var(--ink-2); cursor: pointer;
}
.copy:hover { border-color: var(--ink-2); color: var(--ink); }
.cases, .cases-detail { width: 100%; border-collapse: collapse; border-top: 1px solid var(--ink); border-bottom: 1px solid var(--ink); margin-bottom: 36px; }
.cases th, .cases-detail th { text-align: left; font-size: 11px; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); padding: 10px 14px 8px 0; border-bottom: 1px solid var(--ink); vertical-align: bottom; }
.cases td, .cases-detail td { padding: 11px 14px 11px 0; border-bottom: 1px solid var(--rule); vertical-align: top; font-size: 14px; color: var(--ink-2); }
.cases tr:last-child td, .cases-detail tr:last-child td { border-bottom: 0; }
.cases .cell-n { width: 36px; color: var(--muted); }
.cases .cell-case { white-space: nowrap; }
.cases .cell-case code { background: none; padding: 0; color: var(--ink); font-size: 13px; }
.cases-detail .cell-case code { background: none; padding: 0; color: var(--ink); font-size: 13px; overflow-wrap: anywhere; }
.cases-detail th.col-num, .cases-detail td.cell-result { text-align: left; }
.cases-detail td.cell-result { white-space: nowrap; }
.modes { display: grid; gap: 8px; font-size: 14.5px; color: var(--ink-2); max-width: 80ch; margin-bottom: 14px; }
.section-methodology > .wrap > p:last-child { font-size: 14.5px; color: var(--ink-2); max-width: 80ch; }

/* ---------- Detail report ---------- */
.report { padding-top: 22px; padding-bottom: 64px; }
.breadcrumb ol { display: flex; flex-wrap: wrap; gap: 8px; font-size: 13px; color: var(--muted); }
.breadcrumb li:first-child::after { content: "/"; margin-left: 8px; color: var(--muted); }
.breadcrumb li[aria-current] { overflow-wrap: anywhere; }
.report .eyebrow { margin-top: 28px; }
.report h1 { font-family: var(--serif); font-size: clamp(30px, 3.6vw, 42px); font-weight: 400; line-height: 1.12; letter-spacing: -.015em; margin-bottom: 14px; }
.report-sub { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 12px; font-size: 15px; color: var(--ink-2); margin-bottom: 8px; }
.model-id-line { font-size: 13px; color: var(--muted); margin-bottom: 26px; }
.model-id-line code { background: none; padding: 0; color: var(--ink-2); overflow-wrap: anywhere; }
.meta { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0 32px; border-top: 1px solid var(--ink); }
.meta > div { padding: 12px 0 12px; border-bottom: 1px solid var(--rule); min-width: 0; }
.meta dt { font-size: 11px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin-bottom: 4px; }
.meta dd { font-size: 14.5px; overflow-wrap: anywhere; }
.meta .note { color: var(--muted); }
.report h2 { font-family: var(--serif); font-size: 26px; font-weight: 500; letter-spacing: -.01em; margin: 44px 0 14px; padding-top: 22px; border-top: 1px solid var(--ink); }
.report h3 { font-size: 11px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin: 22px 0 6px; }
table.metrics { width: 100%; max-width: 760px; border-collapse: collapse; border-top: 1px solid var(--ink); border-bottom: 1px solid var(--ink); }
.metrics th { text-align: left; font-size: 11px; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); padding: 10px 14px 8px 0; border-bottom: 1px solid var(--ink); }
.metrics td { padding: 9px 14px 9px 0; border-bottom: 1px solid var(--rule); font-size: 14.5px; }
.metrics tr:last-child td { border-bottom: 0; }
.metrics td.cell-metric .v { display: flex; flex-wrap: wrap; gap: 4px 12px; align-items: baseline; }
.mono-key { font-family: var(--mono); font-size: 12px; color: var(--muted); }
.metrics th.col-num, .metrics td.cell-num { text-align: right; }
.metrics td.cell-num .num { font-weight: 600; }
.metrics td.col-key { white-space: nowrap; }
.diag-quote { border-left: 3px solid var(--ink); padding: 4px 0 4px 20px; font-size: 17px; line-height: 1.6; max-width: 80ch; }
.evidence { margin-top: 14px; font-size: 14px; overflow-wrap: anywhere; }
.source { font-size: 14.5px; color: var(--ink-2); max-width: 80ch; }
.cases-detail td pre.raw { margin-top: 4px; max-width: 360px; }
.pager { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px 24px; margin-top: 56px; padding-top: 16px; border-top: 1px solid var(--rule); font-size: 14px; }

/* ---------- Footer ---------- */
.site-footer { border-top: 1px solid var(--ink); padding: 26px 0 48px; font-size: 13.5px; color: var(--muted); }
.footer-inner { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px 24px; }
.footer-links { display: flex; flex-wrap: wrap; gap: 4px 18px; }
.footer-links a { color: var(--ink-2); }

/* ---------- Stacked cards (below 960px) ---------- */
@media (max-width: 959px) {
  .table-stack { display: block; width: auto; border: 0; }
  .table-stack thead { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
  .table-stack tbody { display: block; }
  .table-stack td[data-label]::before {
    content: attr(data-label); font-size: 10.5px; line-height: 1.5; font-weight: 600; letter-spacing: .08em;
    text-transform: uppercase; color: var(--muted); padding-top: 3px; overflow-wrap: anywhere; min-width: 0;
  }
  /* Stats strip: 3 + 2 once the labels can wrap. */
  .stats { grid-template-columns: repeat(3, 1fr); }
  .stat dt { font-size: 10px; letter-spacing: .08em; min-height: 32px; }
  .stat, .stat + .stat { padding: 12px 12px 12px 0; border-left: 0; }
  .stat:nth-child(3n+2), .stat:nth-child(3n) { padding-left: 12px; border-left: 1px solid var(--rule); }
  .stat:nth-child(n+4) { border-top: 1px solid var(--rule); }

  /* Detail-page case table: one card per probe, label column + value column. */
  .cases-detail tbody tr {
    display: block; background: #fff; border: 1px solid var(--rule); border-radius: 8px;
    padding: 4px 16px; margin: 0 0 12px;
  }
  .cases-detail tbody td {
    display: grid; grid-template-columns: minmax(100px, 32%) minmax(0, 1fr); gap: 12px; padding: 10px 0;
    border-bottom: 1px solid var(--rule); text-align: left; vertical-align: top; white-space: normal;
  }
  .cases-detail tbody td:last-child { border-bottom: 0; }
  .cases-detail td pre.raw { max-width: 100%; }
  .cases-detail td.cell-raw { grid-template-columns: minmax(0, 1fr); gap: 0; }
  .cases-detail td.cell-raw::before { margin-bottom: 6px; }
  .table-stack td:not([data-label]) .v { grid-column: 1 / -1; }
  .metrics .col-key { display: none; }

  /* Methodology 12 cases: compact two-row cards (case id + category, then what it catches). */
  .cases tbody tr {
    display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px 12px; align-items: center;
    padding: 12px 16px; background: #fff; border: 1px solid var(--rule); border-radius: 8px; margin: 0 0 8px;
  }
  .cases tbody td { display: block; padding: 0; border: 0; }
  .cases tbody td.cell-n { display: none; }
  .cases tbody td[data-label]::before { display: none; }
  .cases tbody td.cell-catches { grid-column: 1 / -1; }
  .cases tbody td.cell-catches .v { display: block; }
  .cases tbody td.cell-cat { justify-self: end; }
  #leaderboard-table { border: 0; }
  #leaderboard-table tbody.model {
    display: block; background: #fff; border: 1px solid var(--rule); border-radius: 8px;
    padding: 4px 16px 6px; margin: 0 0 12px;
  }
  #leaderboard-table tbody.tbody-empty { display: block; }
  #leaderboard-table tbody tr, #leaderboard-table tbody td { display: block; }
  #leaderboard-table tbody tr.row-main { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); column-gap: 6px; }
  #leaderboard-table tbody tr.row-main td {
    grid-column: 1 / -1; display: grid; grid-template-columns: minmax(112px, 36%) minmax(0, 1fr); gap: 10px; padding: 10px 0;
    border-bottom: 1px solid var(--rule); vertical-align: top; text-align: left; min-width: 0; white-space: normal;
  }
  #leaderboard-table tbody tr.row-main td.cell-num {
    grid-column: auto; display: block; padding: 12px 6px 10px 10px;
    border-bottom: 1px solid var(--rule); border-left: 1px solid var(--rule);
  }
  #leaderboard-table tbody tr.row-main td:nth-child(5) { border-left: 0; padding-left: 0; }
  #leaderboard-table tbody tr.row-main td.cell-num::before { display: block; padding-top: 0; margin-bottom: 5px; line-height: 1.35; }
  #leaderboard-table tbody tr.row-main td.cell-verdict::before {
    font-family: var(--mono); font-size: 10px; font-weight: 500; letter-spacing: 0; text-transform: none;
  }
  #leaderboard-table tbody tr.row-main td.cell-actions { grid-column: 1 / -1; display: flex; gap: 14px; align-items: center; padding: 12px 0 8px; border-bottom: 0; text-align: left; }
  #leaderboard-table tbody tr.row-detail td { display: block; padding: 0 0 10px; border-bottom: 0; }
  #leaderboard-table tbody.model.fits { box-shadow: inset 3px 0 0 var(--accent); border-color: var(--accent-rule); }
  #leaderboard-table tbody tr.row-main.fits td { background: none; }
  #leaderboard-table tbody tr.row-main.fits td.cell-model { box-shadow: none; }
  #leaderboard-table tbody.model.no-fit { opacity: .5; }
  #leaderboard-table tbody tr.row-main.no-fit td { color: inherit; }
  #leaderboard-table tbody tr.row-main.no-fit td .model-name, #leaderboard-table tbody tr.row-main.no-fit td .num,
  #leaderboard-table tbody tr.row-main.no-fit td .hw, #leaderboard-table tbody tr.row-main.no-fit td .engine { color: var(--ink); }
  #leaderboard-table tbody tr.row-main.no-fit td .badge { opacity: 1; }
  .row-detail-inner { grid-template-columns: minmax(0, 1fr); padding: 16px; }
  .row-more { margin-top: 12px; }
  .case-list li { grid-template-columns: 10px minmax(0, 1fr); }
  .case-list .case-note { grid-column: 2; }
  .row-meta code { white-space: normal; overflow-wrap: anywhere; }
}

@media (max-width: 719px) {
  .wrap { padding: 0 20px; }
  .header-inner { gap: 4px 16px; }
  .site-nav { gap: 2px 14px; font-size: 13px; }
  .hero { padding: 40px 0 32px; }
  /* Readable headline that can always wrap: the inline code token breaks anywhere as a last resort. */
  .hero h1 { font-size: clamp(26px, 7.2vw, 34px); overflow-wrap: break-word; max-width: 100%; }
  .hero h1 code { font-size: .78em; overflow-wrap: anywhere; word-break: break-word; }
  .lede { font-size: 17px; margin-bottom: 30px; }
  /* Stats strip: two clean columns, every row divided; an odd last cell (the 5th) spans the full row. */
  .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .stat, .stat + .stat { padding: 12px 12px 12px 0; border-left: 0; }
  .stat:nth-child(2n) { padding-left: 16px; border-left: 1px solid var(--rule); }
  .stat:nth-child(n+3) { border-top: 1px solid var(--rule); }
  .stat:last-child:nth-child(odd) { grid-column: 1 / -1; }
  .callout-box { padding: 20px 18px 20px 16px; }
  .callout h2 { font-size: 21px; max-width: 100%; }
  .callout-grid { grid-template-columns: minmax(0, 1fr); gap: 20px; }
  .section { padding: 40px 0; }
  .section h2, .section-leaderboard h2 { font-size: 25px; }
  .section-note { text-align: left; max-width: none; }
  .filter-row { gap: 14px 20px; }
  .filter-row + .filter-row { align-items: flex-start; flex-direction: column; }
  .segmented { display: grid; grid-template-columns: repeat(3, 1fr); width: 100%; }
  .seg { height: 34px; border-top: 1px solid var(--rule); }
  .seg:nth-child(3n+1) { border-left: 0; }
  .seg:nth-child(-n+3) { border-top: 0; }
  .search { max-width: none; }
  .rules { grid-template-columns: minmax(0, 1fr); gap: 18px; margin: 24px 0 30px; }
  .cmd pre { padding: 14px; font-size: 11.5px; }
  .meta { grid-template-columns: minmax(0, 1fr); }
  .report h2 { margin-top: 36px; }
  .stat dd { font-size: 24px; }
  .diag-quote { font-size: 16px; padding-left: 16px; }
  .footer-inner { flex-direction: column; }
  .cases-detail tbody td, #leaderboard-table tbody tr.row-main td { grid-template-columns: minmax(108px, 36%) minmax(0, 1fr); gap: 10px; }
  .cases-detail tbody td { padding: 8px 0; }
  .meta > div { padding: 10px 0; }
  .pager { flex-direction: column; }
}

/* ---------- Hidden-state rules (last, so they win the cascade) ---------- */
#leaderboard-table tr[hidden], tr.row-detail[hidden], .filters [hidden], .fit-chip[hidden] { display: none; }
html:not(.js) #leaderboard-table tr.row-detail[hidden] { display: table-row; }
@media (max-width: 959px) {
  html:not(.js) #leaderboard-table tr.row-detail[hidden] { display: block; }
  #leaderboard-table tr[hidden] { display: none; }
}
"""

APP_JS = r"""/* Local Tool Bench: progressive enhancement for the leaderboard.
   Vanilla JS, no dependencies. The page is fully readable without this file. */
(function () {
  "use strict";

  var doc = document;
  var table = doc.getElementById("leaderboard-table");
  if (!table) { return; }

  var FIT_RATIO = 0.78;
  var state = { platform: "all", verdict: "all", engine: "", query: "", ram: 0 };
  var rows = toArray(table.querySelectorAll("tbody tr.row-main[data-slug]"));

  function toArray(list) { return Array.prototype.slice.call(list); }
  function matches(el, selector) { return !!(el && el.matches && el.matches(selector)); }
  function closest(el, selector) {
    while (el && el.nodeType === 1) {
      if (matches(el, selector)) { return el; }
      el = el.parentNode;
    }
    return null;
  }
  function detailOf(row) {
    var next = row.nextElementSibling;
    return matches(next, "tr.row-detail") ? next : null;
  }

  /* ----- filters ----- */
  function syncPills(group, attr, value) {
    if (!group) { return; }
    toArray(group.querySelectorAll("[" + attr + "]")).forEach(function (btn) {
      btn.setAttribute("aria-pressed", btn.getAttribute(attr) === value ? "true" : "false");
    });
  }

  function isFiltered() {
    return state.platform !== "all" || state.verdict !== "all" || !!state.engine || !!state.query.trim();
  }

  function updateStatus(shown) {
    var status = doc.getElementById("filter-status");
    if (status) {
      status.textContent = shown === rows.length
        ? "Showing all " + rows.length + " model" + (rows.length === 1 ? "" : "s")
        : "Showing " + shown + " of " + rows.length + " models";
    }
    toArray(doc.querySelectorAll(".reset-filters")).forEach(function (btn) { btn.hidden = !isFiltered(); });
    var empty = doc.getElementById("empty-state");
    if (empty && rows.length) { empty.hidden = shown !== 0; }
  }

  function applyFit() {
    var limit = state.ram > 0 ? state.ram * FIT_RATIO : 0;
    var fit = 0;
    var known = 0;
    rows.forEach(function (row) {
      var ram = parseFloat(row.getAttribute("data-ram"));
      var has = !isNaN(ram);
      var visible = !row.hidden;
      var fits = state.ram === 0 || (has && ram <= limit);
      row.classList.toggle("fits", state.ram > 0 && fits);
      row.classList.toggle("no-fit", state.ram > 0 && has && !fits);
      // Mirror onto the card wrapper so stacked cards (mobile) tint as a whole.
      if (matches(row.parentNode, "tbody.model")) {
        row.parentNode.classList.toggle("fits", state.ram > 0 && fits);
        row.parentNode.classList.toggle("no-fit", state.ram > 0 && has && !fits);
      }
      toArray(row.querySelectorAll(".fit-chip")).forEach(function (chip) {
        chip.hidden = !(state.ram > 0 && fits);
      });
      if (visible && has) { known += 1; }
      if (visible && state.ram > 0 && fits) { fit += 1; }
    });
    var status = doc.getElementById("fit-status");
    if (status) {
      status.textContent = state.ram === 0
        ? (rows.length ? "Pick a RAM size to highlight the models that fit and run." : "")
        : fit + " of " + known + " model" + (known === 1 ? "" : "s") + (fit === 1 ? " fits" : " fit") + " in " + state.ram +
          " GB (ram_gib <= " + limit.toFixed(2) + ")";
    }
  }

  function apply() {
    var query = state.query.trim().toLowerCase();
    var shown = 0;
    rows.forEach(function (row) {
      var ok = true;
      if (state.platform !== "all" && row.getAttribute("data-platform") !== state.platform) { ok = false; }
      if (state.verdict !== "all" && row.getAttribute("data-verdict") !== state.verdict) { ok = false; }
      if (state.engine && row.getAttribute("data-engine") !== state.engine) { ok = false; }
      if (query && (row.getAttribute("data-search") || "").indexOf(query) === -1) { ok = false; }
      row.hidden = !ok;
      if (!ok) {
        var detail = detailOf(row);
        if (detail) { detail.hidden = true; }
        var btn = row.querySelector("button.expand");
        if (btn) { setExpand(btn, false); }
      }
      if (ok) { shown += 1; }
    });
    updateStatus(shown);
    applyFit();
  }

  function reset() {
    state = { platform: "all", verdict: "all", engine: "", query: "", ram: 0 };
    syncPills(doc.getElementById("platform-pills"), "data-platform", "all");
    syncPills(doc.getElementById("verdict-pills"), "data-verdict", "all");
    syncPills(doc.getElementById("ram-pills"), "data-ram", "0");
    var engine = doc.getElementById("engine");
    if (engine) { engine.value = ""; }
    var search = doc.getElementById("search");
    if (search) { search.value = ""; }
    apply();
  }

  function wirePillGroup(id, attr, onPick) {
    var group = doc.getElementById(id);
    if (!group) { return; }
    group.addEventListener("click", function (ev) {
      var btn = closest(ev.target, "[" + attr + "]");
      if (!btn || btn.disabled) { return; }
      onPick(btn.getAttribute(attr));
      syncPills(group, attr, btn.getAttribute(attr));
      apply();
    });
  }
  wirePillGroup("platform-pills", "data-platform", function (value) { state.platform = value; });
  wirePillGroup("verdict-pills", "data-verdict", function (value) { state.verdict = value; });
  wirePillGroup("ram-pills", "data-ram", function (value) { state.ram = parseFloat(value) || 0; });

  var engineSelect = doc.getElementById("engine");
  if (engineSelect) {
    engineSelect.addEventListener("change", function () { state.engine = engineSelect.value; apply(); });
  }
  var searchInput = doc.getElementById("search");
  if (searchInput) {
    searchInput.addEventListener("input", function () { state.query = searchInput.value; apply(); });
  }
  toArray(doc.querySelectorAll(".reset-filters")).forEach(function (btn) {
    btn.addEventListener("click", reset);
  });

  /* ----- expand / collapse ----- */
  function setExpand(btn, open) {
    btn.setAttribute("aria-expanded", open ? "true" : "false");
    var label = btn.querySelector(".expand-label");
    if (label) { label.textContent = open ? "Collapse" : "Expand"; }
  }
  table.addEventListener("click", function (ev) {
    var btn = closest(ev.target, "button.expand");
    if (!btn) { return; }
    var row = closest(btn, "tr.row-main");
    var detail = row ? detailOf(row) : null;
    if (!detail) { btn.hidden = true; return; }
    var open = btn.getAttribute("aria-expanded") === "true";
    setExpand(btn, !open);
    detail.hidden = open;
  });

  /* ----- copy command ----- */
  toArray(doc.querySelectorAll("[data-copy-target]")).forEach(function (btn) {
    var target = doc.getElementById(btn.getAttribute("data-copy-target") || "");
    var label = btn.querySelector(".copy-label") || btn;
    var original = label.textContent;
    var timer = null;
    if (!target || !label.textContent.trim()) { btn.hidden = true; return; }
    function flash(text) {
      label.textContent = text;
      if (timer) { window.clearTimeout(timer); }
      timer = window.setTimeout(function () { label.textContent = original; }, 1800);
    }
    function selectFallback() {
      try {
        var range = doc.createRange();
        range.selectNodeContents(target);
        var selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        flash("Select and copy");
      } catch (err) { flash("Copy failed"); }
    }
    btn.addEventListener("click", function () {
      var text = target.textContent;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () { flash("Copied"); }, selectFallback);
      } else {
        selectFallback();
      }
    });
  });

  apply();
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
