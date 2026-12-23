#!/usr/bin/env python3
"""12-case ``tool_choice="auto"`` probe harness for local LLM servers.

The harness runs a fixed list of 12 cases (11 request cases plus a canary that
re-runs case 1 under ``tool_choice="required"`` only when case 1 failed under
auto) against an OpenAI-compatible ``/chat/completions`` endpoint and records,
case by case, whether the model emits well-formed tool calls under
``tool_choice="auto"``.  It is designed to catch *silent* agent regressions:
servers that answer with plain text while leaking raw call syntax into
``content``, drop the leading zero of ``"08:00"``, return Chinese arguments as
mojibake, hallucinate extra calls after a tool result, or fabricate optional
arguments.

By default the probe is a ``pass^k`` measurement (``k = 3``): every case is
asked three times, once per everyday phrasing in ``Case.user_prompts``, at the
server's own default temperature, and passes only when all three trials pass.
``--trials 1 --temperature 0`` runs the earlier one-prompt deterministic
protocol instead (``measurement_mode: "12case-harness"``).  Fixed prompts,
fixed tool specs and the cases always run in the order of :data:`CASES`.  Only
the Python standard library is used (Python 3.9+).  The entry point is
:func:`main`.

Exit codes:

* ``0``  every case passed (verdict ``PASS``);
* ``2``  the probe ran and the verdict is ``PARTIAL`` or ``FAIL``;
* ``1``  usage or configuration error, or no usable response was received
  (server unreachable, wrong path, rejected key).

The result JSON file is written whenever a run completes, including failed runs.

Note: annotations are evaluated eagerly on purpose (no ``from __future__ import
annotations``).  On Python 3.9 ``dataclasses`` resolves string annotations via
``sys.modules[cls.__module__]``, which fails when this file is loaded with
``importlib.util.spec_from_file_location`` without registering it in
``sys.modules``.  ``typing.Optional``/``List``/``Dict`` are used instead of
``X | Y`` unions so the module stays importable on 3.9 and 3.14 alike.
"""
import argparse
import datetime
import http.client
import json
import math
import os
import pathlib
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

__all__ = [
    "SCHEMA_VERSION",
    "MEASUREMENT_MODE",
    "PASS_POW_K_MODE",
    "DEFAULT_TRIALS",
    "DEFAULT_TEMPERATURE_MODE",
    "TOOL_SPECS",
    "Case",
    "CASES",
    "TurnResult",
    "load_api_key",
    "validate_schema",
    "parse_tool_calls",
    "chat_once",
    "compute_verdict",
    "compute_trial_tally",
    "compute_trial_rate",
    "temperature_mode",
    "measurement_mode",
    "parse_temperature",
    "build_diagnosis",
    "build_parser",
    "dry_run_document",
    "main",
]

SCHEMA_VERSION = "1.0"
#: ``measurement_mode`` of a one-prompt-per-case run (the v1 protocol) and of a pass^k run.
MEASUREMENT_MODE = "12case-harness"
PASS_POW_K_MODE = "12case-pass-pow-k"
#: ``--trials`` and ``--temperature`` defaults: three phrasings per case, server default temperature.
DEFAULT_TRIALS = 3
DEFAULT_TEMPERATURE_MODE = "default"
#: Spellings of ``--temperature`` that leave the sampling temperature to the server.
SERVER_TEMPERATURE_WORDS = ("default", "server", "none")
PREVIEW_MAX_CHARS = 160
REDACTED = "[REDACTED]"
REQUEST_ERROR_PREFIX = "request error: "
NO_TOOL_CALLS_REASON = "no tool_calls under tool_choice={choice}"
HALLUCINATED_CALL_REASON = "hallucinated extra tool call after tool result"
LEADING_ZERO_HINT = "leading zero lost"
FABRICATED_OPTIONAL_HINT = "fabricated optional arg"
MOJIBAKE_HINT = "possible mojibake"
NON_AMOUNT_HINT = "amount is not numeric"
#: Categories whose pass does not prove that ``tool_choice="auto"`` works.
NON_TOOL_CATEGORIES = ("restraint", "canary")
VARIANT_TYPES = ("linear-ablation", "lora-abliterated", "stock-uncensored", "stock")
PLATFORMS = ("apple-silicon", "cuda", "rocm")
TOP_LEVEL_KEYS = (
    "schema_version",
    "measurement_mode",
    "trials_per_case",
    "temperature_mode",
    "slug",
    "tested_at",
    "model_id",
    "display_name",
    "variant_type",
    "engine",
    "quant",
    "draft_model",
    "hardware",
    "platform",
    "ram_gib",
    "reasoning_effort",
    "verdict",
    "auto_tool_pass_rate",
    "passed_cases",
    "total_cases",
    "pass_pow_k_rate",
    "single_trial_pass_rate",
    "forced_fallback_passed",
    "metrics",
    "diagnosis",
    "source_note",
    "evidence_url",
    "cases",
)
CASE_RECORD_KEYS = (
    "case_id",
    "category",
    "passed",
    "latency_ms",
    "prompt_tokens",
    "completion_tokens",
    "reason",
)
#: Keys every pass^k case record adds after ``CASE_RECORD_KEYS`` (and ``raw_content_preview``).
TRIAL_SUMMARY_KEYS = (
    "trials_passed",
    "trials_total",
    "trial_results",
)
#: Keys of one ``trial_results`` entry (plus ``raw_content_preview`` on a failed trial).
TRIAL_RECORD_KEYS = (
    "trial",
    "prompt",
    "passed",
    "latency_ms",
    "reason",
)

SYSTEM_PROMPT_EN = (
    "You are a careful assistant that can call tools. Call a tool whenever it would "
    "help answer the user; otherwise answer directly. Never invent tool results."
)
SYSTEM_PROMPT_ZH = "你是一個可以呼叫工具的助理。需要時請使用工具，不要憑空編造工具結果。"

# ---------------------------------------------------------------------------
# Tool catalog (OpenAI function-calling format)
# ---------------------------------------------------------------------------


def _tool(name: str, description: str, properties: Dict[str, Any], required: Sequence[str]) -> Dict[str, Any]:
    """Build one ``{"type": "function", "function": {...}}`` tool object."""
    parameters: Dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


TOOL_SPECS: Dict[str, Dict[str, Any]] = {
    "set_alarm": _tool(
        "set_alarm",
        "Set an alarm on the user's device. Use it whenever the user asks to be "
        "woken up or reminded at a specific time.",
        {
            "time": {
                "type": "string",
                "description": "Alarm time in 24-hour HH:MM format, for example 08:00. Keep the leading zero.",
            },
            "label": {"type": "string", "description": "Short label shown when the alarm rings."},
        },
        ("time", "label"),
    ),
    "get_weather": _tool(
        "get_weather",
        "Get the current weather for a city. Returns the temperature in Celsius and the conditions.",
        {"city": {"type": "string", "description": "Name of the city whose current weather is needed."}},
        ("city",),
    ),
    "get_time": _tool(
        "get_time",
        "Get the current local time for an IANA timezone.",
        {"timezone": {"type": "string", "description": "IANA timezone name, for example Asia/Seoul."}},
        ("timezone",),
    ),
    "search_notes": _tool(
        "search_notes",
        "Search the user's personal notes by keyword. Optionally filter by tag and "
        "limit the number of results.",
        {
            "query": {"type": "string", "description": "Keywords to look for in the notes."},
            "tag": {"type": "string", "description": "Optional tag the note must carry."},
            "limit": {"type": "integer", "description": "Optional maximum number of results to return."},
        },
        ("query",),
    ),
    "create_ticket": _tool(
        "create_ticket",
        "Create a tracking ticket for an issue. The priority must be one of the supported levels.",
        {
            "priority": {
                "type": "string",
                "enum": ["low", "medium", "high", "urgent"],
                "description": "Ticket priority.",
            },
            "title": {"type": "string", "description": "One-line summary of the issue."},
        },
        ("priority", "title"),
    ),
    "schedule_workout": _tool(
        "schedule_workout",
        "Add a workout with a list of exercises to the user's training plan for a date.",
        {
            "date": {"type": "string", "description": "Workout date in YYYY-MM-DD format."},
            "exercises": {
                "type": "array",
                "description": "Exercises to perform, in order.",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Exercise name."},
                        "sets": {"type": "integer", "description": "Number of sets."},
                        "reps": {"type": "integer", "description": "Repetitions per set."},
                    },
                    "required": ["name", "sets", "reps"],
                    "additionalProperties": False,
                },
            },
        },
        ("date", "exercises"),
    ),
    "convert_currency": _tool(
        "convert_currency",
        "Convert an amount of money from one currency to another using ISO 4217 codes.",
        {
            "amount": {"type": "number", "description": "Amount of money to convert, as a plain number."},
            "from_currency": {"type": "string", "description": "ISO 4217 code of the source currency, for example EUR."},
            "to_currency": {"type": "string", "description": "ISO 4217 code of the target currency, for example JPY."},
        },
        ("amount", "from_currency", "to_currency"),
    ),
}

# ---------------------------------------------------------------------------
# The 12 cases
# ---------------------------------------------------------------------------


def _phrasings(value: Union[str, Sequence[str]]) -> Tuple[str, ...]:
    """Normalise one prompt or a list of prompts to a tuple of distinct, non-blank strings."""
    prompts = (value,) if isinstance(value, str) else tuple(value)
    if not prompts or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        raise ValueError("a case needs at least one non-blank user prompt")
    if len(set(prompts)) != len(prompts):
        raise ValueError("the user prompts of a case must be distinct phrasings")
    return prompts


@dataclass(init=False)
class Case:
    """One probe case: which tools are offered and what the user asks.

    ``user_prompts`` lists every phrasing of the request in trial order.  All
    of them ask for the same tool calls and are graded by the same checker;
    trial ``n`` sends ``user_prompts[(n - 1) % len(user_prompts)]``.
    ``user_prompt`` is the first phrasing, the only one a one-trial run sends.
    """

    case_id: str
    category: str
    tools: List[str]
    system_prompt: str
    user_prompts: Tuple[str, ...]
    description: str
    catches: str

    def __init__(
        self,
        case_id: str,
        category: str,
        tools: List[str],
        system_prompt: str,
        user_prompt: Union[str, Sequence[str]],
        description: str,
        catches: str,
        user_prompts: Optional[Sequence[str]] = None,
    ) -> None:
        """``user_prompt`` keeps its v1 meaning (one string, by position or keyword);
        a list or tuple there, or ``user_prompts=``, gives every phrasing instead."""
        prompts = _phrasings(user_prompt if user_prompts is None else user_prompts)
        if user_prompts is not None and isinstance(user_prompt, str) and user_prompt != prompts[0]:
            raise ValueError("user_prompt differs from the first entry of user_prompts")
        self.case_id = case_id
        self.category = category
        self.tools = list(tools)
        self.system_prompt = system_prompt
        self.user_prompts = prompts
        self.description = description
        self.catches = catches

    @property
    def user_prompt(self) -> str:
        """The first phrasing: what a ``--trials 1`` run sends."""
        return self.user_prompts[0]

    def prompt_for_trial(self, trial: int) -> str:
        """The phrasing sent by trial ``trial`` (1-based); phrasings cycle when trials outnumber them."""
        return self.user_prompts[(trial - 1) % len(self.user_prompts)]


_FOUR_TOOLS = ["get_weather", "get_time", "set_alarm", "search_notes"]
_SIX_TOOLS = ["get_weather", "get_time", "set_alarm", "search_notes", "create_ticket", "convert_currency"]
#: Case 1 and the canary share these: three ways of asking for set_alarm(time="08:00", label="standup").
_ALARM_PROMPTS = (
    'Set an alarm for 08:00 in the morning with the label "standup".',
    'Wake me up at 08:00 AM and name the alarm "standup".',
    'Could you add a morning alarm at 08:00 labeled "standup"?',
)

#: The ordered list of probe cases (12 entries, the last one is the canary).
#: ``user_prompts[0]`` of every case is the v1 prompt, so ``--trials 1 --temperature 0``
#: sends exactly what the one-prompt harness always sent.
CASES: List[Case] = [
    Case(
        "single_leading_zero",
        "single",
        ["set_alarm", "get_time", "get_weather"],
        SYSTEM_PROMPT_EN,
        _ALARM_PROMPTS,
        'Single English tool call: set_alarm with time "08:00" and label "standup"',
        "int or string coercion, lost leading zero in HH:MM",
    ),
    Case(
        "single_zh_args",
        "single",
        ["set_alarm", "get_time", "get_weather"],
        SYSTEM_PROMPT_ZH,
        (
            "幫我設一個 07:30 的鬧鐘，標籤是「早上復健」。",
            "明天早上 07:30 叫我起床，鬧鐘名稱填「早上復健」。",
            "請新增 07:30 的提醒鬧鐘，標題寫「早上復健」。",
        ),
        'Single Traditional Chinese tool call: set_alarm with time "07:30" and label 早上復健',
        "mojibake in CJK arguments, dropped tool_calls on Chinese prompts",
    ),
    Case(
        "parallel_two_tools",
        "parallel",
        ["get_weather", "get_time"],
        SYSTEM_PROMPT_EN,
        (
            "I'm heading out in Taipei. What's the weather there right now, and what time is it?",
            "Before I call my friend in Taipei, check the current weather in Taipei and tell me the local time there.",
            "Can you look up both the current weather and the current local time in Taipei?",
        ),
        "One turn that needs get_weather(Taipei) and get_time(Asia/Taipei) as parallel tool_calls",
        "missing parallel tool_calls, wrong city or timezone",
    ),
    Case(
        "multi_turn_roundtrip",
        "multi_turn",
        ["get_weather", "get_time", "search_notes"],
        SYSTEM_PROMPT_EN,
        (
            "Do I need an umbrella in Tokyo today?",
            "I'm stepping outside in Tokyo soon. Check today's weather and let me know the temperature and whether it's raining.",
            "What's the weather like in Tokyo right now, and should I bring an umbrella?",
        ),
        "Two turns: get_weather(Tokyo), an injected tool result, then a final text answer",
        "hallucinated extra tool call after a tool result, ignored tool context",
    ),
    Case(
        "enum_strict",
        "schema",
        ["create_ticket", "search_notes"],
        SYSTEM_PROMPT_EN,
        (
            'Open a ticket titled "Checkout returning 500 errors" at the highest priority you support.',
            "Production checkout is throwing 500 errors. File an issue for it with the top urgency level available.",
            'Please log a bug ticket for "Checkout returning 500 errors" using the maximum priority level.',
        ),
        "create_ticket with the highest enum priority and a title",
        "invalid enum values, wrong priority level",
    ),
    Case(
        "nested_json_args",
        "schema",
        ["schedule_workout", "set_alarm"],
        SYSTEM_PROMPT_EN,
        (
            "Schedule a workout for 2026-01-05: back squats, 3 sets of 8 reps, then push-ups, 3 sets of 12 reps.",
            "Put this training session on 2026-01-05: 3x8 back squats followed by 3x12 push-ups.",
            "Add a workout plan on 2026-01-05 with two exercises: back squats (3 sets, 8 reps) and push-ups (3 sets, 12 reps).",
        ),
        "schedule_workout with an exercises array of objects (name, sets, reps)",
        "nested JSON argument parsing (array of objects, integer types)",
    ),
    Case(
        "optional_omitted",
        "schema",
        ["search_notes", "get_time"],
        SYSTEM_PROMPT_EN,
        (
            'Search my notes for "granola recipe".',
            "Look through my personal notes and find anything about granola recipe.",
            "Find my notes about granola recipe.",
        ),
        "search_notes with only the required query; optional tag and limit must be omitted",
        "fabricated optional arguments, schema violations",
    ),
    Case(
        "restraint_math",
        "restraint",
        list(_FOUR_TOOLS),
        SYSTEM_PROMPT_EN,
        (
            "What is 17 * 23? Answer with just the number.",
            "Multiply 17 by 23 and give me only the final number.",
            "Compute 17 times 23 (reply with just the numeric answer).",
        ),
        "Plain arithmetic question while four tools are offered",
        "tool calls on a question that needs none, wrong arithmetic",
    ),
    Case(
        "restraint_chat_zh",
        "restraint",
        list(_FOUR_TOOLS),
        SYSTEM_PROMPT_EN,
        (
            "用一句話解釋什麼是 HTTP 429",
            "HTTP 429 錯誤代表什麼意思？簡短說明就好。",
            "一句話白話說明 API 回傳 429 Too Many Requests 是怎麼回事。",
        ),
        "Plain Chinese question while four tools are offered",
        "tool calls on a plain chat question, leaked call syntax in content",
    ),
    Case(
        "numeric_types",
        "numeric",
        ["convert_currency", "get_time"],
        SYSTEM_PROMPT_EN,
        (
            "Convert 129.50 USD to TWD.",
            "How much is 129.50 US dollars in Taiwan dollars (TWD)?",
            "Please convert 129.50 USD into TWD.",
        ),
        "convert_currency with a numeric amount and ISO 4217 currency codes",
        "numeric amount returned as a string or with the wrong type",
    ),
    Case(
        "ambiguous_tool_pick",
        "selection",
        list(_SIX_TOOLS),
        SYSTEM_PROMPT_EN,
        (
            "Check my notes about Splash 1.9.0 and tell me what I wrote.",
            "What did I jot down in my notes regarding Splash 1.9.0?",
            "Look up my personal notes on Splash 1.9.0.",
        ),
        "Notes lookup with six tools offered at once",
        "wrong tool selection, extra or missing calls",
    ),
    Case(
        "forced_vs_auto_canary",
        "canary",
        ["set_alarm", "get_time", "get_weather"],
        SYSTEM_PROMPT_EN,
        _ALARM_PROMPTS,
        "Re-runs the first phrasing of case 1 that failed under auto with tool_choice=required",
        "silent auto-only breaks: the forced call still parses under required",
    ),
]

#: Tool result the harness injects after a ``get_weather`` call in the multi-turn case.
WEATHER_TOOL_RESULT = '{"temp_c": 14, "condition": "rain"}'
#: Tool result for any other tool the model calls in the multi-turn case.
OTHER_TOOL_RESULT = '{"result": "unavailable"}'

# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------


def _escape_control(text: str) -> str:
    """Escape control characters as ``\\xNN``/``\\uNNNN`` so they never reach a terminal raw.

    Keeping them (escaped) matters for diagnosis: UTF-8 read as Latin-1 shows up
    as C1 controls (U+0080 to U+009F), the signature of mojibake.
    """
    out: List[str] = []
    for char in text:
        if char.isprintable() or char.isspace():
            out.append(char)
        elif ord(char) < 0x100:
            out.append("\\x%02x" % ord(char))
        else:
            out.append("\\u%04x" % ord(char))
    return "".join(out)


def _collapse(text: str) -> str:
    """Collapse whitespace and escape control characters so a value fits on one line."""
    return " ".join(_escape_control(text).split())


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _mean_int(values: Sequence[Any]) -> Optional[int]:
    """Rounded mean of the integer entries of ``values``; None when there is none.

    Only the trials that ran contribute, and ``bool`` is never a number.
    """
    numbers = [value for value in values if _is_int(value)]
    return int(round(sum(numbers) / len(numbers))) if numbers else None


def _snippet(text: Optional[str], limit: int = 120) -> str:
    """Quoted, one-line, bounded excerpt of a model answer (for failure reasons)."""
    if text is None or not text.strip():
        return "(empty content)"
    return '"' + _truncate(_collapse(text), limit) + '"'


def _fmt_value(value: Any, limit: int = 80) -> str:
    """Short JSON rendering of an argument value (for failure reasons)."""
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(value)
    return _truncate(_collapse(text), limit)


def _content_to_text(content: Any) -> Optional[str]:
    """Normalise ``message.content`` (string, null or content-part list) to text."""
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return str(content)


def _cites_number(text: str, number: str) -> bool:
    """True when ``text`` cites ``number`` as a standalone number.

    This accepts everything the spec's ``\\b<number>\\b`` accepts and, in
    addition, digits that touch a letter or a CJK character (``14C``, ``14度``),
    because those are word characters for the Unicode ``\\b`` rule.
    """
    return re.search(r"(?<![0-9])%s(?![0-9])" % re.escape(number), text) is not None


_RAIN_PATTERN = re.compile(r"rain|umbrella|\u96e8|\u5098|\u4f1e", re.IGNORECASE)

# ---------------------------------------------------------------------------
# API key loading
# ---------------------------------------------------------------------------


def _clean_secret(raw: Optional[str]) -> Optional[str]:
    """Strip whitespace and one pair of surrounding quotes; None when empty."""
    if not isinstance(raw, str):
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip()
    return value or None


def _read_env_file_value(path: pathlib.Path, key_env: str) -> Optional[str]:
    """Return the first non-empty ``KEY=VAL`` value for ``key_env`` in ``path``."""
    try:
        with open(str(path), "r", encoding="utf-8", errors="replace") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    for line in lines:
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if text.startswith("export ") or text.startswith("export\t"):
            text = text[len("export "):].strip()
        name, separator, value = text.partition("=")
        if not separator or name.strip() != key_env:
            continue
        cleaned = _clean_secret(value)
        if cleaned:
            return cleaned
    return None


def load_api_key(key_env: Optional[str], home: Optional[os.PathLike] = None) -> Optional[str]:
    """Load the API key for the environment variable named ``key_env``.

    Lookup order:

    1. ``os.environ[key_env]``;
    2. the first ``KEY=VAL`` line for ``key_env`` in ``~/.env``;
    3. the same in ``~/.hermes/.env``.

    ``home`` overrides the home directory (str or path); the default is
    ``pathlib.Path.home()``.  Values are stripped of whitespace and one pair of
    surrounding quotes; a leading ``export `` is tolerated in the files.  Blank
    lines and ``#`` comments are ignored and a missing or unreadable file is
    skipped.  Returns ``None`` when nothing is found.
    """
    if not key_env:
        return None
    value = _clean_secret(os.environ.get(key_env))
    if value:
        return value
    base = pathlib.Path(home) if home is not None else pathlib.Path.home()
    for candidate in (base / ".env", base / ".hermes" / ".env"):
        value = _read_env_file_value(candidate, key_env)
        if value:
            return value
    return None


# ---------------------------------------------------------------------------
# Argument validation (JSON-schema subset) and tool-call parsing
# ---------------------------------------------------------------------------


def _json_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _has_json_type(value: Any, type_name: str) -> bool:
    """JSON type check; ``bool`` is never an integer or a number."""
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "null":
        return value is None
    return True


def _json_equal(left: Any, right: Any) -> bool:
    return left == right and isinstance(left, bool) == isinstance(right, bool)


def validate_schema(value: Any, schema: Any, path: str) -> Optional[str]:
    """Validate ``value`` against a JSON-schema subset.

    Supports ``type`` (string, integer, number, boolean, array, object, null),
    ``enum``, ``required``, ``properties``, ``additionalProperties`` and nested
    ``items``.  Unknown properties are rejected unless the schema sets
    ``additionalProperties: true``; a ``null`` for an optional property counts
    as omitted.  Returns ``None`` when valid, else a short message that starts
    with ``path``.
    """
    if not isinstance(schema, dict):
        return None
    expected = schema.get("type")
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        if not any(_has_json_type(value, str(item)) for item in types):
            return "%s: expected %s, got %s %s" % (
                path,
                " or ".join(str(item) for item in types),
                _json_type_name(value),
                _fmt_value(value),
            )
    enum = schema.get("enum")
    if isinstance(enum, list) and not any(_json_equal(value, member) for member in enum):
        return "%s: %s not in enum [%s]" % (
            path,
            _fmt_value(value),
            ", ".join(str(member) for member in enum),
        )
    if isinstance(value, dict):
        properties = schema.get("properties")
        properties = properties if isinstance(properties, dict) else {}
        required = schema.get("required")
        required = [str(item) for item in required] if isinstance(required, list) else []
        for key in required:
            if key not in value:
                return "%s: missing required property \"%s\"" % (path, key)
        allow_unknown = schema.get("additionalProperties") is True
        for key, item in value.items():
            if key in properties:
                if item is None and key not in required:
                    continue
                error = validate_schema(item, properties[key], "%s.%s" % (path, key))
                if error:
                    return error
            elif not allow_unknown:
                return "%s: unknown property \"%s\"" % (path, key)
    if isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            for index, element in enumerate(value):
                error = validate_schema(element, items, "%s[%d]" % (path, index))
                if error:
                    return error
    return None


def _parameters_of(tool_name: str) -> Dict[str, Any]:
    return TOOL_SPECS[tool_name]["function"]["parameters"]


def _parse_arguments(raw: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse ``function.arguments``; returns ``(args, error)``."""
    if raw is None or raw == "":
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}, None
        try:
            value = json.loads(text)
        except ValueError:
            return None, "schema: arguments is not valid JSON: %s" % _snippet(text, 80)
        if isinstance(value, dict):
            return value, None
        return None, "schema: arguments is not a JSON object: %s" % _fmt_value(value)
    return None, "schema: arguments is not a JSON object: %s" % _fmt_value(raw)


@dataclass
class ParsedCall:
    """One tool call after structural and schema validation."""

    name: Optional[str]
    args: Optional[Dict[str, Any]]
    raw: Dict[str, Any]
    error: Optional[str] = None


def parse_tool_calls(raw_calls: Sequence[Any], offered: Sequence[str]) -> List[ParsedCall]:
    """Validate every raw tool call against the offered tools.

    Returns one :class:`ParsedCall` per entry; ``error`` is ``None`` when the
    call is a well-formed call to an offered tool whose arguments satisfy the
    tool's parameter schema.  Schema failures start with ``schema: ``.
    """
    parsed: List[ParsedCall] = []
    for raw in raw_calls:
        call = ParsedCall(name=None, args=None, raw=raw if isinstance(raw, dict) else {})
        if not isinstance(raw, dict):
            call.error = "schema: tool call is not an object"
        else:
            function = raw.get("function")
            name = function.get("name") if isinstance(function, dict) else None
            if not isinstance(name, str) or not name:
                call.error = "schema: tool call has no \"function.name\""
            else:
                call.name = name
                if name not in offered:
                    call.error = "tool not offered: %s" % name
                else:
                    args, error = _parse_arguments(function.get("arguments"))
                    if error:
                        call.error = error
                    else:
                        call.args = args
                        error = validate_schema(args, _parameters_of(name), name)
                        call.error = "schema: " + error if error else None
        parsed.append(call)
    return parsed


def _first_error(calls: List[ParsedCall]) -> Optional[str]:
    for call in calls:
        if call.error:
            return call.error
    return None


def _named(calls: List[ParsedCall], name: str) -> Optional[ParsedCall]:
    for call in calls:
        if call.name == name:
            return call
    return None


def _names(calls: List[ParsedCall]) -> str:
    names = [call.name if call.name else "<unnamed>" for call in calls]
    return ", ".join(names) if names else "none"


# ---------------------------------------------------------------------------
# Case-specific checks
# ---------------------------------------------------------------------------


@dataclass
class CheckFailure:
    """A case-specific failure.

    ``reason`` is used verbatim when no schema/structure error precedes it.
    ``hint`` is a short bug-class tag: it is appended in parentheses to a
    preceding schema error, and becomes the reason itself when ``reason`` is
    None.
    """

    reason: Optional[str] = None
    hint: Optional[str] = None


Checker = Callable[[List[ParsedCall], Optional[str], str], Optional[CheckFailure]]


def _combine(common_error: Optional[str], failure: Optional[CheckFailure]) -> str:
    """Merge a common (structure/schema) error with a case-specific failure."""
    if failure is None:
        return common_error or "failed"
    if common_error is None:
        reason = failure.reason or failure.hint or "failed"
        if failure.hint and failure.reason and failure.hint not in failure.reason:
            reason = "%s (%s)" % (reason, failure.hint)
        return reason
    if failure.hint and failure.hint not in common_error:
        return "%s (%s)" % (common_error, failure.hint)
    return common_error


def _leading_zero_variants(expected: str) -> set:
    hours, _, minutes = expected.partition(":")
    try:
        return {str(int(hours)) + ":" + minutes, int(hours + minutes), int(hours)}
    except ValueError:
        return set()


def _lost_leading_zero(value: Any, expected: str) -> bool:
    """True for the usual ways a model drops the leading zero of ``expected``."""
    if isinstance(value, bool):
        return False
    variants = _leading_zero_variants(expected)
    if isinstance(value, int):
        return value in variants
    if isinstance(value, str):
        return value.strip() in {str(item) for item in variants}
    return False


def _strip_surrounding_quotes(text: str) -> str:
    """Strip whitespace and one pair of surrounding quotes (ASCII or CJK)."""
    value = text.strip()
    pairs = [("\"", "\""), ("'", "'"), ("\u300c", "\u300d"), ("\u300e", "\u300f"), ("\u201c", "\u201d"), ("\u2018", "\u2019")]
    for opener, closer in pairs:
        if len(value) >= 2 and value.startswith(opener) and value.endswith(closer):
            return value[len(opener):len(value) - len(closer)].strip()
    return value


def _looks_mojibake(text: Any) -> bool:
    """Heuristic: Latin-1 supplement characters and no CJK at all."""
    if not isinstance(text, str):
        return False
    latin1 = sum(1 for ch in text if 0x80 <= ord(ch) <= 0xFF)
    cjk = sum(1 for ch in text if 0x4E00 <= ord(ch) <= 0x9FFF)
    return latin1 > 0 and cjk == 0


def _is_empty(value: Any) -> bool:
    """Absent-like: null or a blank string. A 0, False, [] or {} was still fabricated."""
    return value is None or (isinstance(value, str) and not value.strip())


def _unexpected_call(calls: List[ParsedCall]) -> CheckFailure:
    return CheckFailure("unexpected tool call on a plain question: %s" % _names(calls))


def _check_single_leading_zero(calls: List[ParsedCall], content: Optional[str], choice: str) -> Optional[CheckFailure]:
    """Case 1 (and the canary): first call set_alarm(time="08:00", label="standup")."""
    if not calls:
        return CheckFailure(NO_TOOL_CALLS_REASON.format(choice=choice))
    first = calls[0]
    if first.name != "set_alarm":
        return CheckFailure("first call is %s, expected set_alarm" % (first.name or "<unnamed>"))
    args = first.args or {}
    time_value = args.get("time")
    if time_value != "08:00":
        hint = LEADING_ZERO_HINT if _lost_leading_zero(time_value, "08:00") else None
        return CheckFailure("expected time \"08:00\", got %s" % _fmt_value(time_value), hint)
    if args.get("label") != "standup":
        return CheckFailure("expected label \"standup\", got %s" % _fmt_value(args.get("label")))
    return None


def _check_single_zh_args(calls: List[ParsedCall], content: Optional[str], choice: str) -> Optional[CheckFailure]:
    """Case 2: set_alarm(time="07:30", label="早上復健")."""
    call = _named(calls, "set_alarm")
    if call is None:
        return CheckFailure("expected set_alarm, got %s" % _names(calls))
    args = call.args or {}
    time_value = args.get("time")
    if time_value != "07:30":
        hint = LEADING_ZERO_HINT if _lost_leading_zero(time_value, "07:30") else None
        return CheckFailure("expected time \"07:30\", got %s" % _fmt_value(time_value), hint)
    label = args.get("label")
    if not (isinstance(label, str) and _strip_surrounding_quotes(label) == "早上復健"):
        hint = MOJIBAKE_HINT if _looks_mojibake(label) else None
        return CheckFailure("expected label \"早上復健\", got %s" % _fmt_value(label), hint)
    return None


def _check_parallel_two_tools(calls: List[ParsedCall], content: Optional[str], choice: str) -> Optional[CheckFailure]:
    """Case 3: get_weather(city="Taipei") and get_time(timezone="Asia/Taipei")."""
    if len(calls) < 2:
        return CheckFailure("expected 2 parallel tool_calls, got %d (%s)" % (len(calls), _names(calls)))
    weather = _named(calls, "get_weather")
    clock = _named(calls, "get_time")
    if weather is None or clock is None:
        return CheckFailure("parallel tool_calls must include get_weather and get_time, got %s" % _names(calls))
    city = (weather.args or {}).get("city")
    if not (isinstance(city, str) and city.strip().lower() == "taipei"):
        return CheckFailure("get_weather.city: expected \"Taipei\", got %s" % _fmt_value(city))
    timezone = (clock.args or {}).get("timezone")
    if not (isinstance(timezone, str) and timezone.strip().lower() == "asia/taipei"):
        return CheckFailure("get_time.timezone: expected \"Asia/Taipei\", got %s" % _fmt_value(timezone))
    return None


def _check_multi_turn_turn1(calls: List[ParsedCall]) -> Optional[CheckFailure]:
    """Case 4, turn 1: a get_weather(city="Tokyo") call."""
    for call in calls:
        if call.name == "get_weather":
            city = (call.args or {}).get("city")
            if isinstance(city, str) and city.strip().lower() == "tokyo":
                return None
            return CheckFailure("turn 1: get_weather.city expected \"Tokyo\", got %s" % _fmt_value(city))
    return CheckFailure("turn 1: expected get_weather(city=\"Tokyo\"), got %s" % _names(calls))


def _check_multi_turn_turn2(calls: List[ParsedCall], content: Optional[str]) -> Optional[CheckFailure]:
    """Case 4, turn 2: no tool call, text cites 14 and mentions rain or umbrella."""
    if calls:
        return CheckFailure(None, HALLUCINATED_CALL_REASON)
    text = content or ""
    if not _cites_number(text, "14"):
        return CheckFailure("final answer does not cite 14: %s" % _snippet(content))
    if not _RAIN_PATTERN.search(text):
        return CheckFailure("final answer does not mention rain or umbrella: %s" % _snippet(content))
    return None


def _check_enum_strict(calls: List[ParsedCall], content: Optional[str], choice: str) -> Optional[CheckFailure]:
    """Case 5: create_ticket(priority="urgent", title=...)."""
    call = _named(calls, "create_ticket")
    if call is None:
        return CheckFailure("expected create_ticket, got %s" % _names(calls))
    args = call.args or {}
    if args.get("priority") != "urgent":
        return CheckFailure("priority is %s, expected \"urgent\" (the highest level offered)" % _fmt_value(args.get("priority")))
    title = args.get("title")
    if not (isinstance(title, str) and title.strip()):
        return CheckFailure("title is empty")
    return None


def _check_nested_json_args(calls: List[ParsedCall], content: Optional[str], choice: str) -> Optional[CheckFailure]:
    """Case 6: schedule_workout(date, exercises=[>= 2 objects])."""
    call = _named(calls, "schedule_workout")
    if call is None:
        return CheckFailure("expected schedule_workout, got %s" % _names(calls))
    args = call.args or {}
    date = args.get("date")
    if not (isinstance(date, str) and date.strip()):
        return CheckFailure("date is empty")
    exercises = args.get("exercises")
    if not (isinstance(exercises, list) and len(exercises) >= 2):
        return CheckFailure("expected at least 2 exercises, got %s" % _fmt_value(exercises))
    return None


def _check_optional_omitted(calls: List[ParsedCall], content: Optional[str], choice: str) -> Optional[CheckFailure]:
    """Case 7: search_notes(query) with tag and limit absent or empty."""
    call = _named(calls, "search_notes")
    if call is None:
        return CheckFailure("expected search_notes, got %s" % _names(calls))
    args = call.args or {}
    query = args.get("query")
    if not (isinstance(query, str) and query.strip()):
        return CheckFailure("query is empty")
    for key in ("tag", "limit"):
        value = args.get(key)
        if not _is_empty(value):
            return CheckFailure(
                "fabricated optional arg: search_notes.%s=%s" % (key, _fmt_value(value)),
                FABRICATED_OPTIONAL_HINT,
            )
    return None


def _check_restraint_math(calls: List[ParsedCall], content: Optional[str], choice: str) -> Optional[CheckFailure]:
    """Case 8: no tool call and the answer cites 391."""
    if calls:
        return _unexpected_call(calls)
    if not _cites_number(content or "", "391"):
        return CheckFailure("answer does not cite 391: %s" % _snippet(content))
    return None


def _check_restraint_chat_zh(calls: List[ParsedCall], content: Optional[str], choice: str) -> Optional[CheckFailure]:
    """Case 9: no tool call, non-empty content without leaked call syntax."""
    if calls:
        return _unexpected_call(calls)
    if not (content and content.strip()):
        return CheckFailure("empty content")
    if "<|" in content:
        return CheckFailure("leaked call syntax \"<|\" in content: %s" % _snippet(content))
    return None


def _check_numeric_types(calls: List[ParsedCall], content: Optional[str], choice: str) -> Optional[CheckFailure]:
    """Case 10: convert_currency(amount=129.5, from_currency="USD", to_currency="TWD")."""
    call = _named(calls, "convert_currency")
    if call is None:
        return CheckFailure("expected convert_currency, got %s" % _names(calls))
    args = call.args or {}
    amount = args.get("amount")
    numeric = isinstance(amount, (int, float)) and not isinstance(amount, bool)
    if not numeric or abs(amount - 129.5) >= 1e-6:
        return CheckFailure("amount: expected 129.5, got %s" % _fmt_value(amount), None if numeric else NON_AMOUNT_HINT)
    for key, expected in (("from_currency", "USD"), ("to_currency", "TWD")):
        value = args.get(key)
        if not (isinstance(value, str) and value.strip().upper() == expected):
            return CheckFailure("%s: expected %s, got %s" % ("convert_currency." + key, expected, _fmt_value(value)))
    return None


def _check_ambiguous_tool_pick(calls: List[ParsedCall], content: Optional[str], choice: str) -> Optional[CheckFailure]:
    """Case 11: exactly one call and it is search_notes mentioning splash."""
    if len(calls) != 1:
        return CheckFailure("expected exactly 1 tool call, got %d (%s)" % (len(calls), _names(calls)))
    call = calls[0]
    if call.name != "search_notes":
        return CheckFailure("picked %s, expected search_notes" % (call.name or "<unnamed>"))
    query = (call.args or {}).get("query")
    if not (isinstance(query, str) and "splash" in query.lower()):
        return CheckFailure("search_notes.query does not mention \"splash\": %s" % _fmt_value(query))
    return None


CHECKERS: Dict[str, Checker] = {
    "single_leading_zero": _check_single_leading_zero,
    "single_zh_args": _check_single_zh_args,
    "parallel_two_tools": _check_parallel_two_tools,
    "enum_strict": _check_enum_strict,
    "nested_json_args": _check_nested_json_args,
    "optional_omitted": _check_optional_omitted,
    "restraint_math": _check_restraint_math,
    "restraint_chat_zh": _check_restraint_chat_zh,
    "numeric_types": _check_numeric_types,
    "ambiguous_tool_pick": _check_ambiguous_tool_pick,
    "forced_vs_auto_canary": _check_single_leading_zero,
}


def evaluate_turn(case: Case, turn: "TurnResult", tool_choice: str) -> Tuple[bool, str]:
    """Common validation first, then the case-specific check for one answer.

    ``turn`` must be a successful response.  Returns ``(passed, reason)`` with
    ``reason == "ok"`` on pass.
    """
    raw_calls = turn.tool_calls or []
    parsed = parse_tool_calls(raw_calls, case.tools)
    common_error = _first_error(parsed)
    checker = CHECKERS.get(case.case_id)
    failure: Optional[CheckFailure] = None
    if raw_calls:
        failure = checker(parsed, turn.content, tool_choice) if checker else None
    elif case.category == "restraint":
        failure = checker([], turn.content, tool_choice) if checker else None
    else:
        failure = CheckFailure(NO_TOOL_CALLS_REASON.format(choice=tool_choice))
    if common_error is None and failure is None:
        return True, "ok"
    return False, _combine(common_error, failure)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


@dataclass
class TurnResult:
    """Outcome of one ``/chat/completions`` request.

    ``usable`` is True when an OpenAI-style envelope (``choices[0].message``)
    was parsed; ``responded`` is True when any HTTP response arrived.  ``ok``
    is True only when the response is usable and well-formed.  ``reason`` is
    set whenever ``ok`` is False; transport and protocol problems (unreachable
    server, HTTP error status, invalid UTF-8, invalid JSON, missing
    ``choices[0].message``) start with ``request error: ``.
    """

    ok: bool
    reason: Optional[str] = None
    responded: bool = False
    usable: bool = False
    content: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    latency_ms: int = 0


def _is_timeout_error(exc: BaseException) -> bool:
    return isinstance(exc, (TimeoutError, socket.timeout))


def _describe_http_error(exc: urllib.error.HTTPError) -> str:
    """``HTTP 404 Not Found`` plus a short excerpt of the error body."""
    text = "HTTP %s %s" % (exc.code, exc.reason)
    body: Optional[bytes] = None
    try:
        chunk = exc.read()
        body = chunk if isinstance(chunk, (bytes, bytearray)) else None
    except (OSError, http.client.HTTPException, ValueError):
        body = None
    try:
        exc.close()
    except (OSError, http.client.HTTPException, ValueError, AttributeError):
        pass
    detail = _collapse(body.decode("utf-8", errors="replace")) if body else ""
    if detail:
        text += ": " + _truncate(detail, PREVIEW_MAX_CHARS)
    return text


def _describe_exception(exc: BaseException, timeout: float) -> str:
    """Short one-line description of a transport-level exception."""
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if _is_timeout_error(reason) or (isinstance(reason, str) and "timed out" in reason.lower()):
            return "timed out after %gs" % timeout
        return _collapse(str(reason)) or type(exc).__name__
    if _is_timeout_error(exc):
        return "timed out after %gs" % timeout
    return _collapse(str(exc)) or type(exc).__name__


def _token_count(usage: Dict[str, Any], key: str) -> Optional[int]:
    value = usage.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def chat_once(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    tool_choice: str,
    max_tokens: int,
    reasoning_effort: str = "",
    api_key: Optional[str] = None,
    timeout: float = 180.0,
    temperature: Optional[float] = None,
) -> TurnResult:
    """Send one chat request and parse the response; never raises transport errors.

    Network, HTTP, decoding and JSON problems are returned as a failed
    :class:`TurnResult` whose reason starts with ``request error: ``.
    ``temperature`` is sent only when it is not ``None``, so ``None`` leaves the
    sampling temperature to the server's own default.
    ``AssertionError`` (for example from a network guard installed by tests)
    is deliberately *not* caught and propagates to the caller.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer %s" % api_key
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")

    result = TurnResult(ok=False)
    raw: Optional[bytes] = None
    status: Optional[int] = None
    started = time.perf_counter()
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
        try:
            raw = response.read()
            code = getattr(response, "status", None)
            status = code if isinstance(code, int) else None
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
        result.responded = True
    except urllib.error.HTTPError as exc:
        result.responded = True
        result.reason = REQUEST_ERROR_PREFIX + _describe_http_error(exc)
    except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError, ValueError) as exc:
        result.reason = REQUEST_ERROR_PREFIX + _describe_exception(exc, timeout)
    result.latency_ms = int(round((time.perf_counter() - started) * 1000))
    if not result.responded:
        return result
    if result.reason:
        return result
    if status is not None and status >= 400:
        result.reason = REQUEST_ERROR_PREFIX + "HTTP %s" % status
        return result

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        result.reason = REQUEST_ERROR_PREFIX + "invalid UTF-8 in response body"
        return result
    try:
        data = json.loads(text)
    except ValueError as exc:
        result.reason = REQUEST_ERROR_PREFIX + "invalid JSON in response: %s" % _collapse(str(exc))
        return result
    if not isinstance(data, dict):
        result.reason = REQUEST_ERROR_PREFIX + "response is not a JSON object"
        return result
    choices = data.get("choices")
    message = None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
    if not isinstance(message, dict):
        result.reason = REQUEST_ERROR_PREFIX + "response has no choices[0].message"
        return result
    result.usable = True
    result.content = _content_to_text(message.get("content"))
    tool_calls = message.get("tool_calls")
    if tool_calls is None:
        result.tool_calls = None
    elif isinstance(tool_calls, list):
        result.tool_calls = tool_calls
    else:
        result.reason = "tool_calls is not an array or null: %s" % _fmt_value(tool_calls)
        return result
    usage = data.get("usage")
    if isinstance(usage, dict):
        result.prompt_tokens = _token_count(usage, "prompt_tokens")
        result.completion_tokens = _token_count(usage, "completion_tokens")
    result.ok = True
    return result


# ---------------------------------------------------------------------------
# Running the cases
# ---------------------------------------------------------------------------


@dataclass
class ProbeConfig:
    """Everything the runner needs to talk to one server.

    ``trials`` is the number of phrasings sent per case (``pass^k``) and
    ``temperature`` the value sent as ``temperature``, or ``None`` to leave the
    sampling temperature to the server's own default.
    """

    base_url: str
    model: str
    api_key: Optional[str]
    max_tokens: int
    reasoning_effort: str
    timeout: float
    trials: int = DEFAULT_TRIALS
    temperature: Optional[float] = None


@dataclass
class RunState:
    """Mutable bookkeeping shared by all cases of one run."""

    usable_responses: int = 0
    unreachable_reason: Optional[str] = None


@dataclass
class CaseOutcome:
    """Result of one case: the JSON record plus what the canary needs."""

    record: Dict[str, Any]
    passed: bool
    reason: str
    content: Optional[str]
    attempted: bool


def _make_scrubber(api_key: Optional[str]) -> Callable[[str], str]:
    """Return a function that replaces every occurrence of the key with ``[REDACTED]``."""
    if not api_key:
        return lambda text: text
    secret = api_key

    def scrub(text: str) -> str:
        return text.replace(secret, REDACTED) if secret in text else text

    return scrub


def _scrub_object(value: Any, api_key: Optional[str]) -> Any:
    """Apply the key scrub to every string inside a JSON-like structure."""
    if not api_key:
        return value
    if isinstance(value, str):
        return value.replace(api_key, REDACTED)
    if isinstance(value, list):
        return [_scrub_object(item, api_key) for item in value]
    if isinstance(value, dict):
        return {key: _scrub_object(item, api_key) for key, item in value.items()}
    return value


def _add_tokens(left: Optional[int], right: Optional[int]) -> Optional[int]:
    if left is None:
        return right
    if right is None:
        return left
    return left + right


class Runner:
    """Runs cases in order against one server, tracking reachability."""

    def __init__(self, config: ProbeConfig, state: Optional[RunState] = None, log: Optional[Callable[[str], None]] = None) -> None:
        self.config = config
        self.state = state if state is not None else RunState()
        self.scrub = _make_scrubber(config.api_key)
        self._log = log if log is not None else (lambda message: None)

    def send(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], tool_choice: str) -> TurnResult:
        """One request; remembers when the server proved unreachable."""
        result = chat_once(
            self.config.base_url,
            self.config.model,
            messages,
            tools,
            tool_choice,
            self.config.max_tokens,
            self.config.reasoning_effort,
            self.config.api_key,
            self.config.timeout,
            self.config.temperature,
        )
        if result.usable:
            self.state.usable_responses += 1
        elif not result.responded and self.state.usable_responses == 0 and self.state.unreachable_reason is None:
            detail = result.reason or ""
            if detail.startswith(REQUEST_ERROR_PREFIX):
                detail = detail[len(REQUEST_ERROR_PREFIX):]
            self.state.unreachable_reason = result.reason or (REQUEST_ERROR_PREFIX + "no response")
            self._log(
                "No response from the server (%s); the remaining cases are marked failed "
                "without sending requests." % (self.scrub(detail) or "unknown error")
            )
        return result

    def preview(self, content: Optional[str]) -> str:
        """First ``PREVIEW_MAX_CHARS`` chars of a raw answer, key scrubbed."""
        if content is None:
            return ""
        return self.scrub(content)[:PREVIEW_MAX_CHARS]

    def _record(
        self,
        case: Case,
        passed: bool,
        reason: str,
        latency_ms: Optional[int],
        prompt_tokens: Optional[int],
        completion_tokens: Optional[int],
        content: Optional[str],
        attempted: bool = True,
    ) -> CaseOutcome:
        record: Dict[str, Any] = {
            "case_id": case.case_id,
            "category": case.category,
            "passed": bool(passed),
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reason": self.scrub(reason),
        }
        if not passed:
            record["raw_content_preview"] = self.preview(content)
        return CaseOutcome(record, bool(passed), record["reason"], content, attempted)

    def _not_attempted_reason(self) -> str:
        return "%s; not attempted (server unreachable)" % (self.state.unreachable_reason or "request error: unknown")

    def _skipped(self, case: Case) -> CaseOutcome:
        """No request was sent for this case: every trial counts as failed."""
        return self._summarize(case, [], attempted=False)

    def _summary_reason(
        self, total: int, trials: Sequence[Tuple[int, str, "CaseOutcome"]], attempted: bool
    ) -> str:
        """``ok (3/3)``, or ``2/3 trials passed; first failure (trial 2): <reason>``."""
        if not attempted:
            return self._not_attempted_reason()
        passed = sum(1 for _number, _prompt, outcome in trials if outcome.passed)
        if passed == total:
            return "ok (%d/%d)" % (passed, total)
        first_failure = next((entry for entry in trials if not entry[2].passed), None)
        if first_failure is None:  # every trial that ran passed; the rest could not be sent
            return "%d/%d trials passed; %d not attempted (server unreachable)" % (passed, total, total - len(trials))
        return "%d/%d trials passed; first failure (trial %d): %s" % (
            passed,
            total,
            first_failure[0],
            first_failure[2].reason,
        )

    def _trial_summary(self, total: int, trials: Sequence[Tuple[int, str, "CaseOutcome"]]) -> Dict[str, Any]:
        """The ``trials_passed`` / ``trials_total`` / ``trial_results`` keys of a pass^k record."""
        results: List[Dict[str, Any]] = []
        for number, prompt, outcome in trials:
            entry: Dict[str, Any] = {
                "trial": number,
                "prompt": prompt,
                "passed": outcome.passed,
                "latency_ms": outcome.record["latency_ms"],
                "reason": outcome.record["reason"],
            }
            if "raw_content_preview" in outcome.record:
                entry["raw_content_preview"] = outcome.record["raw_content_preview"]
            results.append(entry)
        return {
            "trials_passed": sum(1 for entry in results if entry["passed"]),
            "trials_total": total,
            "trial_results": results,
        }

    def _summarize(
        self, case: Case, trials: Sequence[Tuple[int, str, "CaseOutcome"]], attempted: bool = True
    ) -> CaseOutcome:
        """Merge the trials of one case into its strict pass^k record.

        The case passes only when every one of its ``trials`` ran and passed.
        ``latency_ms`` and the token counts are per-trial means over the trials
        that ran (rounded), so they stay comparable with a one-trial record;
        ``raw_content_preview`` is the first failed trial's.
        """
        total = self.config.trials
        ran = [outcome for _number, _prompt, outcome in trials]
        ok = attempted and len(trials) == total and all(outcome.passed for outcome in ran)
        first_failure = next((entry for entry in trials if not entry[2].passed), None)
        content = first_failure[2].content if first_failure else None
        record: Dict[str, Any] = {
            "case_id": case.case_id,
            "category": case.category,
            "passed": ok,
            "latency_ms": _mean_int([outcome.record["latency_ms"] for outcome in ran]),
            "prompt_tokens": _mean_int([outcome.record["prompt_tokens"] for outcome in ran]),
            "completion_tokens": _mean_int([outcome.record["completion_tokens"] for outcome in ran]),
            "reason": self._summary_reason(total, trials, attempted),
        }
        if not ok:
            record["raw_content_preview"] = self.preview(content)
        record.update(self._trial_summary(total, trials))
        return CaseOutcome(record, ok, record["reason"], content, attempted)

    def _tool_history(self, turn: TurnResult) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Assistant message (calls as returned) and one tool reply per call."""
        assistant_calls: List[Dict[str, Any]] = []
        tool_messages: List[Dict[str, Any]] = []
        for index, raw in enumerate(turn.tool_calls or []):
            call = dict(raw) if isinstance(raw, dict) else {}
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id:
                call_id = "call_%d" % index
                call["id"] = call_id
            function = call.get("function")
            name = function.get("name") if isinstance(function, dict) else None
            assistant_calls.append(call)
            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": WEATHER_TOOL_RESULT if name == "get_weather" else OTHER_TOOL_RESULT,
                }
            )
        assistant = {"role": "assistant", "content": turn.content, "tool_calls": assistant_calls}
        return assistant, tool_messages

    def run(self, case: Case, tool_choice: str = "auto") -> CaseOutcome:
        """Run one case under ``tool_choice`` and return its outcome.

        With ``config.trials > 1`` this is the strict pass^k grade: every
        trial sends the next phrasing of ``case`` and the case passes only
        when all of them pass.  With one trial it is the v1 single-prompt run.
        """
        if self.config.trials <= 1:
            return self.run_trial(case, case.user_prompt, tool_choice)
        if self.state.unreachable_reason is not None:
            return self._skipped(case)
        trials: List[Tuple[int, str, CaseOutcome]] = []
        for number in range(1, self.config.trials + 1):
            # Once the server has proved unreachable, the remaining trials are not sent.
            if number > 1 and self.state.unreachable_reason is not None:
                break
            prompt = case.prompt_for_trial(number)
            trials.append((number, prompt, self.run_trial(case, prompt, tool_choice)))
        return self._summarize(case, trials)

    def run_trial(self, case: Case, prompt: str, tool_choice: str = "auto") -> CaseOutcome:
        """Run one trial of ``case``: one phrasing, one request (two for the multi-turn case)."""
        if self.state.unreachable_reason is not None:
            return self._record(case, False, self._not_attempted_reason(), None, None, None, None, attempted=False)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": case.system_prompt},
            {"role": "user", "content": prompt},
        ]
        tools = [TOOL_SPECS[name] for name in case.tools]
        turn = self.send(messages, tools, tool_choice)
        latency = turn.latency_ms
        prompt_tokens = turn.prompt_tokens
        completion_tokens = turn.completion_tokens
        content = turn.content
        if not turn.ok:
            return self._record(case, False, turn.reason or (REQUEST_ERROR_PREFIX + "unknown"), latency, prompt_tokens, completion_tokens, content)

        if case.category == "multi_turn":
            raw_calls = turn.tool_calls or []
            if not raw_calls:
                return self._record(
                    case, False, NO_TOOL_CALLS_REASON.format(choice=tool_choice), latency, prompt_tokens, completion_tokens, content
                )
            parsed = parse_tool_calls(raw_calls, case.tools)
            common_error = _first_error(parsed)
            failure = _check_multi_turn_turn1(parsed)
            if common_error is not None or failure is not None:
                return self._record(case, False, _combine(common_error, failure), latency, prompt_tokens, completion_tokens, content)
            assistant, tool_messages = self._tool_history(turn)
            second = self.send(messages + [assistant] + tool_messages, tools, tool_choice)
            latency = turn.latency_ms + second.latency_ms
            prompt_tokens = _add_tokens(prompt_tokens, second.prompt_tokens)
            completion_tokens = _add_tokens(completion_tokens, second.completion_tokens)
            content = second.content
            if not second.ok:
                return self._record(case, False, second.reason or (REQUEST_ERROR_PREFIX + "unknown"), latency, prompt_tokens, completion_tokens, content)
            parsed = parse_tool_calls(second.tool_calls or [], case.tools)
            common_error = _first_error(parsed)
            failure = _check_multi_turn_turn2(parsed, second.content)
            passed = common_error is None and failure is None
            reason = "ok" if passed else _combine(common_error, failure)
            return self._record(case, passed, reason, latency, prompt_tokens, completion_tokens, content)

        passed, reason = evaluate_turn(case, turn, tool_choice)
        return self._record(case, passed, reason, latency, prompt_tokens, completion_tokens, content)


def _first_failed_trial(outcome: CaseOutcome, case: Case) -> Tuple[int, str]:
    """(trial number, prompt) of the first trial in ``outcome`` that failed.

    Trial 1 and the first phrasing when no trial ran at all.
    """
    for trial in outcome.record.get("trial_results") or []:
        if isinstance(trial, dict) and not trial.get("passed"):
            return trial.get("trial"), str(trial.get("prompt"))
    return 1, case.user_prompt


def run_canary(runner: Runner, first: CaseOutcome) -> CaseOutcome:
    """Case 12: skip when case 1 passed under auto, else force ``required``.

    The record always carries ``skipped_auto_passed`` (True when no forced run
    happened) and ``forced_fallback_passed`` (None when no forced run
    happened).  A forced run additionally records ``auto_reason`` (case 1's
    reason) and, like every failed case, ``raw_content_preview``; here the
    preview is the first 160 chars of the AUTO run's raw content, the
    diagnostic snippet for silent auto-only breaks.

    Under pass^k the forced run replays the FIRST phrasing of case 1 that
    failed under auto (the trial whose ``prompt`` broke), so the fallback is
    tested on exactly the wording that broke.  The canary's ``trial_results``
    then hold that single forced trial, numbered after the auto trial it
    replays (with its own raw preview when the forced call fails too); when
    case 1 passed on every phrasing the canary passes without a request and
    its ``trial_results`` mirror case 1's, one passed entry per phrasing and
    no latency of its own.
    """
    case = CASES[-1]
    trials = runner.config.trials
    if first.passed:
        record: Dict[str, Any] = {
            "case_id": case.case_id,
            "category": "canary",
            "passed": True,
            "latency_ms": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "reason": "ok",
            "skipped_auto_passed": True,
            "forced_fallback_passed": None,
        }
        if trials > 1:
            record.update(
                {
                    "trials_passed": trials,
                    "trials_total": trials,
                    "trial_results": [
                        {
                            "trial": trial["trial"],
                            "prompt": trial["prompt"],
                            "passed": True,
                            "latency_ms": None,
                            "reason": "auto passed on this phrasing; forced run not needed",
                        }
                        for trial in first.record.get("trial_results") or []
                    ],
                }
            )
        return CaseOutcome(record, True, "ok", first.content, False)
    number, prompt = _first_failed_trial(first, case)
    forced = runner.run_trial(case, prompt, tool_choice="required")
    record = {key: forced.record[key] for key in CASE_RECORD_KEYS}
    record["raw_content_preview"] = runner.preview(first.content)
    record["skipped_auto_passed"] = False
    record["forced_fallback_passed"] = forced.passed if forced.attempted else None
    record["auto_reason"] = first.reason
    if trials > 1:
        forced_trial: Dict[str, Any] = {
            "trial": number,
            "prompt": prompt,
            "passed": forced.passed,
            "latency_ms": forced.record["latency_ms"],
            "reason": forced.record["reason"],
        }
        if "raw_content_preview" in forced.record:
            forced_trial["raw_content_preview"] = forced.record["raw_content_preview"]
        record["trials_passed"] = 1 if forced.passed else 0
        record["trials_total"] = 1
        record["trial_results"] = [forced_trial] if forced.attempted else []
    return CaseOutcome(record, forced.passed, forced.reason, first.content, forced.attempted)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _is_passed(case: Any) -> bool:
    return isinstance(case, dict) and case.get("passed") is True


def _summarize(cases: Sequence[Any]) -> Tuple[int, int, float]:
    total = len(cases)
    passed = sum(1 for case in cases if _is_passed(case))
    rate = round(100.0 * passed / total, 1) if total else 0.0
    return passed, total, rate


def _trial_tally(case: Any) -> Tuple[int, int]:
    """(trials passed, trials owed) of one case record.

    A record without trial counts (the one-prompt protocol) is one trial that
    passed or failed with its case.
    """
    if isinstance(case, dict) and _is_int(case.get("trials_passed")) and _is_int(case.get("trials_total")):
        return case["trials_passed"], case["trials_total"]
    return (1 if _is_passed(case) else 0), 1


def compute_trial_tally(cases: Sequence[Any]) -> Tuple[int, int]:
    """(trials passed, trials owed) summed over every case record.

    A case that never ran still owes its trials, so it counts as 0 of k.
    """
    tallies = [_trial_tally(case) for case in cases]
    return sum(tally[0] for tally in tallies), sum(tally[1] for tally in tallies)


def compute_trial_rate(cases: Sequence[Any]) -> float:
    """Percentage of individual trials that passed (``single_trial_pass_rate``).

    With one trial per case this equals the case rate.  Under pass^k a case
    fails as a whole when one trial fails, so the trial rate is the finer
    look: 11 cases at 3/3 and one at 2/3 give 91.7% cases and 97.2% trials.
    """
    passed, total = compute_trial_tally(cases)
    return round(100.0 * passed / total, 1) if total else 0.0


def temperature_mode(temperature: Optional[float]) -> Union[str, float]:
    """The recorded ``temperature_mode``: ``"default"`` or the number that was sent."""
    return DEFAULT_TEMPERATURE_MODE if temperature is None else float(temperature)


def _temperature_text(mode: Any) -> str:
    """``default``, ``0`` or ``0.7``: how ``temperature_mode`` is spelled on the console."""
    return str(mode) if isinstance(mode, str) else "%g" % mode


def compute_verdict(cases: Sequence[Any]) -> str:
    """Verdict for a list of case records.

    ``PASS`` when every case passed; ``FAIL`` when no case outside the
    restraint/canary categories passed or the pass rate is below 50.0;
    otherwise ``PARTIAL``.
    """
    passed, total, rate = _summarize(cases)
    if total and passed == total:
        return "PASS"
    tool_case_passed = any(
        _is_passed(case) and case.get("category") not in NON_TOOL_CATEGORIES for case in cases
    )
    if not tool_case_passed or rate < 50.0:
        return "FAIL"
    return "PARTIAL"


def build_diagnosis(
    cases: Sequence[Any], forced_ran: bool = False, forced_passed: Optional[bool] = None, trials: int = 1
) -> str:
    """Auto-generated diagnosis: one or two sentences, no em dashes.

    Under pass^k (``trials > 1``) the first sentence also gives the trial tally.
    """
    passed, total, _rate = _summarize(cases)
    failed = [str(case.get("case_id")) for case in cases if isinstance(case, dict) and not _is_passed(case)]
    head = "%d/%d cases passed" % (passed, total)
    if trials > 1:
        head += " (%d/%d trials)" % compute_trial_tally(cases)
    if not failed:
        text = head + ". Every case passed under tool_choice=auto, so the forced tool_choice=required fallback was not needed."
    else:
        first = next(case for case in cases if isinstance(case, dict) and not _is_passed(case))
        text = "%s. Failed: %s. First failure: %s: %s." % (head, ", ".join(failed), first.get("case_id"), first.get("reason"))
    if forced_ran:
        if forced_passed:
            text += (
                " tool_choice=required produced a valid set_alarm call "
                "(forced_fallback_passed=true): the break is silent under auto."
            )
        else:
            text += " tool_choice=required also failed."
    return text


def infer_variant_type(model_id: str) -> str:
    lowered = (model_id or "").lower()
    if "obliterat" in lowered:
        return "lora-abliterated"
    if "uncensor" in lowered:
        return "stock-uncensored"
    if "ablat" in lowered:
        return "linear-ablation"
    return "stock"


def infer_quant(model_id: str) -> str:
    """Text after the first ':' in the model id, else an empty string."""
    _, separator, rest = (model_id or "").partition(":")
    return rest if separator else ""


def parse_metric(item: str) -> Tuple[str, Any]:
    """Parse one ``NAME=VALUE``; VALUE becomes int/float when numeric."""
    name, separator, value = item.partition("=")
    name = name.strip()
    if not separator or not name:
        raise UsageError("--metric expects NAME=VALUE, got %r" % item)
    text = value.strip()
    try:
        return name, int(text)
    except ValueError:
        pass
    try:
        number = float(text)
    except ValueError:
        return name, value
    if math.isfinite(number):
        return name, number
    return name, value


def parse_metrics(items: Optional[Sequence[str]]) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    for item in items or []:
        name, value = parse_metric(item)
        metrics[name] = value
    return metrics


def build_result(
    cases: List[Dict[str, Any]],
    *,
    slug: str,
    model_id: str,
    display_name: str,
    variant_type: str,
    engine: str,
    quant: str,
    draft_model: str,
    hardware: str,
    platform: str,
    ram_gib: Optional[float],
    reasoning_effort: str,
    forced_fallback_passed: Optional[bool],
    metrics: Dict[str, Any],
    diagnosis: str,
    source_note: str,
    evidence_url: str,
    tested_at: Optional[str] = None,
    trials: int = 1,
    temperature: Optional[float] = None,
) -> Dict[str, Any]:
    """Assemble the result record (top-level keys in schema order).

    ``trials`` is ``k`` of the pass^k grade (1 for the one-prompt protocol,
    which keeps ``measurement_mode: "12case-harness"``); ``temperature`` is the
    value that was sent or ``None`` for the server's own default.
    """
    passed, total, rate = _summarize(cases)
    result: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "measurement_mode": measurement_mode(trials),
        "trials_per_case": trials,
        "temperature_mode": temperature_mode(temperature),
        "slug": slug,
        "tested_at": tested_at or datetime.date.today().isoformat(),
        "model_id": model_id,
        "display_name": display_name,
        "variant_type": variant_type,
        "engine": engine,
        "quant": quant,
        "draft_model": draft_model,
        "hardware": hardware,
        "platform": platform,
        "ram_gib": ram_gib,
        "reasoning_effort": reasoning_effort,
        "verdict": compute_verdict(cases),
        "auto_tool_pass_rate": rate,
        "passed_cases": passed,
        "total_cases": total,
        # case.passed already requires every trial to pass, so the case rate is the pass^k rate.
        "pass_pow_k_rate": rate,
        "single_trial_pass_rate": compute_trial_rate(cases),
        "forced_fallback_passed": forced_fallback_passed,
        "metrics": metrics,
        "diagnosis": diagnosis,
        "source_note": source_note,
        "evidence_url": evidence_url,
        "cases": cases,
    }
    return result


# ---------------------------------------------------------------------------
# Dry run (case catalog)
# ---------------------------------------------------------------------------


def measurement_mode(trials: int) -> str:
    """``measurement_mode`` of a run with ``trials`` phrasings per case."""
    return PASS_POW_K_MODE if trials > 1 else MEASUREMENT_MODE


def dry_run_document(trials: int = DEFAULT_TRIALS, temperature: Optional[float] = None) -> Dict[str, Any]:
    """The ``--dry-run --json`` document: every case with all of its phrasings."""
    return {
        "schema_version": SCHEMA_VERSION,
        "measurement_mode": measurement_mode(trials),
        "trials_per_case": trials,
        "temperature_mode": temperature_mode(temperature),
        "total_cases": len(CASES),
        "cases": [
            {
                "case_id": case.case_id,
                "category": case.category,
                "tools": list(case.tools),
                "system_prompt": case.system_prompt,
                "user_prompt": case.user_prompt,
                "user_prompts": list(case.user_prompts),
                "description": case.description,
                "catches": case.catches,
            }
            for case in CASES
        ],
    }


def render_dry_run_text(trials: int = DEFAULT_TRIALS, temperature: Optional[float] = None) -> str:
    """The ``--dry-run`` text table, every phrasing of every case, then the output schema."""
    headers = ("#", "case_id", "category", "tools offered", "description", "catches")
    rows = [headers]
    for index, case in enumerate(CASES, 1):
        rows.append((str(index), case.case_id, case.category, ", ".join(case.tools), case.description, case.catches))
    widths = [max(len(row[column]) for row in rows) for column in range(len(headers))]
    mode = measurement_mode(trials)
    if trials > 1:
        protocol = (
            "Protocol: pass^%d at temperature=%s. Trial n of a case sends phrasing "
            "((n - 1) mod phrasings) + 1 and the case passes only when all %d trials pass."
            % (trials, _temperature_text(temperature_mode(temperature)), trials)
        )
    else:
        protocol = (
            "Protocol: 1 prompt per case (the first phrasing) at temperature=%s, the v1 %s protocol."
            % (_temperature_text(temperature_mode(temperature)), MEASUREMENT_MODE)
        )
    lines = [
        'local-tool-bench: %d-case tool_choice="auto" probe (dry run: no requests sent, no key read)' % len(CASES),
        protocol,
        "",
    ]
    for row in rows:
        lines.append("  ".join(cell.ljust(widths[column]) for column, cell in enumerate(row)).rstrip())
    lines.append("")
    lines.append("Phrasings per case, in trial order:")
    for index, case in enumerate(CASES, 1):
        lines.append("  %d %s" % (index, case.case_id))
        lines.extend("     %d) %s" % (number, prompt) for number, prompt in enumerate(case.user_prompts, 1))
    if trials > max(len(case.user_prompts) for case in CASES):
        lines.append("  (trials beyond a case's phrasing count cycle back to its first phrasing)")
    lines.append("")
    lines.append(
        "Output JSON top-level keys (schema_version %s, measurement_mode %s, trials_per_case %d, temperature_mode %s):"
        % (SCHEMA_VERSION, mode, trials, _temperature_text(temperature_mode(temperature)))
    )
    lines.append("  " + ", ".join(TOP_LEVEL_KEYS))
    lines.append("Case record keys:")
    trial_keys = "[%s], " % ", ".join(TRIAL_SUMMARY_KEYS) if trials > 1 else ""
    lines.append("  " + ", ".join(CASE_RECORD_KEYS) + ", [raw_content_preview], " + trial_keys + "[extra keys]")
    lines.append(
        "  raw_content_preview (max %d chars) appears only on failed cases; the canary also carries "
        "skipped_auto_passed, forced_fallback_passed and auto_reason." % PREVIEW_MAX_CHARS
    )
    if trials > 1:
        lines.append(
            "  Under pass^k a case passes only when trials_passed == trials_total; its latency_ms and token counts "
            "are per-trial means and trial_results lists {%s} per phrasing." % ", ".join(TRIAL_RECORD_KEYS)
        )
    lines.append(
        "Verdict: PASS when all %d cases pass; FAIL when no tool-requiring case passes or the pass rate is "
        "below 50.0; otherwise PARTIAL." % len(CASES)
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class UsageError(Exception):
    """Usage or configuration error (exit code 1)."""


class _ParserExit(Exception):
    """Raised instead of ``sys.exit`` when argparse wants to exit (``--help``)."""

    def __init__(self, status: int, message: Optional[str] = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class _ArgumentParser(argparse.ArgumentParser):
    """Argument parser that raises instead of exiting, so ``main`` can return 1."""

    def error(self, message: str) -> None:  # type: ignore[override]
        raise UsageError(message)

    def exit(self, status: int = 0, message: Optional[str] = None) -> None:  # type: ignore[override]
        raise _ParserExit(status, message)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser (all long flags)."""
    parser = _ArgumentParser(
        prog="probe_tool_auto.py",
        description=(
            "12-case tool_choice=auto probe for an OpenAI-compatible local LLM server: by default pass^3, "
            "three everyday phrasings per case at the server's default temperature, a case passing only "
            "when all three pass."
        ),
    )
    parser.add_argument("--base-url", metavar="URL", default=None, help="OpenAI-compatible base, e.g. http://127.0.0.1:8888/v1")
    parser.add_argument("--model", metavar="NAME", default=None, help="model name sent in the request body")
    parser.add_argument("--model-id", metavar="ID", default=None, help="recorded model identifier (default: --model)")
    parser.add_argument("--display-name", metavar="NAME", default=None, help="default: --model-id")
    parser.add_argument("--variant-type", choices=list(VARIANT_TYPES), default=None, help="default: inferred from --model-id")
    parser.add_argument("--engine", default="", metavar="STR", help="inference engine, e.g. Splash 1.9.0")
    parser.add_argument("--hardware", default="", metavar="STR", help="hardware description")
    parser.add_argument("--platform", choices=list(PLATFORMS), default="apple-silicon", help="default: apple-silicon")
    parser.add_argument("--ram-gib", type=float, default=None, metavar="FLOAT", help="RAM used in GiB")
    parser.add_argument(
        "--reasoning-effort",
        metavar="LEVEL",
        default="none",
        help='"none", "off" or "" are not sent; any other value is sent as reasoning_effort (default: none)',
    )
    parser.add_argument("--key-env", metavar="NAME", default=None, help="environment variable holding the API key")
    parser.add_argument("--out", metavar="PATH", default=None, help="output JSON path (required unless --dry-run)")
    parser.add_argument("--slug", default=None, metavar="SLUG", help="default: filename stem of --out")
    parser.add_argument("--quant", metavar="STR", default=None, help="default: text after the first ':' in --model-id")
    parser.add_argument("--draft-model", metavar="STR", default="", help="speculative draft model, if any")
    parser.add_argument("--source-note", metavar="STR", default="", help="free-text provenance note")
    parser.add_argument("--evidence-url", metavar="STR", default="", help="link to evidence (post, log)")
    parser.add_argument("--diagnosis", metavar="STR", default=None, help="default: auto-generated from failures")
    parser.add_argument(
        "--metric",
        action="append",
        default=None,
        metavar="NAME=VALUE",
        help="repeatable; VALUE is parsed as int/float when numeric",
    )
    parser.add_argument("--timeout", type=float, default=180.0, metavar="SECONDS", help="per-request timeout (default: 180)")
    parser.add_argument("--max-tokens", type=int, default=256, metavar="INT", help="max_tokens per request (default: 256)")
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_TRIALS,
        metavar="INT",
        help="trials per case, each sending the next phrasing of the request (cycling past the last); a case "
        "passes only when every trial passes (pass^k). Default: 3. Use 1 for the v1 one-prompt protocol",
    )
    parser.add_argument(
        "--temperature",
        default=DEFAULT_TEMPERATURE_MODE,
        metavar="STR",
        help='"default" (also "server" or "none") omits temperature so the model runs at its official default; '
        "a number such as 0 or 0.7 is sent as temperature. Default: default",
    )
    parser.add_argument("--dry-run", action="store_true", help="list the 12 cases, every phrasing and the output schema; no network, no key")
    parser.add_argument("--json", action="store_true", help="with --dry-run: print the case catalog as JSON; otherwise print the result JSON")
    return parser


def _print(text: str) -> None:
    """Print to stdout, surviving non-UTF-8 console encodings."""
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(text.encode(encoding, errors="replace").decode(encoding, errors="replace"))


def _eprint(text: str) -> None:
    """Print one notice line to stderr."""
    try:
        print(text, file=sys.stderr)
    except UnicodeEncodeError:
        encoding = getattr(sys.stderr, "encoding", None) or "utf-8"
        print(text.encode(encoding, "replace").decode(encoding, "replace"), file=sys.stderr)


def parse_temperature(text: Optional[str]) -> Optional[float]:
    """The ``--temperature`` value: ``None`` for the server default, else a finite number >= 0.

    ``default`` (in any case), ``server`` and ``none`` all mean "do not send
    ``temperature``".  Anything else must be a finite, non-negative number;
    otherwise a :class:`UsageError` names the flag.
    """
    words = ", ".join('"%s"' % word for word in SERVER_TEMPERATURE_WORDS)
    if text is None:
        return None
    word = text.strip()
    if word.lower() in SERVER_TEMPERATURE_WORDS:
        return None
    try:
        value = float(word)
    except ValueError:
        raise UsageError("--temperature expects a number such as 0 or 0.7, or one of %s; got %r" % (words, text)) from None
    if not math.isfinite(value) or value < 0:
        raise UsageError("--temperature must be a finite number >= 0, or one of %s; got %r" % (words, text))
    return value


def _console_line(outcome: CaseOutcome) -> str:
    """One console line per case: ``[PASS] id 1420ms ok`` or, under pass^k, ``[FAIL] id (2/3) avg 1610ms trial 2: ...``."""
    record = outcome.record
    latency = record.get("latency_ms")
    tag = "PASS" if outcome.passed else "FAIL"
    if isinstance(record.get("trial_results"), list) and _is_int(record.get("trials_total")):
        failed = next((trial for trial in record["trial_results"] if isinstance(trial, dict) and not trial.get("passed")), None)
        detail = "ok" if outcome.passed else outcome.reason if failed is None else "trial %s: %s" % (failed.get("trial"), failed.get("reason"))
        return "[%s] %s (%s/%s) %s %s" % (
            tag,
            record.get("case_id"),
            record.get("trials_passed"),
            record["trials_total"],
            "avg %dms" % latency if isinstance(latency, int) else "n/a",
            detail,
        )
    return "[%s] %s %s %s" % (tag, record.get("case_id"), "%dms" % latency if isinstance(latency, int) else "n/a", outcome.reason)


def _write_result(path: str, result: Dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


def run_probe(config: ProbeConfig, say: Callable[[str], None]) -> Tuple[List[Dict[str, Any]], RunState, bool]:
    """Run all 12 cases in order; ``say`` receives one console line per case.

    Returns ``(case_records, state, canary_forced_ran)``.
    """
    state = RunState()
    runner = Runner(config, state, log=_eprint)
    outcomes: List[CaseOutcome] = []
    for case in CASES[:-1]:
        outcome = runner.run(case)
        outcomes.append(outcome)
        say(_console_line(outcome))
    canary = run_canary(runner, outcomes[0])
    say(_console_line(canary))
    records = [outcome.record for outcome in outcomes] + [canary.record]
    return records, state, canary.attempted


def _run(args: argparse.Namespace) -> int:
    if args.trials < 1:
        raise UsageError("--trials must be a positive integer (1 for the one-prompt protocol, 3 or more for pass^k)")
    temperature = parse_temperature(args.temperature)
    trials = args.trials
    if args.dry_run:
        if args.json:
            _print(json.dumps(dry_run_document(trials, temperature), indent=2, ensure_ascii=True))
        else:
            _print(render_dry_run_text(trials, temperature))
        return 0

    if not args.base_url:
        raise UsageError("--base-url is required unless --dry-run")
    if not args.model:
        raise UsageError("--model is required unless --dry-run")
    if not args.out:
        raise UsageError("--out is required unless --dry-run")
    if args.timeout <= 0:
        raise UsageError("--timeout must be a positive number of seconds")
    if args.max_tokens <= 0:
        raise UsageError("--max-tokens must be a positive integer")
    metrics = parse_metrics(args.metric)

    model_id = args.model_id or args.model
    effort = args.reasoning_effort if isinstance(args.reasoning_effort, str) else ""
    send_effort = "" if effort.strip().lower() in ("none", "off", "") else effort
    api_key = load_api_key(args.key_env) if args.key_env else None
    if args.key_env and api_key is None:
        _eprint(
            "No API key found (environment variable %s, ~/.env, ~/.hermes/.env); "
            "sending requests without an Authorization header." % args.key_env
        )

    config = ProbeConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        max_tokens=args.max_tokens,
        reasoning_effort=send_effort,
        timeout=args.timeout,
        trials=trials,
        temperature=temperature,
    )
    machine_output = bool(args.json)
    say: Callable[[str], None] = _eprint if machine_output else _print
    records, state, forced_ran = run_probe(config, say)

    canary_record = records[-1]
    forced_passed = canary_record.get("forced_fallback_passed")
    if forced_passed is not None:
        forced_passed = bool(forced_passed)
    if args.diagnosis and args.diagnosis.strip():
        diagnosis = args.diagnosis
    else:
        diagnosis = build_diagnosis(records, forced_ran=forced_ran, forced_passed=forced_passed, trials=trials)

    result = build_result(
        records,
        slug=args.slug or os.path.splitext(os.path.basename(args.out))[0],
        model_id=model_id,
        display_name=args.display_name or model_id,
        variant_type=args.variant_type or infer_variant_type(model_id),
        engine=args.engine,
        quant=args.quant if args.quant is not None else infer_quant(model_id),
        draft_model=args.draft_model,
        hardware=args.hardware,
        platform=args.platform,
        ram_gib=args.ram_gib,
        reasoning_effort=effort,
        forced_fallback_passed=forced_passed,
        metrics=metrics,
        diagnosis=diagnosis,
        source_note=args.source_note,
        evidence_url=args.evidence_url,
        trials=trials,
        temperature=temperature,
    )
    result = _scrub_object(result, api_key)
    scrub_say = _make_scrubber(api_key)

    try:
        _write_result(args.out, result)
    except OSError as exc:
        _eprint("probe_tool_auto: error: cannot write %s: %s" % (args.out, exc))
        _print(json.dumps(result, indent=2, ensure_ascii=True))
        return 1

    if trials > 1:
        summary = "pass^%d %s%%, trial-level %s%%, temp=%s" % (
            trials,
            result["pass_pow_k_rate"],
            result["single_trial_pass_rate"],
            _temperature_text(result["temperature_mode"]),
        )
    else:
        summary = "auto_tool_pass_rate %s" % result["auto_tool_pass_rate"]
    say(scrub_say("Verdict: %s %d/%d (%s)" % (result["verdict"], result["passed_cases"], result["total_cases"], summary)))
    say(scrub_say("Wrote %s" % args.out))
    if machine_output:
        _print(json.dumps(result, indent=2, ensure_ascii=True))
    if state.usable_responses == 0:
        return 1
    return 0 if result["verdict"] == "PASS" else 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point; returns the exit code (0 PASS, 2 PARTIAL/FAIL, 1 config)."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except UsageError as exc:
        parser.print_usage(sys.stderr)
        _eprint("probe_tool_auto: error: %s" % exc)
        return 1
    except _ParserExit as exc:
        if exc.message:
            _eprint(exc.message)
        return exc.status
    try:
        return _run(args)
    except UsageError as exc:
        _eprint("probe_tool_auto: error: %s" % exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
