# local-tool-bench

A 12-case `tool_choice="auto"` probe harness for local LLMs, plus the static leaderboard it feeds.

Local models can post great tok/s numbers and still **silently drop tool calls**: the server answers with
`tool_calls: null` and the call text leaks into `content` (for example a missing `to=` routing header after a
LoRA polish). This repo measures that failure mode on real hardware and publishes the results.

- Leaderboard source data: `data/results/*.json` (only verified, real-hardware records; nothing interpolated)
- Static site: `site/` (pure HTML/CSS/vanilla JS, no build tools, no CDN, ready for Cloudflare Pages)
- Python stdlib only, runs on Python 3.9 and 3.11+

## Probe a model

```bash
python3 bench/probe_tool_auto.py \
  --base-url http://127.0.0.1:8888/v1 \
  --model default-model \
  --model-id "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M" \
  --engine "Splash 1.9.0" \
  --hardware "Apple M5 Pro 64GB (307 GB/s)" \
  --platform "apple-silicon" \
  --ram-gib 22.1 \
  --reasoning-effort low \
  --key-env LOCAL_MODEL_KEY \
  --out data/results/<slug>.json
```

`python3 bench/probe_tool_auto.py --dry-run` lists the 12 cases and the output schema without any network call
(`--dry-run --json` for machine-readable output). The API key is read from the named environment variable, falling
back to `~/.env` and `~/.hermes/.env`; it is never logged or written.

Verdict rule: `PASS` when all 12 cases pass; `FAIL` when no tool-requiring case passes under `tool_choice="auto"`
or fewer than half of the cases pass; otherwise `PARTIAL`. When `single_leading_zero` fails under `auto`, the
canary re-runs it with `tool_choice="required"` and records `forced_fallback_passed`, which separates "cannot call
tools" from "silently drops them under auto".

Exit codes: `0` PASS, `2` PARTIAL or FAIL, `1` usage error or a server that never produced a usable response
(the result file is still written so the failure can be inspected).

## Build the site

```bash
python3 bench/build_site.py --data-dir data/results --out-dir site
```

Set `--site-url` (or `SITE_URL`) to the public origin so `sitemap.xml`, `robots.txt`, `llms.txt` and JSON-LD carry
absolute URLs. Output: `index.html`, `models/<slug>.html`, `data.json`, `llms.txt`, `robots.txt`, `sitemap.xml`,
`style.css`, `app.js`.

## Tests

```bash
/usr/bin/python3 -B -m unittest discover -s tests -v
python3 -B -m unittest discover -s tests -v
```

Every test blocks outbound network access (`urllib.request.urlopen` and the socket layer only allow loopback) and
the harness is exercised against real local mock OpenAI-compatible servers, including an OBLITERATUS-like
server that returns `tool_calls: null` under `auto` but valid calls under `required`.

## Result schema (`schema_version` 1.0)

See any file in `data/results/`. Records marked `measurement_mode: "manual-verified-probe"` list only the probes
that were actually run; `"12case-harness"` records come from the script above and always carry 12 cases.

## Data honesty

Add a record only after running the probe on real hardware. Never add models, scores, or latency numbers that were
not measured. Tok/s metrics are attached with repeatable `--metric NAME=VALUE` flags (the harness itself does not
benchmark speed).
