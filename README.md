# local-tool-bench

A 12-case `tool_choice="auto"` probe harness for local LLMs, plus the static leaderboard it feeds.

Local models can post great tok/s numbers and still **silently drop tool calls**: the server answers with
`tool_calls: null` and the call text leaks into `content` (for example a missing `to=` routing header after a
LoRA polish). This repo measures that failure mode on real hardware and publishes the results.

- Leaderboard source data: `data/results/*.json` (only verified, real-hardware records; nothing interpolated)
- Static site: `site/` (Lab Spec Sheet UI, light and dark themes; pure HTML/CSS/vanilla JS, no build tools, no CDN, ready for Cloudflare Pages)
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
absolute URLs (default: `https://local-tool-bench.pages.dev`). Output: `index.html`, `models/<slug>.html`, `data.json`,
`llms.txt`, `robots.txt`, `sitemap.xml`, `style.css`, `app.js`.

### What the site renders

Everything is rendered at build time, so crawlers, AI engines and no-JS browsers read 100% of the content straight
from the HTML: the hero with its headline finding, the coding-speed against probes-passed scatter plot, one row per
record grouped by machine (with the probe list, diagnosis, raw Needs/Got evidence and throughput already in the page),
the methodology, and one Lab Spec Sheet report per record. `app.js` only adds interactivity: the Light/Dark toggle
(persisted in `localStorage` under `ltb-theme`, otherwise following `prefers-color-scheme`, applied before the first
paint), search and verdict / engine / RAM-fit filters, the expand/collapse panels, scatter-plot sync with the filters,
deep links (`index.html#<slug>` opens a record) and the Copy command button.

Design rules worth keeping when editing `bench/build_site.py`:

- Verdicts describe one tested configuration (model build, quant and engine) under `tool_choice="auto"`, never the
  base model. The hero's "N tok/s != usable agent" story is derived from the records (a PASS and a FAIL record of the
  same base model on the same machine, engine and quant) and falls back to a plain summary when no such pair exists.
- Records with different probe counts are not a ranking; the page says so. Coding tok/s is labeled as such and is never
  compared as "faster" across records.
- Only platforms and engines that actually have records get a filter pill. No "coming soon" placeholders.
- Scatter-plot labels: points right of the story line get a right-anchored label that, by construction, cannot cross
  the dashed line on narrow screens; `app.js` hides any label that would still collide (its point stays).
- `html, body { overflow-x: clip }` plus `minmax(0, 1fr)` tracks keep 390px free of horizontal overflow; at 1280x800
  all rows end above 790px; the column header is sticky on desktop.

## Tests

```bash
/usr/bin/python3 -B -m unittest discover -s tests -v
python3 -B -m unittest discover -s tests -v
```

Every test blocks outbound network access (`urllib.request.urlopen` and the socket layer only allow loopback) and
the harness is exercised against real local mock OpenAI-compatible servers, including an OBLITERATUS-like
server that returns `tool_calls: null` under `auto` but valid calls under `required`. The site tests pin the
Variant C layout guards (theme tokens, mobile overflow rules, sticky header, plot-label rules), the council honesty
rules (no "coming soon" platform, no pricing, configuration-level attribution) and that the committed `site/` is
exactly what the generator emits.

Layout claims are verified in a real browser, not by tests: drive headless Chrome over the DevTools Protocol with
`Emulation.setDeviceMetricsOverride` (a plain `--window-size=390` screenshot is clamped to 500px by headless Chrome
and is not a 390px layout) and check `innerWidth === scrollWidth`, the scatter-plot label bounding boxes at 390px and
the row bottoms at 1280x800.

## Result schema (`schema_version` 1.0)

See any file in `data/results/`. Records marked `measurement_mode: "manual-verified-probe"` list only the probes
that were actually run; `"12case-harness"` records come from the script above and always carry 12 cases.

## Data honesty

Add a record only after running the probe on real hardware. Never add models, scores, or latency numbers that were
not measured. Tok/s metrics are attached with repeatable `--metric NAME=VALUE` flags (the harness itself does not
benchmark speed). A FAIL means "failure observed under this configuration"; attribute it to the base model only when
the record's diagnosis isolates the cause. Do not present the table as a calibrated ranking while records use
different probe counts, do not promise platforms that have no records, and keep the site free of pricing or sales
calls to action.
