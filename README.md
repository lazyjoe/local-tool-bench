# local-tool-bench

A 12-case `tool_choice="auto"` probe harness for local LLMs, plus the static leaderboard it feeds.

Local models can post great tok/s numbers and still **silently drop tool calls**: the server answers with
`tool_calls: null` and the call text leaks into `content` (for example a missing `to=` routing header after a
LoRA polish). This repo measures that failure mode on real hardware and publishes the results.

- Live site: <https://lazyjoe.github.io/local-tool-bench> (GitHub Pages, deployed from `site/` on every push to `main`)
- Leaderboard source data: `data/results/*.json` (only verified, real-hardware records; nothing interpolated)
- Static site: `site/` (Lab Spec Sheet UI, light and dark themes; pure HTML/CSS/vanilla JS, no build tools, no CDN,
  no external fonts; works from GitHub Pages and from `file://`)
- Python stdlib only, runs on Python 3.9 and 3.11+

## Records (6, all measured with the same 12-case harness)

All six ran on one machine, an Apple M5 Pro 64GB (307 GB/s), at `reasoning_effort=low`, on 2026-12-22 and 2026-12-23.
Throughput columns come from a separate benchmark session on 2026-12-20 and are copied verbatim into the records; the
harness itself does not measure speed, and `n/a` means no throughput was measured for that record.

| Record | Verdict | Probes passed | Coding tok/s | Harmonic mean tok/s | RAM GiB | Engine | Tested |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B Uncensored (MTP + PLE Offload) | PASS | 12/12 | 118.6 | 101.9 | 21.92 | oMLX 0.8.7 | 2026-12-23 |
| Inkling-2-Mini Uncensored (oQ8) | PASS | 12/12 | n/a | n/a | 18.0 | oMLX 0.8.7 | 2026-12-23 |
| Qwen4-35B-A3B (Stock oQ4e-mtp) | PASS | 12/12 | n/a | n/a | 34.44 | oMLX 0.8.7 | 2026-12-23 |
| Muse Glimmer 1.5 30B (AtomicChat Dec 19) | PASS | 12/12 | 86.2 | 47.2 | 22.1 | Splash 1.9.0 | 2026-12-22 |
| Muse Glimmer 1.5 30B (OBLITERATUS V13 @6c732bc1) | PASS | 12/12, in 3 of 3 runs | n/a | n/a | 18.5 | Splash 1.9.0 | 2026-12-22 |
| Muse Glimmer 1.5 30B (OBLITERATUS V7 @9d40e2d1) | FAIL | 2/12, in 3 of 3 runs | 87.0 | 43.7 | 22.4 | Splash 1.9.0 | 2026-12-23 |

A verdict describes one tested configuration (model build, quant and engine), never the base model. The table is a
reading aid, not a speed ranking: speed comes from different sessions and three records have no speed measurement.

### The V7 -> V13 finding

Two builds of the same base model, same chat template, same engine, same machine, opposite verdicts:

- **OBLITERATUS V7 (`@9d40e2d1`) fails, reproducibly.** Three consecutive 12-case runs each scored 2/12 with identical
  case outcomes. All 9 tool-calling cases returned no parseable `tool_calls` under `tool_choice="auto"`: the call text
  leaked into `content` as a bare `<|start|>assistant<|message|>` without the `to=` routing header. `restraint_chat_zh`
  leaked the same bare header; `restraint_math` and the `tool_choice="required"` canary passed (3 of 3), so the break is
  silent under `auto`.
- **OBLITERATUS V13 (`@6c732bc1`) passes, reproducibly.** Three consecutive 12-case runs each scored 12/12 (36/36),
  verifying that the 2026-12-22 V13 channel-header fix restored native auto tool calling.
- **The break is isolated to the V7 weights, not the template or the parser.** Read from the GGUF metadata (stdlib
  parser, 2026-12-23): `general.name` is `Muse Glimmer 1.5 30B OBLITERATED V7` for V7 and `... OBLITERATED V13` for V13,
  and `tokenizer.chat_template` is 17,034 characters with the same SHA-256 (first 16 hex digits `ea996e9c9830d740`) in
  V7, V13 and the passing AtomicChat build (`@8ef2a4b6`).

AtomicChat (`@8ef2a4b6`) is the hero's control: the same base model, engine, language-model quant and machine, 86.2 tok/s
against V7's 87.0, and 12/12 where V7 scores 2/12. Speed says nothing about whether a build is a usable agent.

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
/usr/bin/python3 -B bench/build_site.py --data-dir data/results --out-dir site
```

Set `--site-url` (or `SITE_URL`) to override the public origin used by `sitemap.xml`, `robots.txt`, `llms.txt`, the
canonical link, `og:url` and JSON-LD (default: `https://lazyjoe.github.io/local-tool-bench`). Every navigation link and
asset reference in the HTML stays relative, so the same files work under `/local-tool-bench/` and from `file://`.
Output: `index.html`, `models/<slug>.html`, `data.json`, `llms.txt`, `robots.txt`, `sitemap.xml`, `.nojekyll`,
`style.css`, `app.js`.

### Deploy

`.github/workflows/pages.yml` publishes the committed `site/` directory with the official GitHub Pages actions
(`actions/checkout@v4`, `actions/configure-pages@v5`, `actions/upload-pages-artifact@v3` with `path: site`,
`actions/deploy-pages@v4`) on every push to `main` and on `workflow_dispatch`. The empty `site/.nojekyll` marker makes
sure GitHub Pages never runs Jekyll over the output. Always rebuild `site/` before committing: a test fails when the
committed site is not exactly what the generator emits.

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
  same base model on the same machine, engine and language-model quant) and falls back to a plain summary when no such
  pair exists. When a PASS record from the same repository shares that setup, the hero adds a `Fix verified` line built
  only from what the records carry (build name, pass count, `repeat_runs`, and the chat template SHA-256 when both
  records measured the same one).
- The scatter plot draws only records with a measured coding tok/s; a record without one is never plotted at zero, and
  the caption says how many configurations are plotted. The centre note sits halfway between the two story labels.
- The comparability copy is derived from the records: when every record ran the 12-case harness the page says pass
  counts are directly comparable (and still not a speed ranking); as soon as a hand-run record is present it reverts to
  "records were probed with different case counts".
- Only platforms and engines that actually have records get a filter pill. No "coming soon" placeholders.
- Scatter-plot labels: points right of the story line get a right-anchored label that, by construction, cannot cross
  the dashed line on narrow screens; `app.js` hides any label that would still collide (its point stays).
- `html, body { overflow-x: clip }` plus `minmax(0, 1fr)` tracks keep 390px free of horizontal overflow; at 1280x800
  the table starts above the fold and its first three rows end above 790px with six records; the column header is
  sticky on desktop.

## Tests

```bash
/usr/bin/python3 -B -m unittest discover -s tests -v
/Users/joe/.hermes/hermes-agent/.venv/bin/python -B -m unittest discover -s tests -v
```

Every test blocks outbound network access (`urllib.request.urlopen` and the socket layer only allow loopback) and
the harness is exercised against real local mock OpenAI-compatible servers, including an OBLITERATUS-like
server that returns `tool_calls: null` under `auto` but valid calls under `required`. The record tests pin every
latency, token count, verdict, raw preview and throughput figure of the six records (a SHA-256 of each record's
`cases` list guards against any silent edit) and the chat template isolation note. The site tests pin the layout
guards (theme tokens, mobile overflow rules, sticky header, plot-label rules), the honesty rules (no "coming soon"
platform, no pricing, configuration-level attribution, comparability copy that follows the data), the GitHub Pages
default URL, the `.nojekyll` marker, the Pages workflow, and that the committed `site/` is exactly what the generator
emits.

Layout claims are verified in a real browser, not by tests: drive headless Chrome over the DevTools Protocol with
`Emulation.setDeviceMetricsOverride` (a plain `--window-size=390` screenshot is clamped to 500px by headless Chrome
and is not a 390px layout) and check `innerWidth === scrollWidth`, the scatter-plot label bounding boxes at 390px and
1280px, the RAM-fit highlight and the row bottoms at 1280x800.

## Result schema (`schema_version` 1.0)

See any file in `data/results/`. `measurement_mode` is `"12case-harness"` for a record written by the script above
(always 12 cases) or `"manual-verified-probe"` for a hand-run record that lists only the probes actually run. Two
optional fields are validated when present: `repeat_runs` (how many consecutive harness runs gave identical case
outcomes) and `chat_template_sha256` (the SHA-256, full or its leading hex, of the GGUF `tokenizer.chat_template`).

## Data honesty

Add a record only after running the probe on real hardware. Never add models, scores, or latency numbers that were
not measured. Tok/s metrics are attached with repeatable `--metric NAME=VALUE` flags (the harness itself does not
benchmark speed); a record with no measured throughput keeps `"metrics": {}` and renders as `n/a`. A FAIL means
"failure observed under this configuration"; attribute it to the base model only when the record's diagnosis
isolates the cause. Do not present the table as a speed ranking, do not promise platforms that have no records, and
keep the site free of pricing or sales calls to action. No em dashes anywhere in the data, the site or the tests.
