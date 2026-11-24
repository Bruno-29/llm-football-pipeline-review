# Protocol deviations log

Each entry records a change from the earlier plan, when it was decided, and
whether it happened before final data collection.

| # | Date | Before collection? | Planned | Actual | Reason |
|---|---|---|---|---|---|
| 1 | 2026-11-24 | yes | 16 base cases, 288 reviews (video script) | 8 base cases (2 per type) | Same-day deadline; verification and annotation capacity |
| 2 | 2026-11-24 | yes | 3 LLMs via provider APIs | 4 LLMs: Claude Opus 5.5 and Claude Haiku 5.5 via headless `claude -p` (subscription), Qwen3 14B and Gemma 3 12B via local Ollama | $0 API budget; researcher choice to include open-weight models |
| 3 | 2026-11-24 | yes | 144 core reviews | 192 core reviews (8 x 2 x 4 x 3) | Consequence of deviation 2 |
| 4 | 2026-11-24 | yes | Human coding of all responses (two coders on a 25% sample) | LLM judge (Claude Sonnet 5.5, not a reviewer) labels all 192 responses; Bruno labels a stratified random 48 blind to judge labels; human-judge agreement reported | Researcher time; no second annotator. Results are machine-labelled and validated on a sample, not human-coded |
| 5 | 2026-11-24 | yes | Matched sampling settings across LLMs | Claude temperature is the provider default (not settable via CLI); open models use their published recommended settings | Comparison is between configured systems, not isolated architectures |
| 6 | 2026-11-24 | yes | xT extension (conditional) | Omitted | Not selected by researcher before collection |
| 7 | 2026-11-24 | yes | socceraction labels as reference | Independent reference labels (`src/football_review/labels.py`) | socceraction 1.5.3 labels do not count StatsBomb own goals (type `bad_touch`) |
| 8 | 2026-11-24 | yes | Development pilot 8 packets x 4 models | 20 of 32 pilot calls collected (16 Claude, 3 Gemma, 1 Qwen3); stopped once timing was measured | Qwen3 thinking mode takes ~11 min per review; the pilot would have delayed final collection |
| 9 | 2026-11-24 | yes | Matched model settings | Qwen3 runs in thinking mode (~11 min/review) | Researcher chose quality over speed |
| 10 | 2026-11-24 | yes (no final judge label had been seen by the researcher) | Researcher labels a blinded stratified sample of 48 responses to validate the judge | Second independent LLM judge (Claude Fable 5.2, not a reviewer, not the primary judge) labels every response with the same frozen judge prompt; judge-judge agreement reported per field; researcher inspects one randomly selected example as a sanity check only | Researcher time; this is machine-machine agreement, not human validation, and is reported as such |

Known confound: the case packets were built with help from Claude (Opus 5.5),
which is also one of the reviewed models.
