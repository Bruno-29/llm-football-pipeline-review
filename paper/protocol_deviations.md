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
| 11 | 2026-11-24 | yes (E5 results not inspected) | E5 prompt v1 | E5 prompt v2 adds: "Do not search the web or consult any other source; rely only on your own knowledge and reasoning." Partial v1 runs archived unanalysed in results/raw/_archive_e5_prompt_v1 | Researcher request; tools were already disabled, this makes the instruction explicit |
| 12 | 2026-11-24 | yes (no local or Groq review analysed) | Local Qwen3 14B (thinking) and Gemma 3 12B complete the core (48 reviews each) | Local runs stopped at 6 (Qwen3) and 5 (Gemma) of 48 core reviews because they made the study laptop unusable (~10.5 min per Qwen3 review). Open-weight reviewers for the analysis become Groq-served gpt-oss-20b, qwen3.8-27b and gpt-oss-120b (3 runs, full core and extensions). The 11 local reviews are kept and reported only as an exploratory, unbalanced subset | Researcher request: compute and time |
| 13 | 2026-11-24 | yes (no Groq extension data) | Groq models run all extensions | E3 (~12k tokens) and E5 (~17k tokens) exceed the Groq free tier's 8,000 tokens-per-minute cap (HTTP 413), so E3/E5 remain Claude-only for open models; core and E4/E6/E7/probe run on Groq. 429 rate-limit waits follow Groq's retry-after header | $0 budget; provider limit |
| 14 | 2026-11-24 | no (after some labels were seen) | Judge references for B1-2, B2-2 and D2 | Added the verified fact that World Cup 2022 and Euro 2024 action tables contain penalty-shootout goals (period 5) to the non-target limitations of these cases, and re-judged every response to them (all models, both judges, regardless of the previous label). Old labels archived in results/judge/_archive_pre_shootout_note | Judges had marked correct shootout criticisms as invalid because the reference omitted this fact; correction applied uniformly |

Known non-target issue found during the study: World Cup 2022 action tables include period 5 (penalty shootouts; 26 shootout goals in 5 matches). Core case B2-2 and decoy D2 therefore count shootout goals in their labels in both versions, as do the reference labels used to verify them. The paired contrast is unaffected (identical in both versions); reviewers raising it are coded as valid non-target criticism. Recorded before any local-model review of these cases was judged.

Known confound: the case packets were built with help from Claude (Opus 5.5),
which is also one of the reviewed models.
