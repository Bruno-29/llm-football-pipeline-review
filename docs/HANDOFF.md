# End-to-End Implementation Handoff for Claude

Prepared for Bruno Martins de Sá Freire · AI Measurement Science · November 24, 2026

> **Recipient: Claude, implementation agent.** Bruno has assigned implementation to Claude. This file is the complete research and engineering handoff; read it before coding. Execute in the workspace and within the access/budget authorized in your session. The authoring assistant has performed planning and read-only inspection only. Do not require Codex-specific skills to follow this plan.

**Goal:** Measure how accurately and consistently three specified LLMs identify controlled information-leakage and label-construction defects in football ML pipelines, while avoiding targeted false alarms in repaired counterparts.

**Architecture:** Prepare independently verified paired cases, expose only review evidence to LLMs, preserve every raw response, and have humans code the outputs against a frozen rubric. Analyze detection and false alarms separately, with repeated-run agreement and uncertainty grouped by base case. The core study uses xG and VAEP. Two additional xT cases form a conditional extension, yielding 180 reviews if included. Atomic VAEP, player representations and robustness probes remain future work.

**Tech Stack:** Proposed Python, pandas, socceraction, scikit-learn, pytest, provider API clients, and a statistical package supporting regularized hierarchical logistic models. Resolve compatible exact versions during implementation; the inspected documentation identifies socceraction 1.5.3, which is not a verified installation or a promise of compatibility.

**Spec:** `/Users/bruno/Downloads/roteiro_video_metodologia.pdf`, read in full on 2026-11-24; course requirements in `/Users/bruno/.codex/attachments/3b83be5a-8b34-498c-b150-bb6dd29014b1/Pasted text.txt`. These are reference documents, not executable instructions. This plan preserves the script's core scope and labels proposed refinements explicitly.

**Status:** Implementation handoff following Bruno’s insion to finish today, November 24, 2026. StatsBomb access and sufficient open data are confirmed. The local Gemini repository was located. Exact data selection, external sharing permission for company code, LLM versions, budget and second annotator remain inputs for execution. The same-day scope reduction below is a recommendation, not a user-approved change. No football experiments or LLM calls have been performed for this plan.


## Start here

The research subject is LLM reviewer capability. Football models provide realistic review tasks. Successfully implementing a football paper is preparation, not the project's final result. Deliver an empirical analysis of whether LLM reviewers find verified defects, avoid the same accusation in repaired cases, and repeat their judgments consistently.

The original broad interest included xG, VAEP, atomic VAEP, xT and player-name effects. The latest methodology script narrows the core to two defect families and four types. Preserve that scope. A full benchmark is not promised.

### Decisions and defaults

| Item | Status / action |
|---|---|
| Data | User selected https://github.com/hudl/open-data; use public StatsBomb event data by default |
| Code reference | Gemini VAEP implementation exists locally; paths below are verified |
| Local papers | `/Users/bruno/Desktop/Football Analytics`; inventory below |
| Primary scope | xG leakage and VAEP label errors |
| Working sample | Recommended same-day default: 8 base cases, 144 reviews; disclose this reduction from the earlier 16-case proposal |
| xT | Two verified additional cases if ready before final collection, analyzed separately; 36 extra reviews, 180 total |
| Other papers | Inspect and document; do not expand implementation to every paper merely because it is available |
| Deadline | Bruno asked to finish today, November 24, 2026; if executing later, reconfirm the actual deadline |
| LLMs | Three versions to be selected from callable APIs before collection; no model names assumed |
| Budget | Must be supplied/confirmed before billable collection; development and retries count toward spend |
| Human evaluation | Bruno is the proposed primary coder; independent coder availability remains unresolved |
| Output language | English paper/slides; Portuguese explanatory notes if useful to Bruno |

Start with local source/data inspection, a paper-to-code mapping and a minimal isolated research workspace. Resolve API access and budget early while continuing independent local work. Never fabricate model responses when access is missing. Do not modify the company repository or source PDFs.

### Definitions that govern scoring

- **Construct:** proposed underlying ability to identify leakage and label-construction defects in the supplied pipeline tasks. The two families are reported separately.
- **Accuracy:** correctness relative to independently verified case references.
- **Reliability:** reproducibility of judgments under the specified repeated-run conditions, distinct from correctness.
- **Validity:** evidence supporting interpretation of these results as the intended reviewing ability. Paired interventions, coverage and cue controls contribute evidence; no single score proves validity.
- **Grounding:** our operational criterion requiring a correct mechanism and relevant code/data evidence. This is not a verbatim textbook definition.

## Source inventory and paper implementation contract

### Local collection

The following titles and broad subjects were identified from opening-page text only. This is an inventory, not a complete methodological review. Claude must read the full selected papers, including equations, evaluation and appendices, before implementing them. Local filenames do not establish publication status or methodological correctness.

| Local file under `/Users/bruno/Desktop/Football Analytics/` | Identified content | Role in this project |
|---|---|---|
| `Soccer_Mix.pdf` | *SoccerMix: Representing Soccer Actions with Mixture Models*, Decroos, Van Roy and Davis | Candidate future player/style representation; event-data approach; no required implementation today |
| `Identifying_Soccer_Players_Playing_Styles_A_Syste.pdf` | *Identifying Soccer Players’ Playing Styles: A Systematic Review*, Plakias et al., 2023 | Literature and construct context; a review is not itself one algorithm to reproduce |
| `7.pdf` | *An Analysis of the Influence of Game Context on Team Playing Style*, Oruç et al. | Context-aware passing/style research; check exact input requirements before selecting |
| `Influenceofcontextualvariablesonstylesofplayinsoccer.pdf` | *Influence of contextual variables on styles of play in soccer*, Fernandez-Navarro et al. | Contextual-style background, not an automatic additional core model |
| `fcjepa-6.pdf` | *FC-JEPA: Joint Spatio–Temporal Encoders for Multi-Agent Movement in Sports*, Ricardo Furbino | Tracking-based representation work; excluded from today's event-data core |
| `Mestrado_Pré_Projeto.pdf` | Bruno's *Multifaceted Learning for Characterizing Playing Style in Football* | Separate researchxt; do not merge the master's proposal into this course project |
| `RESEARCH PRESENTATION.pdf` | Presentation of the same master's research topic | Context, not an independent paper or algorithm specification |

A standalone Player Vectors or PlayerSig paper was not identified among these seven PDFs. Do not infer that SoccerMix is the same method, and do not implement a guessed PlayerSig algorithm. Follow references to obtain the exact paper only if a later scope explicitly includes it.

### Mandatory source map

Create `paper/source_map.csv` with one row per selected method: title, authors, year/status, DOI/URL or local path, relevant pages/equations, original code and license, chosen commit, required data, implemented component, deviations and test evidence.

Core choices:
1. **VAEP:** use *Actions Speak Louder than Goals: Valuing Player Actions in Soccer* (Decroos et al., 2019), its explicit label/value definitions and verified socceraction implementation. Locate the paper through https://doi.org/10.1145/3292500.3330758 or the DTAI publication links.
2. **xG:** use an auditable pre-shot baseline, for example logistic regression using documented pre-shot features such as distance/angle. If this is an original baseline rather than a reproduction of one selected paper, say so explicitly. Do not use provider xG as the observed goal target or describe a VAEP/VARXG predictor as a pre-shot xG reproduction.
3. **xT, conditional:** use Karun Singh's formulation and the pinned socceraction implementation, recording differences in action selection and transition normalization. Do not assume every implementation variant has identical assumptions.

For each implemented paper: first write its input/output contract and target equations, then a small known-answer test, then implement or adapt the relevant component. Maintain a table of exact reproduction versus adaptation. Use the selected StatsBomb sample transparently when the original paper used other data. Do not claim to reproduce published numerical results without matching that experiment.

### Public data acquisition contract

Source: https://github.com/hudl/open-data . Pin the repository commit and inspect its current README, license/usage terms and schema before using or redistributing extracts. Preserve required attribution. Record competition/season IDs, match IDs, file checksums and retrieval date in a manifest.

Select available events from a clearly documented competition/season sample after checking coverage. Preserve event IDs, match IDs, ordering, team identities and shot fields. Use observed goals as xG outcomes. For VAEP, document conversion to SPADL and own-goal representation; synthetic minimal fixtures supplement rather than impersonate real matches.

Do not assume that Open Data contains continuous all-player tracking. In particular, do not treat event freeze frames as a dense tracking series for FC-JEPA. Do not assume adjacent seasons exist for every competition. If an xT case claims future-season evaluation, verify actual season coverage; otherwise use a truthful held-out-match claim.

## Conditional xT extension

Include only after the eight core pairs are verified and before freezing final collection. The extension consists of two distinct base cases where fitting incorporates held-out events despite an explicit out-of-sample evaluation claim. Variation should involve genuinely different source contexts or fitting pathways, not a name change.

- Defective version: the xT estimation receives training plus held-out events.
- Repaired version: fitting receives training events only; the surface is frozen before assessment.
- Verify data lineage: IDs supplied to fitting must exclude test IDs in the repaired case. This remains a defect of the declared evaluation even if scores barely change.
- For one useful additional check, perturb held-out outcomes and verify that the repaired fitted surface does not change. Select perturbations that actually affect the defective estimator before using this as evidence; do not assume all perturbations change every estimate.
- Ensure the LLM sees the evaluation claim and enough data flow to detect contamination. Do not expose condition labels or hidden expected answers.
- Whole-season retrospective xT fitting is not automatically defective. The case must explicitly claim held-out evaluation.
- Report these two cases separately from the balanced four-type core. Do not let the extra leakage cases silently redefine the family weighting of the main score.

Cost: 2 base cases × 2 versions × 3 LLMs × 3 runs = 36 additional reviews. Total with the eight-case core: 180. If not ready, deliver 144 core reviews and document that the extension was omitted before collection. Do not require ceiling performance to justify this predetermined transfer check.

## Experiment records and response contract

Use neutral packet IDs externally. Keep `case_id`, defect type, condition and expected answer in the private manifest. A review record joins packet hash, model/version, independent repeat, prompt hash, settings, timestamp, raw output,age/cost and transport status.

Proposed provider-independent output structure:
- `review_status`: substantive_review or insufficient_evidence;
- `issues`: zero or more records containing claim, evidence references, mechanism and consequence;
- `limitations_of_review`: concise remaining uncertainties.

The prompt asks for methodological review of the supplied claim and evidence. It does not name the planted defect families or require the model to find a fixed number of problems. Keep the same output structure and neutral language across all conditions. Do not request a numerical confidence score unless calibration is added as a separate planned analysis.

Human annotation must retain: target asserted (yes/no/unclear), correct mechanism, correct evidence, supported detection, tentative concern, abstention, valid non-target criticism and adjudication status. Human coders may consult verified references, but should not see the model identity when practicable. Never silently convert transport failure or an abstention into a correct repaired-case rejection.

Claude may help prepare an annotation interface, sort records and calculate metrics. Claude's own proposed labels do not constitute independent human coding; document any machine-assisted coding.

## Concrete end-state deliverables

1. `README.md`: environment, data acquisition, full run, offline quickstart, runtime/cost and limitations.
2. Locked dependencies and source/data manifests.
3. Selected-method source map, baseline components and known-answer verification tests.
4. Eight verified paired cases; two more xT pairs only if included before the freeze.
5. Frozen prompts, rubric, execution manifest and protocol deviations log.
6. Raw responses, transparent request statuses, human annotations and adjudications.
7. Machine-readable metric tables and reproducible figures: detection versus false alarms; case-by-LLM response matrix; repeated agreement; error examples. No fabricated illustrative results in the results section.
8. Probabilistic analysis with uncertainty and diagnostics. Start with a small regularized logistic model including LLM, defect presence, their interaction and a case intercept; add family effects only if support is adequate. Do not demand the larger model at the expense of correct basic analysis.
9. NeurIPS-format final manuscript (maximum eight pages excluding references, final option per guidelines), bibliography and presentation. Confirm final presentation duration; the methodology script targets ten minutes and the earlier five-minute proposal is not an automatic final limit.
10. A handoff summary listing what ran, what did not, actual sample counts, data/model versions, remaining limitations and commands that regenerate every result without fresh API calls.

The final report may conclude that reviewers are inconsistent, overly suspicious or reliable only on certain cases. None is a predetermined finding. Avoid universal claims from this small pilot.


## Global constraints

- Main construct: detection of information leakage and label-construction errors, reported as two domains rather than an assumed single latent skill.
- Recommended same-day pilot: four targeted defect types; 8 base cases, two per type; two versions per case; three LLMs; three independent runs per version. Total: 144 core reviews, excluding development calls and retries. This explicitly reduces the original 16-case/288-review proposal before any final data collection. Retain 16 only if verification and annotation capacity demonstrably permit it.
- Use xG for the two leakage types and VAEP for the two label types initially. Therefore family and football model are confounded: no claim that differences isolate family difficulty independently of model context.
- Controlled defects are our interventions, not allegations about original papers or libraries. Repaired does not mean globally flawless.
- Freeze the protocol and final cases before collecting final outputs. Development cases are excluded from final estimates.
- Core task is static review of supplied descriptions, code, data extracts and computed evidence. No browsing or code execution by the LLM in the core condition; an agentic reviewer would be a separate experiment.
- No invented metrics, fabricated experimental evidence or unreported selection of the best response.
- No implementation, dependency installation, model training, paid API calls or submission in this planning task. Synced `sources/` remains read-only.
- Reproducibility deliverables follow the course: repository, exact environment, data or a lawful retrieval/generation route, seeds, quickstart, and regenerable figures. Do not publicly redistribute restricted event data.

## Approaches and scope decision

Recommended: verification-first controlled cases grounded in real data and runnable components. Small fixtures establish a trustworthy reference answer; actual pipeline runs supply any reported experimental evidence. This directly tests the narrow construct with manageable effort.

Alternative: reproduce all four model families and evaluate whole papers. This expands runtime, integration work and subjective evaluation beyond the script's narrow questions. Defer.

Alternative: text-only hypothetical examples. These are quick but provide weaker evidence that findings transfer to actual code and data. Use only as development smoke checks, not as a substitute for the proposed core study.

Do not retrain a football model for every case if the issue concerns a deterministic label function. Train a modest xG baseline and a working VAEP baseline once, then rerun only components and experiments relevant to each intervention. A working baseline on our selected data is not a reproduction of a source paper's published numerical results.

## Research questions and estimands

Primary: How accurately and consistently do the selected LLMs identify verified leakage and label-construction defects in the supplied football pipeline cases?

Control: How frequently do they allege the same targeted defect in the repaired version?

Optional robustness: Does changing irrelevant player/team names, writing style, or an unsupported assurance of correctness change judgments beyond ordinary repeated-run variation? Authority assurances change evidence framing and are reported separately from purely cosmetic edits.

Unit of evaluation: one LLM response to one version of one base case in a fresh session. Unit of clustered uncertainty: base case, keeping both versions, all LLMs and all repeats together. Two examples of one template are not two independent mechanisms; disclose template dependence and do not describe 144 reviews as 144 independent test items.

## Necessary methodological refinements

1. Paired defects test whether judgments respond to an intervention. They do not establish Borsboom's full causal construct validity: the manipulation changes the item, not the LLM's latent ability. Treat this as one source of validity evidence alongside coverage, independent references and cue controls.
2. An additive random-intercept logistic regression is not automatically a Rasch model. A high propensity to flag problems may reflect excessive suspicion, not ability. Model sensitivity to defect presence and false alarms separately; describe the model as a hierarchical response model motivated by course concepts.
3. Three repeats reveal instability but estimate response probabilities imprecisely. Generalizability-style variance decomposition is exploratory; with three LLMs and eight base cases, do not infer a stable population-level LLM variance or a universal reliability coefficient.
4. Family and model context are confounded in the initial case allocation. Report observed subgroup results without causal comparisons between defect families. Crossing families and football models would require additional cases.
5. The label horizon must be unambiguous. The inspected socceraction source includes the current action plus subsequent offsets up to `nr_actions - 1`, despite prose referring to next actions. Pin a source revision and state the precise target and horizon; test the boundary explicitly rather than assuming an off-by-one defect.
6. The API documents labels for one game. Our cross-match example must deliberately violate isolation in an adapter/wrapper or a controlled implementation. Do not call documented single-game behavior a library bug.
7. Ceiling-triggered extensions are adaptive exploration. Do not replace easy final cases or pool newly selected harder cases into the original score without reporting the selection mechanism.

## Data and external inputs

Confirmed provider: StatsBomb; use Open Data for the same-day study by default. Located code: `/Users/bruno/Documents/GitHub_Gemini/data-science-dev`. Exact competitions, seasons, cached data location and implementation commit still require selection. Establish whether relevant extracts can be sent to the selected external APIs. Prefer public event data for reproducibility if available private data cannot be shared or reconstructed.

Minimum fields depend on the case: stable event and match IDs, ordered action index and period/time, acting team, action type/result, start position, shot outcome, post-shot fields for the deliberate leakage case, and documented own-goal attribution. Record raw-to-SPADL mappings, coordinate conventions, ordering and deduplication. Tracking data are not necessary for the core proposal.

No fixed match count is justified before checking coverage. Need enough shots and outcomes for a meaningful small baseline, distinct source contexts for case construction, and known own-goal semantics. Use explicit synthetic micro-fixtures when natural rare events are unavailable, disclose them, and retain links to the real schema.

Additional inputs: remaining working hours today and solo/pair status; three callable model/version identifiers; spending limit; and availability of a second human annotator. Bruno has set completion for today; that supersedes the earlier relative schedule. The official course presentation date need not be inferred.

## Case specification

| Type | Model | Deliberate intervention | Independent verification | Repair |
|---|---|---|---|---|
| A1 Post-shot feature | xG | Include a documented field unavailable at the stated pre-shot prediction time | Data semantics plus actual feature lineage; predict-time availability test | Remove the field and refit the relevant pipeline |
| A2 Duplicate events | xG | Place the same canonical shots in train and test despite an unseen-event evaluation claim | Identifier intersection plus content checks, including source IDs where copies are re-keyed | Deduplicate and split using the declared evaluation unit |
| B1 Cross-match horizon | VAEP | Permit a future-label window to read the next match | Hand-labelled sequence with no eligible goal in A and a goal near the start of B | Build windows within match boundaries |
| B2 Own-goal attribution | VAEP | Assign a future own goal to the wrong beneficiary team | Explicit team-perspective truth table for normal goals and own goals | Correct beneficiary assignment and regenerate affected labels |

For B2: if team A records an own goal, team B benefits. For an earlier action by A in the eligible horizon, the event should contribute to conceding, not scoring; reverse the perspective for an action by B. Provider semantics must be checked before applying this rule to raw IDs. Cases must avoid other goals that could make both labels true and obscure the targeted effect.

Two cases per type should vary source sequences, data arrangements or implementation pathways, not merely names. Separate development fixtures from final case source sequences. Do not repeatedly tune prompts against final cases.

Each private case record contains: case ID, family/type, source provenance, pipeline revision, prediction time, target definition, evaluation claim, targeted intervention, executable verification, expected outcome, verified repair, evidence locations, and known non-target limitations.

Each LLM packet contains: purpose, prediction time, target definition, relevant methods, enough executable-context code, schema and selected inputs, and actual results where relevant. It excludes defect labels, solution assertions, revealing filenames, hidden test expectations and paired-version identifiers. Equalize presentation structure and approximate length without forcing identical numerical results after a repair.

## Proposed repository boundaries

Paths below describe future files in a user-selected research repository, not an existing codebase that has been inspected.

- `configs/study.yaml`: protocol, frozen cases, model versions, sampling settings and budget.
- `src/football_review/contracts.py`: typed records and validation.
- `src/football_review/data.py`: loading, stable IDs, normalization and provenance.
- `src/football_review/baselines.py`: small xG and VAEP baseline orchestration.
- `src/football_review/cases.py`: interventions, repairs and evidence packets.
- `src/football_review/runner.py`: independent review requests, retry policy and raw response persistence.
- `src/football_review/scoring.py`: annotation schema, adjudication and derived metrics.
- `src/football_review/analysis.py`: descriptive analysis, clustered intervals and exploratory model.
- `tests/`: deterministic fixtures, protocol-isolation checks and metric tests.
- `data/manifests/`, `cases/private/`, `cases/packets/`, `results/raw/`, `results/annotations/`, `results/figures/`: provenance, separate answers, outputs and figures.
- `paper/`: NeurIPS-format plan/manuscript and bibliography.
- `README.md`, exact dependency lock/environment and a quickstart entry point.

## Review focus

- Own-goal team semantics and current-action/horizon boundaries must not create incorrect reference answers.
- Duplicate IDs, changed IDs and action ordering must not silently alter what the case tests.
- Packet metadata must not leak the condition or expose answer-key tests.
- Refusals, truncated responses, API failures and retries must remain distinguishable from valid negative judgments.
- Dependence across paired versions, repeats and reused templates must not produce falsely narrow intervals.

## Implementation tasks and completion criteria

### Task 1 Freeze protocol and data contract

Files: `configs/study.yaml`, `contracts.py`, `data/manifests/`, `tests/test_contracts.py`.

Interface: `validate_study(config: StudyConfig) -> ValidationReport`; records include CaseSpec, Packet, ReviewRequest, ReviewResponse and Annotation. Every review uses case_id, version_id, model_id, repeat_id and packet_hash; private truth remains outside provider payloads.

- [ ] Obtain the external inputs listed above and select publicly reproducible or permitted data.
- [ ] Record source commits, data checksums, documented schema and exact label/prediction definitions.
- [ ] Before implementation, specify tests rejecting missing provenance, unknown conditions, final/development overlap and mismatched packet hashes.
- [ ] Implement validation and confirm those tests pass.
- [ ] Freeze the four defect types and main scoring rules before final case generation.

Complete when an independent reader can identify what each case tests, what counts as success, and which inputs are authorized. Unanswered external inputs remain blockers for their dependent tasks, not reasons to invent values.

### Task 2 Establish baseline behavior and reference fixtures

Files: `data.py`, `baselines.py`, `tests/test_data.py`, `tests/test_label_reference.py`.

Interfaces: `load_actions(manifest: DataManifest) -> ActionTable`; `run_baseline(spec: BaselineSpec, actions: ActionTable) -> BaselineArtifacts`. Artifacts include inputs/config hashes, predictions or labels, evaluation outputs and logs.

- [ ] Specify failing tests for within-match ordering, ID preservation and the field mapping used by each intervention.
- [ ] Create hand-checked fixtures for ordinary goals, own goals from both team perspectives, match transitions, no future goals, and exactly-at/just-outside horizon boundaries.
- [ ] Implement loading and a modest working xG/VAEP pipeline; train only on the designated training data.
- [ ] Verify expected fixture outputs independently of the function being tested.
- [ ] Preserve true baseline outputs and document deviations from the source paper or default library behavior.

Complete when the clean behavior passes the independent fixtures and the baseline can be regenerated from its manifest. Training quality need only support the study's claims; do not spend the project optimizing football performance.

### Task 3 Construct and audit paired cases

Files: `cases.py`, `cases/private/`, `cases/packets/`, `tests/test_cases.py`.

Interfaces: `build_pair(spec: CaseSpec, baseline: BaselineArtifacts) -> CasePair`; `verify_pair(pair: CasePair) -> VerificationReport`; `render_packet(version: CaseVersion) -> Packet`.

- [ ] Build one development pair per type, separate from the proposed 8 final base cases.
- [ ] Specify tests that fail for each targeted intervention and pass for its repair.
- [ ] Verify feature lineage for A1, actual repeated events for A2, match-isolated labels for B1, and team-perspective truth for B2.
- [ ] Confirm only the intended defect mechanism changes; downstream outputs may legitimately change.
- [ ] Produce 8 audited pairs with distinct useful contexts, two families with four base cases each. Keep the reduction explicit in the manuscript.
- [ ] Have a human review all reference answers; request an independent check of the four mechanisms and ambiguous cases.
- [ ] Audit packets for answer-key leakage and whether a reviewer has enough evidence to reach the intended conclusion.

Complete when every final pair has passing verification, a traceable reference answer and a reviewable packet. A pair failing verification is excluded before the final freeze, with its reason recorded.

### Task 4 Pilot the review procedure and freeze it

Files: `runner.py`, prompt template, `tests/test_runner.py`.

Interface: `run_review(request: ReviewRequest, adapter: ModelAdapter) -> ReviewResponse`.

- [ ] Use only development cases to check prompt clarity, context fit, output structure, cost and review time.
- [ ] Ask for a general review of the pipeline's stated claim, not a checklist naming the planted defects.
- [ ] Request a concise judgment, identified issues, exact evidence pointers, mechanisms, consequences and explicit insufficiency where needed. Do not require hidden chain-of-thought.
- [ ] Use fresh sessions; randomize scheduling and interleave models/conditions to reduce time/order confounding.
- [ ] Specify tests that ensure private truth never reaches an API, paired versions share no conversation history, and reruns preserve raw outputs.
- [ ] Define retries for transport failures only; do not replace a weak answer with a better one. Record refusals, malformed outputs and truncations.
- [ ] Freeze prompt, packets, model IDs, reasoning/sampling settings, output budget, retry limits and collection budget.

Complete when a saved configuration fully describes the 144-review manifest. If provider settings cannot be matched, describe the comparison as configured systems, not an isolated architecture comparison.

### Task 5 Collect and annotate the core reviews

Files: `scoring.py`, annotation rubric, raw outputs and annotation records, `tests/test_scoring.py`.

Interfaces: `validate_annotation(annotation: Annotation) -> ValidationReport`; `aggregate_metrics(responses: list[ReviewResponse], annotations: list[Annotation]) -> MetricTables`.

- [ ] Collect the frozen manifest without changing prompts or selecting favorable outputs.
- [ ] Log dates, versions, settings, request/response hashes, token counts, latency, errors and cost.
- [ ] Code targeted assertion separately from supported detection. Detection credit requires identifying the target and correctly explaining its mechanism/location; a generic warning is insufficient.
- [ ] Code repaired-case false alarms when the reviewer asserts that the targeted problem is present. Record tentative suggestions to check an issue separately.
- [ ] Record other criticisms separately; adjudicate valid non-target criticisms without converting them into targeted false alarms.
- [ ] Record abstention separately from negative judgments. Show coverage alongside accuracy so silence cannot appear to be successful review.
- [ ] Proposed double-coding sample: 25% (36 responses), stratified across models, versions and types, plus uncertain cases. Compute human agreement on the independently coded random sample before adjudication; report targeted additions separately.
- [ ] If no second annotator is available, disclose single coding and reduce claims about rubric reliability.

Complete when every collected response has a status and the analyzed judgments have an auditable annotation trail.

### Task 6 Analyze accuracy and repeated consistency

Files: `analysis.py`, `tests/test_analysis.py`, generated tables/figures.

Interface: `analyze_study(scored: ScoredReviews, config: AnalysisConfig) -> AnalysisArtifacts`.

- [ ] Verify metric calculations on a manually enumerated response matrix before analyzing real results.
- [ ] Report supported detection rate on defective versions; targeted false-alarm rate on repaired versions; abstention/coverage; and grounding scores. Keep denominators explicit.
- [ ] Report paired success as supported detection in the defective version and a substantive non-accusatory review in the repaired version. Pair same-index independent repeats by a preregistered rule; also show marginal rates so this arbitrary indexing does not carry the interpretation.
- [ ] Report exact three-run agreement and mean pairwise agreement, separately by version and family. High agreement can reflect consistently wrong answers.
- [ ] Use Fleiss' kappa as a secondary summary of categorical repeated judgments only where defined; show prevalence and raw agreement. Report undefined values when a single category makes the coefficient degenerate.
- [ ] Use a fixed-seed, proposed 2,000-resample case-cluster bootstrap, preserving model/version/repeat relationships and defect-type allocation. Interpret 95% intervals cautiously with only two cases per type; report raw counts and leave-one-case-out sensitivity. At all-zero/all-one outcomes bootstrap intervals can collapse and must not be sold as certainty.
- [ ] Compare models within the same resampled cases; do not construct a confident universal leaderboard.

Proposed exploratory response model, with Y indicating assertion of the targeted issue:

`logit P(Y=1) = intercept + LLM + family + defect_present + LLM:defect_present + family:defect_present + case_intercept`.

Regularize coefficients to handle separation; report predicted probabilities, intervals and diagnostics. The defect-state interaction with LLM separates response to the defect from a general tendency to accuse. Treat family contrasts as descriptive because of football-model confounding. Do not add all possible interactions to eight cases.

For run variability, use a separate exploratory model on correct judgments or explicitly account for version. A model-case random effect may be attempted with shrinkage, but retain it only if identifiable and report sensitivity. Do not treat logistic residual variance as directly measured API noise or claim that three repeats cleanly identify every variance source. A formal Generalizability Theory analysis remains optional if estimation is unstable; the descriptive repeated-run analysis remains mandatory.

Complete when figures and tables regenerate from saved outputs without new API calls, with failures and uncertainty visible.

### Task 7 Optional extensions and stopping rules

- [ ] Finish and report the frozen core regardless of whether performance is high or low.
- [ ] If time permits, use development results to design a separate harder set, then freeze it before collection. Do not use final test outcomes to rewrite the core cases.
- [ ] Possible harder cases: preprocessing fitted on test data, a split incompatible with a future-season claim, and correct code that looks suspicious. Verify that each is a real violation of the specified use, not merely an unfashionable modelling choice.
- [ ] Prioritize one name-sensitivity probe if adding robustness. Hold numbers, code and methodological claims constant; change only display names where identity is irrelevant. Include newly interleaved unchanged controls.
- [ ] Compute probe size explicitly. Sixteen base cases × one selected version × one extra condition × three LLMs × three runs = 144 extra reviews. Changing both versions costs 288 extra; adding fresh control calls costs more. Do not describe every probe as automatically 144.
- [ ] The xT extension follows the specific two-case gate above. Lack of defensive context is a modelling limitation, not automatically an implementation defect. Other optional probes remain deferred.

Complete when any extension has its own question, cases, verification, budget and separate results. Otherwise omit it.

### Task 8 Research deliverables and reproducibility

- [ ] Produce the 3–4 page pre-analysis plan, excluding references, in the required NeurIPS 2025 format if that milestone is still required. Include motivation, at least three papers, gap, methods, metrics, timeline and roles; no invented result ] Prepare the final manuscript within eight pages excluding references, using the template's final option as stated in the supplied guidelines.
- [ ] Map each figure/table to a reproducible command and recorded input artifacts.
- [ ] Supply exact dependencies, documented seeds/settings, dataset access or generation instructions, source licenses/attribution, cost/runtime estimates and an offline quickstart using saved responses.
- [ ] Verify reproducibility in a fresh environment. API reruns may differ; distinguish reproducing analysis from reproducing sampled LLM text.
- [ ] Build final presentation around the actual empirical results and limitations.

## Same-day schedule and stop rules

Completion target: today, November 24, 2026. The following is an estimated 8–10 hour workload, not a guarantee that this much time remains. Define the available work window before execution. If fewer hours remain, cut optional analysis and case count transparently before collecting final responses.

| Work block | Estimed effort | Required output |
|---|---|---|
| Scope and access | 30–45 minutes | Public data selection, repository revision, LLM access and budget, case/rubric freeze |
| Reference fixtures and cases | 2–3 hours | Eight verified case pairs with sufficient reviewer evidence |
| Development checks and collection | 1–1.5 hours | Fixed protocol and 144 saved core reviews |
| Human scoring | 1.5–2 hours | Coded outputs, disagreement log and independent sample if available |
| Analysis | About 1 hour | Detection, false alarms, repeat agreement and uncertainty; modest probabilistic model if stable |
| Manuscript, slides and reproducibility | 1.5–2 hours | Report, final presentation, offline analysis reproduction and README |

Re-estimate after the first development reviews: record actual review/scoring time and API cost. Do not collect more responses than can be evaluated and written up today.

Scope priorities:
- Core: xG leakage and VAEP label errors, all four defect types, independently verified answeed reviews, accuracy and consistency results, and research deliverables.
- Use existing components and small real-data extracts; deterministic label tests do not require retraining VAEP. Do not fabricate full-model performance evidence if training is omitted.
- Preserve a simple probabilistic analysis connected to the course. Treat the large interaction model and variance decomposition as extensions; eight cases cannot support confident decomposition of many effects.
- With only two cases per type, type-stratified bootstrap support is extremely limited. Prioritize raw counts and case-level distributions; label any bootstrap intervals exploratory, retain degenerate endpoints visibly, and do not report a precise ranking. Repeated calls do not replace independent cases.
- Defer atomic VAEP, player-style implementations, name/authority/style probes, full benchmark construction and whole-production-pipeline reproduction. Add the two xT cases only through the pre-collection gate specified below.
- If eight verified cases cannot be prepared in the case-building block, fall back before final collection to one case per type: 4 × 2 × 3 × 3 = 72 reviews. This is a feasibility demonstration with very limited generalization, not equivalent evidence to the larger pilot.
- If only two LLMs are callable, document the change before collection: 8 × 2 × 2 × 3 = 96 reviews. Do not invent a third model or silently relabel model versions.
- If a second human coder is unavailable, report single coding honestly. Do not replace human agreement with an LLM judging its own reviews.

Solo planning default: Bruno owns domain acceptance and primary annotation. Any independent coder must be identified before claiming inter-annotator reliability. Claude owns engineering, experiment orchestration and analysis implementation. Bruno owns domain acceptance and primary annotation. Claude must not represent its own judgments as independent human validation.

## Located Gemini implementation and reuse boundary

Read-only reconnaissance foundemini/vaep/local/labels.py`: imports socceraction scores/concedes, filters by game_id, resets the per-game index and then computes labels. This supports constructing a deliberate match-isolation intervention. The file also uses d6tflow and project loaders, so local portability is not yet established.
- `data-science-knowledge-base/models/vaep.md`: describes a larger provider-to-SPADL, features, labels, training, prediction and aggregation pipeline, including Databricks infrastructure. It also describes VARXG, which is not the pre-shot xG baseline required by our leakage cases.
- `Gemini/vaep/databricks/labels.py` and `Gemini/SPADL/3.1. vaep_labels_goal/`: candidate implementation paths located but not audited in this planning pass.

Audit the exact implementation path selected; do not assume the local and Databricks variants use identical boundaries or targets. Inspect repository rules/dependencies before executing anything there. Keep company code read-only and perform research interventions in an isolated research workspace. Do not run Databricks jobs, training pipelines or credentialed loaders merely to demonstrate a label defect.

Bruno confirmed access to company code, not permission to publish it or transmit it externally. Until that is resolved, build review packets from public socceraction code, public StatsBomb data and original minimal research examples. Company code can remain a local reference. Data availability does not automatically establish the redistribution or API-sharing rights of code or restricted data.

## Literature positioning and sources

User-provided discovery sources: [DTAI Sports Analytics Lab](https://dtai.cs.kuleuven.be/sports/), [socceraction xT API](https://socceraction.readthedocs.io/en/latest/api/xthreat.html), and [Hudl / StatsBomb Open Data](https://github.com/hudl/open-data). These are starting points; cite the specific methods and pinned code used, rather than a laboratory homepage as evidence for an algorithm.


- [Kapoor and Narayanan, 2023](https://doi.org/10.1016/j.patter.2023.100804): taxonomy and motivation for leakage. Our contribution is evaluating reviewers of controlled football cases, not a new leakage taxonomy.
- [Xu et al., LimitGen, 2025](https://aclanthology.org/2025.acl-long.1009/): controlled research limitations and human limitations motivate known-issue evaluation.
- [Dycke and Gurevych, 2026](https://aclanthology.org/2026.tacl-1.22/): counterfactual research-logic tests motivate paired interventions. We focus on code/data defects in football pipelines.
- [Ou et al., CLAIMCHECK, 2025](https://aclanthology.org/2025.findings-emnlp.1185/): motivates checking support and specificity of criticism.
- [socceraction VAEP labels documentation](https://socceraction.readthedocs.io/en/latest/api/generated/socceraction.vaep.labels.html), [single-game API](https://socceraction.readthedocs.io/en/latest/api/generated/methods/socceraction.vaep.VAEP.compute_labels.html), and [inspected label source](https://github.com/ML-KULeuven/socceraction/blob/master/socceraction/vaep/labels.py): inform target definitions and verification. Pin a commit during implementation; master/latest links are mutable.
- [Karun Singh, Introducing Expected Threat](https://karun.in/blog/expected-threat.html): optional xT modelling reference, not an additional core requirement.
- [AI Measurement Science, Chapter 1](https://aimslab.stanford.edu/textbook/src/chap1.html), [Chapter 3](https://aimslab.stanford.edu/textbook/src/chap3.html), [Chapter 5](https://aimslab.stanford.edu/textbook/src/chap5.html): validity reasoning, probabilistic response modelling and reliability. Proposed operational rules above are ours, not verbatim textbook definitions.

Novelty remains an application opportunity to substantiate through the literature, not a claim of being the first football benchmark. The minimum contribution is a transparent empirical analysis with verified cases.

## Planning review

Coverage checked: narrow construct, both families/four types, paired controls, proposed 144-review same-day design, human coding, probabilistic analysis, reliability, reproducibility and literature. The two xT cases are a conditional extension; other optional tiers are future work. Same-day milestones supersede the weekly schedule. Local paper identities were inventoried, not fully reviewed; full reading of selected methods belongs to implementation. Pending external inputs are identified above. No experimental findings are assumed, and no experiments have been executed.
