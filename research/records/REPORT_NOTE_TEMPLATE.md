# Report note for a decision or experiment

Use one section per material event. Append it to a dated English record in `research/records/`. Keep the full experimental setup and commands in the run record based on `RUN_TEMPLATE.md`. For a design decision without a run, link the rationale or source instead. Remove instructions and replace the prompts below. Mark unavailable items explicitly. Never put private locations, raw media, identifying information, complete logs or per-question answers here.

## <event ID> · <short title> · <revision>

- **Identity** — Date, time zone, platform, event ID, revision and parent ID. Use a stable source key such as `lab4090 / 20261212-venice-01-replay / r01`. Link to PC note M09 for the first Venice replay. Give new results a new revision or ID and link to the previous prediction. Do not overwrite an earlier hypothesis.
- **State and destination** — Planned, measured, partial, blocked, cancelled, inferred or corrected. Choose one report section from task, data construction, training setup or results and analysis.
- **Question and rationale** — What made us reconsider the previous approach? What alternatives did we consider, and why did we choose this check?
- **Prediction and comparison** — Record the expected outcome and what would contradict it before inspection when possible. Label retrospective explanations. State the variable changed, controls, split boundary, excluded cases and decision rule. For a replay, identify what is being held fixed.
- **Provenance** — Run or decision ID, original teacher SHA, actual checkout and changes, config and input manifest digests, script version, model and seed when relevant. Link to the sanitized record and exact section or table.
- **Observation** — State only what was checked. Give counts with units and denominators, failures and unexpected or null results. For matched evaluations include improvements and regressions on the same items. Do not fill missing results with predictions.
- **Training evidence, when relevant** — Link the [model comparison](../DATA_CONSTRUCTION.md#validation-and-feedback) and identify the comparator, actual budget and changed data policy. Separate annotation yield, before/after scores, matched data effects and exploratory feedback. Report task-level gains and losses, invalid outputs and video concentration. State which decisions used public results and whether training-side evidence supported the proposed cause.
- **Interpretation and limits** — Which explanations remain possible? What did this rule out? Distinguish measured, inferred, independently reviewed and still unknown. Explain any deviation from the plan.
- **Decision and next test** — Which action changed because of this result? Give the smallest follow-up, its control and the condition for proceeding or stopping.
- **Report sentence** — Write one defensible English sentence, preserving uncertainty and sample scope. Suggest a table or figure with an evidence link and permitted use if useful.
- **Review and AI assistance** — Human review status, coverage and prior answer exposure. Identify tools and roles used, work retained, verification, corrections and unresolved review items.
- **PC handoff** — Give the sanitized record path, revision, parent note and specific open request. Return this filled section in the current conversation. Omit any private appendix.

### Venice 01 only

Include this updated scope in the note and the current action in PROJECT_STATUS.md, even if the optional historical patch was skipped. Prepare review materials locally only. Transfer requires separate approval. If a new run is approved, try a disjoint 30 s segment of the same source before an independent route.

For the CPU replay, include package and patch disposition, manifest match, separate input check, T1/T2 counts and units, visible and usable-reference histograms, evidence for or against the six-frame prediction, limits of the tracking evidence, T3/T4 checks and review readiness. Separate checks done by the script from manual inspection. Report missing inputs as blockers. Future experiments should replace this checklist with their own decision criteria.
