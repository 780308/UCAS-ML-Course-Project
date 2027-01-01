# Run record — <run-id>

Copy to `research/records/<run-id>.md`. Use English and replace placeholders. Keep identifying data and full local logs in private storage. Record missing measurements explicitly.

## Question and controls

- Direct delivery objective from [AGENTS.md](../../AGENTS.md), tangible output, next decision and acceptance criteria
- Time and compute budget, stopping rule and fallback, including time reserved for independent review
- Training-side development or independent comparison, related groups, disclosure and release status

- Purpose, hypothesis, comparison, controlled variables and success criterion
- Applicable course release, evaluation protocol, split version and frozen test boundary
- Start and end with timezone, operator, platform and allocation

## Model comparisons and feedback

Use only the relevant fields from the [validation plan](../DATA_CONSTRUCTION.md#validation-and-feedback). Omit this section for unrelated work.

- **Before inspection.** Identify the development check or E0–E3 state, comparator, data versions, single intervention, fixed factors and unavoidable differences. Record the freeze time, prior validation exposure, expected effect, primary metric, regression checks, resource limit and stopping rule.
- **For grouped development checks.** Record source groups, links across clips, independent reference evidence and the rule learned within each training fold. Report each held-out group separately. Identify any limitation on independence.
- **For formal fits.** Verify a fresh start from the course base, 1,000 distinct supervised rows used once, actual updates, loader inputs and fixed configuration. Record source and row overlap, task balance, evidence reuse and separate annotation and training costs.
- **For validation.** Record the official scorer version, private output receipts, ID coverage and reconciliation of per-item and task scores. Report T1 MRA changes and signed errors, T2–T4 paired transitions and confusions, invalid outputs and concentration by video. Publish only sanitized aggregates.
- **For a feedback decision.** Record the observed pattern, competing explanations, training-side test and evidence, proposed change and reason to stop or proceed. Disclose every choice influenced by public results and the independent evidence still needed.

## Reproduction

- Teacher SHA, personal Git SHA, dirty diff or patch digest, configuration path and hash
- Environment or image tag, Python, framework, CUDA wheel/runtime, driver and package lock
- Checkpoint IDs, revisions and hashes, dataset versions, source hashes, licenses and ordered input IDs
- Working directory, input/output locations, log paths, parameters, seeds, sample limits, actual frame sampling and training budget
- Exact commands and relevant environment variables with credentials removed

```bash
# Paste the commands actually executed here.
```

## Measurements and review

| Stage | GPU and peak VRAM | Wall time | Storage change | Exit status and evidence |
| --- | --- | --- | --- | --- |
| <stage> | | | | |

- Input failures, duplicate sources, skipped reasons, completed clips, resumed subset, failed clips and retries
- Distinct clip hashes, excluded clips, all parent sources and intervals, manifest reconciliation and cross-split matches
- T1–T4 candidate, selected and rejected counts, unavailable contexts, QA ID reconciliation, failure reasons and distribution shifts. Keep item-level keys and labels private.
- Media decode, provenance, split leakage, sampling coverage, export hashes, preflight and geometry checks
- AI assistance by tool, model, role, task, outputs used, corrections and verification
- Separate human review coverage, decisions, unresolved cases and review record
- Measured results and uncertainty, failure diagnostics, interpretation, alternatives and next action
- Independent reviewer findings, fixes, recheck outcome and release decision

## Publication

- Identify the related study, parent commit, selected research branch and reason to reuse or create it.
- Link the sanitized record, report note and aggregate evidence in `PROJECT_STATUS.md`. Record limitations and keep raw artifacts private.
- Follow [Publish experiment results](../../AGENTS.md#publish-experiment-results) after each experiment. Return the verified remote commit and links in the delivery message. Keep the original run SHA in this record.
