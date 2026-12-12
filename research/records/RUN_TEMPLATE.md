# Run record — <run-id>

Copy to `research/records/<run-id>.md`. Use English and replace placeholders. Keep identifying data and full local logs in private storage. Record missing measurements explicitly.

## Question and controls

- Purpose, hypothesis, comparison, controlled variables and success criterion
- Applicable course release, evaluation protocol, split version and frozen test boundary
- Start and end with timezone, operator, platform and allocation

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
- T1–T4 candidate, selected and rejected counts, unavailable contexts, QA IDs, failure reasons and distribution shifts
- Media decode, provenance, split leakage, sampling coverage, export hashes, preflight and geometry checks
- AI assistance by tool, model, role, task, outputs used, corrections and verification
- Separate human review coverage, decisions, unresolved cases and review record
- Measured results and uncertainty, failure diagnostics, interpretation, alternatives and next action
- Independent reviewer findings, fixes, recheck outcome and release decision
