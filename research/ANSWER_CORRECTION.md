# A/B/C study of viewer-relative answer correction

Preparation r01 · 16 December 2026 · [course status](../PROJECT_STATUS.md) · [CPU rehearsal](records/20261216-answer-correction-prep-01.md) · [pending inputs](configs/answer_correction.json)

**Formal runs remain closed.** The CLI offers a status report and a disposable synthetic rehearsal. It contains no trainer, model inference, data acquisition or real-data import. Filling in the JSON cannot authorize training.

## Research question

Does changing only the supervision on supported viewer-relative questions improve accuracy on independent walks? Keep the viewer at the recorded camera. For the left/right task compare the midpoint of the target's visible horizontal extent with the corresponding midpoint of another object or the image midline. A two-time item asks for one ordered pair. Exclude ties, unclear identities and unsupported times under the same rule for both training arms. The instructor's [T2](../spatial_pipeline/src/spatial_pipeline/qa/templates.py#L8) changes the viewpoint and stays outside this task.

| Arm | Starting state | Training labels | Evaluation |
| --- | --- | --- | --- |
| A | Verified common base, no adapter | No training | The frozen independent holdout |
| B | Fresh clone of the same initial state as C | Original valid first choices on all retained items | Same holdout |
| C | Fresh clone of the same initial state as B | Adjudicated choices on exactly those items | Same holdout |

The primary comparison is C minus B. A measures the starting point. B minus A and C minus A are secondary. The [Chiang Mai audit](records/20261215-viewer-audit-01-r02.md#pc-m12-report-note) established that the labels can differ. It supplies no expectation for the size or sign of the training effect. Keep positive, negative and null outcomes.

## Course boundary and release checks

The [instructor release checklist](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/ec26c02abfe30bec18208610210369c81e43fae5/readme.md#L11-L19) and [training notice](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/ec26c02abfe30bec18208610210369c81e43fae5/readme.md#L67-L75) leave the final checkpoint, budget, configuration and evaluation pending. The [tutorial](../ML_Course_Project_Tutorial.pdf) pp. 1–3 covers RGB and text input, single-choice and numeric answers, shared model family and training conditions, and reporting. This paired study is a project proposal. Keep its score separate from the eventual course metric.

Before any real preparation or launch, record the applicable teacher announcement and revision. Reconcile the approved checkpoint and revision, available data and inclusion policy, sample budget, optimizer steps, compute limits, configuration, validation access and scoring rules. Resolve whether the budget permits two independent fine-tunes with equal per-arm budgets and three evaluations for each paired seed. Do not assume permission to double a total budget. If incompatible, stop and document the conflict before changing the design. The [demo](../gemini_demo/configs/qlora_smoke_8g.yaml) and [resolver](../gemini_demo/scripts/resolve_config.py#L39-L60) can cap frames, samples and steps. No demo preset supplies formal values.

## Freeze order

1. **Sources.** Before choosing questions or seeing model results, inventory licensed originals, source IDs, origin hashes, parent intervals, duplicate relationships and scene matches. Freeze connected components of common route, source or near-duplicate scene into one split. Assign separate formal train and held-out components. Reserve course validation and private test material according to release rules. Any tuning split must use additional independent components. Keep all Chiang Mai, Venice, Zurich Spiegelgasse, Sousse El Kobba and Mexico City Eje Central development material and derivatives out of every formal split. The [exclusion list](configs/answer_correction.json) covers known names, catalogue IDs and available digests. Manually reconcile aliases, visual near-duplicates, re-encodes and missing source identities before sign-off. A renamed or recoded walk can evade a string or byte check.
2. **Questions.** Freeze inclusion rules, version, IDs, original UTF-8 prompts, option order, queried times and video bytes. Specify quotas by route, one/two times and reference type before seeing first answers. Randomize option positions independently of model outputs. Check label-position imbalance and repetitions by object, clip and route. Keep all roles of the same item together. Never select examples based on which ones the labeler gets wrong.
3. **Rendering.** Pin the actual course processor, template, tokenizer, video decoder, sampling, crop, padding, resolution and frame cap. Record presentation timestamps relative to the first displayed image, frame indices, exact time base, dimensions, decoded and post-transform RGB hashes and any duplicate or padded positions. Check the named objects and times on the actual inputs. A repeated padding frame supplies no new evidence. Require identical training inputs across B/C and identical evaluation inputs across A/B/C. Check again after packaging. Reject or revise unsupported items before freezing both training arms. Preserve old IDs and assign child IDs to revisions. Do not infer coverage from the demo or the pilot's simulated sampling.
4. **Initial labels.** Lock one labeler checkpoint and version, processor, prompt, seed, decoding and parser before the first call. Keep the labeler independent of evaluation answers. Record one original output per item, parse failures and receipt hashes privately. Freeze all first labels before opening any human return. Do not repeat a query to obtain a preferred answer.
5. **Human decisions.** On the identical unmarked representation, record prior exposure, answerability, choice, evidence times and reason. Lock the response file with a reviewer code, timezone-aware timestamp, SHA-256 and separate receipt before revealing any initial choice. Reconcile by version, ID, exact question and ordered media hashes. Record disagreements and decision authority. For the holdout, use two independent human reviewers blind to predictions and resolve disagreements before model scoring. Keep the adjudicated reference key away from training and inference. AI checks are supplementary.
6. **Common selection.** Include all supported retained answers (K) and answer-only changes (C). Both arms omit rewrites or exclusions (X) and unresolved or invalid cases (U). Record counts and reasons, including dropped inputs. Here C in a verdict denotes a changed answer. Arm C includes both K and C. Apply any budget selection once, in a frozen answer-independent order. Recompute the retained and changed counts on the actual selected set. If no rows survive, stop. If the eligible answers are identical, the correction effect is unidentifiable. At most one future common training run can be compared with A. If a planned change vanishes through truncation or caching, invalidate the comparison and diagnose the discrepancy.

## Training parity and execution evidence

The [contract](src/correction_contract.py) forms both projections from a single ordered ledger. B uses the initial choice. C uses the final choice. For every row the only permitted payload difference is `messages[1].content`. The exact set of differences must equal the selected change IDs. Keep the ordered ID mapping and digests separately. Neither reviewer metadata nor held-out answers belong in the model input. Use one `<video>` placeholder, one relative video path, one user message and one assistant letter. Use the [instructor ShareGPT writer](../spatial_pipeline/src/spatial_pipeline/qa/llamafactory.py#L13-L31) directly. The [canonical validator](../spatial_pipeline/src/spatial_pipeline/qa/dataset.py#L70-L88) restricts task names and answers to the instructor tasks.

| Control | Required verification in a later authorized run |
| --- | --- |
| Base and initialization | Verify the base files, processor and precision. Freeze the initial trainable tensors, adapter initialization and RNG states. Restore independently in B and C. Never initialize C from B. |
| Resolved settings | Compare every effective setting after overrides. Allow location changes only for verified equivalent input roots and fresh output, log and cache paths. Bind the effective template, optimizer, schedule, learning rate, warm-up, batch size, accumulation, distributed layout, seed and budget. |
| Input and tokenization | Compare ordered IDs, byte hashes, option order, actual sampled frames, token prefixes, supervision masks and supervised lengths. Disable label-dependent packing or demonstrate identical grouping and truncation. Decode the actual supervised tokens for each arm. Check for stale caches and missing answer tokens. |
| Consumed order | Freeze the sampler schedule before training. Capture each exposure in optimizer-step, microbatch, rank and sample order, including repeats. Match the full sequence to the plan. Compare actual steps, effective batch, dropped rows and retained corrections. A static file diff alone cannot verify this. |
| Isolation and endpoints | Use independent fresh processes, destinations and label caches. Keep all other conditions equal. Freeze a common endpoint policy before training, normally the prescribed final step. Record actual state, interruption and resume history, checkpoint hashes, wall time and memory. Never choose checkpoints on held-out scores. |

If repeated seeds are permitted, predeclare them, pair each B/C run by seed and report every pair. The common base A has no fine-tuning step. Evaluate it with the same processor, precision policy, rendering, instructions, option order, decoding limits, seed policy and parser as the trained arms.

## Paired scoring

Freeze the reference key, prediction format and decoder before inference. A record identifies the arm, model, ordered holdout and decoding settings. Join predictions by ID and exact input digest. Reject missing, extra, duplicate or stale rows before scoring any arm. A recorded null or invalid answer counts as incorrect and is tallied separately. A missing record indicates an incomplete run. After stripping surrounding whitespace, accept only one applicable uppercase option letter. Both times in an ordered question must match. Count each question once.

For each arm, accuracy is the number of correct questions divided by the full number of paired questions N. The project metric in percentage points is

```text
delta_correction_pp = 100 * (accuracy_C - accuracy_B)
                    = 100 * (B_wrong_C_right - B_right_C_wrong) / N
```

Report all four paired counts, invalid counts, denominators, A/B/C accuracies, primary and secondary differences, overall and by route. The pooled estimate weights questions equally. Small route counts limit generalization. Avoid treating adjacent questions as independent observations. If sufficient independent routes and seeds become available, prespecify uncertainty analysis using paired route resampling and report seed variation separately. Keep formal course scores in a separate table.

## CPU rehearsal

From the repository root, use the existing course environment with the local pipeline installed. Use a private temporary directory on a volume with space. The rehearsal writes disposable synthetic media and deletes its temporary directory on exit.

```bash
conda activate spatial-course
umask 077
export CUDA_VISIBLE_DEVICES=''
python -B research/src/answer_correction.py status
python -B research/src/answer_correction.py rehearse
python -B -m pytest -p no:cacheprovider -q research/tests
```

The [rehearsal](src/answer_correction.py) generates eight artificial clips. It uses the actual course serializer and [static preflight](../gemini_demo/scripts/preflight.py#L7-L31) for both temporary packages. It separately inspects media bytes, full decoding, input order and registry fields. Mock labels, traces, reviewer receipts, checkpoints and prediction envelopes exercise the data checks and [paired arithmetic](src/paired_score.py). The two-frame, integer-millisecond fixture has no standing as a formal sampler. Its counts, schedule and simulated predictions are software test cases.

## Interfaces for a future adapter

These are in-memory Python interfaces. No external manifests are accepted by the CLI. Keep any later evidence private. SHA-256 digests over structured values use sorted JSON keys, UTF-8, compact separators, finite numbers and original array order. Raw files use exact byte digests. Compare digests to independently frozen receipts at the relevant stage.

| Interface | Evidence to supply |
| --- | --- |
| `validate_inputs` | Ordered items with version, ID, task, split, canonical route, source, connected scene group, source and video digests, stem, ordered options, times and samples. Each fixture sample holds a relative time and RGB digest. Extend the adapter for actual rational timestamps and padding. |
| `training_pair`, `project`, `verify_pair` | Matching input and decision digests, one judgment per training ID, valid initial and final choices on K/C, lock digest, then both actual exported arrays. The returned order binds training IDs to rows. |
| `control_digest`, `check_execution` | A precommitted plan digest and separate B/C controls and ordered exposure traces. Bind each actual rendered input to its frozen item. Only the decoded supervised choice is removed when comparing the common controls. Validate it against that arm first. |
| `evaluate`, `score` | Frozen holdout prompts, separately locked gold, base identity, trusted model map and decoding digest, plus three complete prediction envelopes. The pure scorer handles arithmetic after provenance checks. |

A supplied digest cannot prove its provenance. The rehearsal simulates receipts and execution traces. A formal adapter must obtain them from the real split review, two independent holdout reviews, actual data loader, trainer and evaluation process. Require updated course evidence, privacy checks and independent technical review before real use. See [the validation record](records/20261216-answer-correction-prep-01.md) for tested boundaries.
