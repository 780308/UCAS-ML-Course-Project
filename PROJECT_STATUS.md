# Project status

Updated 2026-12-16, Asia/Shanghai. Read this file with [AGENTS.md](AGENTS.md). Update it when verified facts or decisions change. Cite dated records for results and keep historical measurements separate from current availability.

## Current action · 2026-12-16 · Phase 4

**Preparation only.** [A/B/C protocol](research/ANSWER_CORRECTION.md) · [Release inputs](research/configs/answer_correction.json) · [Run and report note](research/records/20261216-answer-correction-prep-01.md#report-note) · [Synthetic checks](research/records/20261216-answer-correction-prep-01.csv). The new `research/viewer-answer-correction` branch starts from the verified audit at `948d30b`. It isolates preparation for the training comparison from the completed diagnostic work on `research/venice-4090-pilot`.

- A is the unmodified base. B and C start independently from the same initialization. Only the training answer may differ. Compare C minus B in percentage points on identical held-out questions. If no answers change on the eligible formal rows, the correction effect is unidentifiable.
- The rehearsal used eight generated clips, two temporary packages, synthetic receipts and mock predictions. All 122 study tests, 31 selected pipeline tests and two Gemini package tests passed. No model, training job, new route, private audit input or formal data split was used. The code does not include a training command.
- **Next decision.** Keep the development audit closed. Recheck the teacher release before choosing a model, paired budget, sampling or evaluation settings. Reconcile independent source groups and verify actual loader inputs and supervision before any formal run. The real-data adapter, matched execution evidence and human-reviewed holdout remain pending.

<a id="current-action--2026-12-15--phase-3"></a>
<a id="current-action--2026-12-16--phase-3"></a>

## Development evidence · 2026-12-16 · Phase 3

Both r01 events extend [Venice 02](research/records/20261212-venice-02.md) from `5230b96` on `research/venice-4090-pilot`. The instructor revision is unchanged. Chiang Mai is a single development group shared by the two studies. Keep all derivatives out of formal evaluation.

- **Viewer-relative audit.** [Original freeze](research/records/20261215-viewer-audit-01.md) · [Locked return and PC M12 update](research/records/20261215-viewer-audit-01-r02.md#pc-m12-report-note) · [Aggregate counts](research/records/20261215-viewer-audit-01-r02.csv). One human reviewer judged all ten Chiang Mai items answerable. With the images, questions and choices fixed, five initial answers were retained and five changed. No rewrites or unresolved items. The lock was verified for the whole sheet. Individual timestamps were incomplete. AI checks count separately.
- **Instructor replication.** [Run and PC M12 note](research/records/20261215-chiangmai-01.md#pc-m12-report-note--r01) · [Frames](research/records/20261215-chiangmai-01-frames.csv) · [Stages](research/records/20261215-chiangmai-01-stages.csv). One 30 s call on RTX 4090 number 7 yielded 2/0/10/1 rows across T1–T4. All 13 replayed. One vehicle pair supplied both distances. All 42 T2 candidates failed reference checks. Neither sign had a credible track, leaving static false motion unmeasured. GPU released. Human review 0/13. Preserve these rows for diagnostics only.
- **Decision.** Stop expanding this development audit under the [original rule](research/records/20261215-viewer-audit-01.md#pc-m12-report-note--r01). The single-route result establishes feasibility only. Keep the remaining two routes unfilled and the packet private. Carry the result into PC M12. Before any formal comparison, check actual loader coverage and freeze matched inputs on separate sources. Keep instructor T2 separate. No new acquisition, training or private transfer is underway.

## Course and baseline

- **Goal** — Study annotation quality, construction and selection of spatial Video-QA training data under matched fine-tuning and evaluation conditions. Use the course pedestrian-view task. The student reports Zhang Tong's UCAS Machine Learning grading weights as 10% proposal, 20% report, 30% presentation and 40% final examination.
- **Latest checked and used teacher revision** — [mingrui-wu/main at ec26c02](https://github.com/mingrui-wu/UCAS-ML-Course-Project/commit/ec26c02abfe30bec18208610210369c81e43fae5), full SHA `ec26c02abfe30bec18208610210369c81e43fae5`. Rechecked on 2026-12-16 against public HEAD. The lab reported matching `main` and personal `origin/main` at inspection. The PC confirmed its separate instructor checkout at this revision. Its personal clone tracks only `origin/research/venice-4090-pilot`. The PC review branch `pc/venice-01-review` starts at `5fc5df1`. Check each host's working tree and revision before reconciling updates.
- **Published** — [Release checklist](readme.md) lines 9–21 and 52–77, [annotation](spatial_pipeline/README.md), [QA and export](spatial_pipeline/docs/spatial-qa.md) and [Gemini demo](gemini_demo/README.md). The newer repository supplies code that the early tutorial still marks as forthcoming.
- **Pending** — Source video package, validation data, test arrangements, final checkpoint specification, training configuration, budget, step count and definitive evaluation protocol. Recheck before committing to formal experiments.
- **Tutorial** — [PDF](ML_Course_Project_Tutorial.pdf) p. 1 specifies RGB video plus text and numerical or single-choice answers, planned public validation with answers and private testing by submitting weights. Page 2 shows time and text references without boxes, allows source, question, annotation and cleaning improvements, and specifies a common Qwen2.5-VL family, major settings and step budget. Page 3 covers the alternate topic route with prior TA consultation and the report for both tracks. Document the problem, processing, training, controlled comparisons, results and failure analysis.

## Evidence and boundaries

- **Research branch** — `research/venice-4090-pilot` packages the workspace, profiler, environment inventory and sanitized measurements. The [English branch guide](research/README.md) explains how to reproduce the pilot without the original host's private helpers. The course implementation and Gemini demo remain at the instructor revision.
- **Codex workspace** — Configured and verified on CLI 0.177.1. Fresh read-only sessions loaded the project instructions. All four named roles returned results with the configured model and effort. Independent re-review passed after corrections. Use a new conversation in this trusted checkout to pick up the project defaults.
- **Lab** — Eight RTX 4090 cards verified. The owner confirmed on 2026-12-12 that idle cards may be used in descending physical index order, starting at 7. Recheck immediately before use, respect existing scheduler allocations and bind only one card for the pilot. The owner assigned the Conda environment to home and weights and data to the private `/data/$USER/UCAS-ML-Course-Project/` tree. See the [initial workspace check](research/records/2026-12-12-workspace.md) and the [Venice pilot](research/records/20261212-venice-01.md). Other lab resources (eight RTX 5090s and a 6000 Pro host) are user-reported and unverified here.
- **Gemini** — The demo specifies `ml-course-llamafactory:20261104194308`, H20-8G-small and Qwen2.5-VL-3B-Instruct. Its two-step and one-epoch 4-bit QLoRA presets cap video at two frames. No formal training settings have been inferred from these examples. Keep the shared image unchanged.
- **Personal PC evidence** — The [PC audit and return protocol](research/records/20261212-venice-01-pc-review.md) reconciles the 2 December proposal, nine AI-reviewed questions from three sources, five endpoint rewrites and saved trainer states at 2 and 7 steps on synthetic data. The earlier pilot found zero answer-only corrections. Human decisions are still pending. Earlier sessions reported a working Gemini web terminal and no OpenSSH server in the course image. SSH was set aside. Platform access was not retested during this review.
- **Owner decisions** — Chinese conversation and English project files. The student confirmed `gpt-6.3-astra` with `xhigh` for both architecture and independent review on 2026-12-12. Use the lab for dataset construction, Gemini for formal training and evaluation, and the PC for human review and deliverables.

## Experiment publication · 2026-12-15

The owner authorized Git publication of sanitized results after every completed experiment. Follow the [publication procedure](AGENTS.md#publish-experiment-results) and [run template](research/records/RUN_TEMPLATE.md). This instruction supersedes the earlier kit's Git restriction for public summaries. Private review material, source media and datasets still require separate transfer approval.

The [owner’s research branch](https://github.com/780308/UCAS-ML-Course-Project/tree/research/venice-4090-pilot) at `5fc5df1` already contained the Venice 01 run and profiler. The replay and Venice 02 extend the same source group and baseline, so they continue that branch. The owner’s `main` matches instructor `ec26c02`. Codex prepared the public summaries and checked the Git history, measurements and publication scope. No new inference or training was performed for this update.

The public edition removes two item IDs and their labels from the original pilot report. Earlier Git history still contains them. Treat readers of that version as exposed for blind review and use fresh reviewers.

## Lab pilot completed on 2026-12-12

- The isolated `spatial-course` environment passed `pip check`, the teacher's setup, all four model imports and GPU attention with Python 3.12.16, torch 2.7.1+cu126, torchvision 0.22.1+cu126 and xformers 0.0.31. Verified 18 model files. The [pilot record](research/records/20261212-venice-01.md) documents the FFmpeg and DA3 fixes. All 155 tests passed including both real-input checks.
- One original Venice example clip, 29.996633 s at 1080p, ran on physical RTX 4090 number 7. The course call took 273.00 s, peak sampled device memory was 19.08 GiB and net output file growth was 732.68 MiB. SAM tracking took 177.12 s. See [stage data](research/records/20261212-venice-01-stages.csv). The process exited and released the device. Availability and storage must be rechecked next time. Personal quota remains unconfirmed.
- One completed clip, no failures or resumes, two rows in `$DATA/runs/20261212-venice-01/course-output/dataset/`. One T3 and one T4, no T1 or T2. The package passed decoding and Gemini preflight. Automated evidence checks passed. T3 is near the direction margin. Human review is pending. No fine-tuning or held-out evaluation occurred.

<a id="current-action--2026-12-12--venice-02"></a>

## Venice 02 · 2026-12-12

The owner approved the same-source follow-up. [Venice 02](research/records/20261212-venice-02.md) completed on one RTX 4090 using the first eligible disjoint window [0, 30) from the same source. The 29.996633 s input preserved all 150 tracking and 30 geometry samples. Only input and output locations changed in the resolved configuration. One new clip completed with no resume or failure. GPU 7 was released. [Stage CSV](research/records/20261212-venice-02-stages.csv) · [Frame comparison](research/records/20261212-venice-02-timeline.svg) · [Figure data](research/records/20261212-venice-02-timeline.csv)

- **Generation.** T1 produced 39 rows and T2 produced 18, up from zero in the first window. All 140 records passed reconstruction and local export checks. No population or training effect is implied.
- **Quality.** All T2 rows use the same three tracks and a canal viewpoint. One shared pixel collapsed a T1 distance. The 83 T3 rows include 35 apparent motions of one fixed dome and 32 waterway intervals. T4 failed path consistency. Keep this export diagnostic. No training release, human decisions or transfer. Human review remains 0/140 here and 0/2 for Venice 01.
- **Earlier plan, completed in Phase 3.** Verify and allocate a separate pedestrian route under the [same controlled protocol](research/records/20261212-venice-02.md#decision-and-next-experiment). Keep the proposal on viewer-relative positions and answer-only corrections separate from teacher T2. Both Venice windows and all derivatives belong to one development group. A new route needs a source and license check and fresh storage and GPU checks. Training and media transfer remain outside the scope of this diagnostic.
- **Report maintenance.** For each material design decision, run, failure or revision, append a dated report note using research/records/REPORT_NOTE_TEMPLATE.md and link it here. Use the [report template](research/records/REPORT_NOTE_TEMPLATE.md) with the [run template](research/records/RUN_TEMPLATE.md). Preserve predictions and prior revisions, including blocked or cancelled work.

<a id="current-action--2026-12-12--venice-01"></a>

## Venice 01 replay · historical authorization and evidence

**Earlier authorization and order.** The same-source step below has since been authorized and completed. Prepare review materials locally only. Transfer requires separate approval. If a new run is approved, try a disjoint 30 s segment of the same source before an independent route.

Steps 1 and 3 of the historical PC plan below are superseded. The [M09 lab replay r01](research/records/2026-12-12-venice-01-replay-r01.md) completed on CPU. The expected manifest, retained input, export and two timed QA records matched. The [frame ledger](research/records/2026-12-12-venice-01-replay-r01.md#frame-ledger) confirms six frames with two usable references and no frame with three. All six surviving T1 pairs shared mask pixels. All 102 T2 role assignments failed reference checks. These are same-clip results.

**Prior handoff.** Only the sanitized r01 note was returned in the conversation for PC M09. The two motion rows remain diagnostic. A local anonymous packet and separate evidence are ready, with human review 0/2. Require fresh independent reviewers and locked responses before reveal. T3 clears the rejection band by only 0.526°. At replay time the static control and actual training frame coverage were missing. Venice 02 later supplied a static control for its own window. Keep the viewer-relative answer-correction proposal separate. See the [controlled follow-up](research/records/2026-12-12-venice-01-replay-r01.md#decision-and-follow-up) for the selection rule and checks before any new run. No further perception, new clip, GPU job, training, external transfer or Git publication is authorized by this kit.

## Historical PC review of 5fc5df1 · earlier plan only

The [12 December review](research/records/20261212-venice-01-pc-review.md) independently checked the committed stage arithmetic, teacher code and public-source RGB for [60, 90) s. The private re-encode, QA metadata, raw telemetry and actual training frames still need lab-side reconciliation. Retain both rows for diagnostics. The measured output rate would exceed the launch-time free space for an hour of comparable video.

1. **Lab, CPU only** — Run the read-only manifest and visible-track check in the review. Verify the inferred histogram and return the two exact questions with unmarked media privately. Inspect anchor eligibility, name collisions, overlapping masks and a static-object control before more inference.
2. **PC** — Lock independent answers on the sampled RGB before revealing labels. Return decisions keyed by version, QA ID, media and prompt hashes. Keep rewrites distinct from answer corrections. Record missing evidence and prior answer exposure.
3. **Next lab run** — Recheck storage and allocation, then test one independent 30 s source with co-visible, distinguishable objects and a fixed reference. Retain per-task rejection counts and visibility evidence.
4. **Study design** — The current proposal compares initial and corrected answers on identical viewer-relative questions. The development audit checks feasibility. Separately verify and freeze the eligible formal training rows before choosing a comparison. If answers differ, run matched B/C fine-tunes. Only if those formal sets coincide, fine-tune once on the common data and compare against the base. In that case the correction effect cannot be estimated. Keep the decision open until verification. A random-versus-filtered study changes selection and remains a separate candidate. Recheck the official protocol before Gemini training.
