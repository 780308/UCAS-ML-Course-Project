# Run record and reproduction · 20261231-course-04-r15-01

## Scope and version boundary

Course 04 r15-1.0 is a training-side method and engineering run. Its decision is whether an unchanged baseline and a candidate-binding method are ready for a paired trial, with controlled footage and a reliable input path. The [registration](protocol.md) was frozen on 31 December 2026 at 15:09:02 Asia/Shanghai, after starting at 15:05:09. The target was two hours. The four-hour cap included review, with optional launch cutoff at 18:05:09 and a substantive compute stop at 18:35:09. See the [outcome](REPORT.md), [resource log](resources.csv) and [stage table](stages.csv). The three lines ran concurrently.

The instructor default branch was verified as [main at 6d4537e](https://github.com/mingrui-wu/UCAS-ML-Course-Project/commit/6d4537e3f816eb92e941a938a8d62a515fa4deb1). Course instructions follow the [current README](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/readme.md#L41-L95), the course tutorial pp. 1–3, the annotation guide, the pinned generator and teacher evaluator. The working teacher pipeline matched the pinned tree. The authenticated kit supplied the current README, training and evaluation interfaces. No instructor file changed.

The operator started on `research/viewer-answer-correction` at `ce61b5a482673605a683f1fd1a427b0791c1d993` with earlier local-only work. The original status, patch, untracked inventory, prior control hashes and dated implementation locks were recorded privately. This SHA identifies the parent, not a version containing all run code. The new branch `research/evidence-based-data-construction` starts at that same verified owner commit. Its different hypothesis and upstream generation intervention justify a separate branch. A second worktree isolates the release from pending local-only studies and the original index. The publication commit follows execution.

### Environment and assets

- Lab RTX 4090 host, driver 570.169, dedicated `spatial-course` Python 3.12.16, Torch 2.7.1+cu126, Torchvision 0.22.1+cu126, xFormers 0.0.31, Transformers 4.57.6, NumPy 1.26.4 and PyAV 16.0.1. Imports and `pip check` passed. No system changes. Initial checks found about 740 GiB available on the data volume and 467 GiB available RAM. Per-user quota information was unavailable. No scheduler allocation variable or command was detected. The owner permits accessible idle lab cards. No process belonging to another user was altered.
- Model inventory verification covered 18 local files. The model revisions in the original installation manifest were Qwen2.5-VL-7B-Instruct `cc594898`, SAM 3.1 Multiplex `616acbee`, MoGe-2 ViT-L `39c4d5e9` and DA3 Nested Giant Large 1.1 `b2359bdf`. Installed SAM source `931158ed` and DA3 source `3d835ec1`. Local hashes establish continuity with previously approved assets. Retain the earlier license and per-file provenance limits. No new license grant or redistribution is implied.
- The two intervention registrations are [SAM recovery](recovery-protocol.md) and the [CPU device amendment](cpu-amendment.md). A [conditional timeout rule](timeout-contingency.md) was recorded in progress before any semantic response was opened. An independent reviewer checked the fallback gates in advance. The scoring entry requires a complete successful CPU branch or the sole authorized GPU fallback with a timely start, valid idle and release evidence and successful launcher status.
- All private runs used `umask 077`. Historical archives, control and verification receipts, raw logs, source identities, video and QA mappings, model returns, packet contents, clicks and keys stay private. The public code includes the [tracker trace](../../src/course_r15_sam.py), [candidate repair](../../src/course_r15_repair.py), [loader probe](../../src/course_r15_loader.py) and [portable policy snapshot](../../src/course_r15_reference.py). The data-specific launch, source admission and scoring adapters require the controlled checkout. The public snapshot exposes the already-admitted scoring and QA components without access credentials or dataset manifests.

## Ordered execution

Use the repository root unless a command below specifies otherwise. The named variables denote a new private run, version-checked prior runs, the authenticated kit and private data storage. Files under a completed run are never an output destination. Code pins, cache receipts and the guarded wrappers are mandatory for a real execution. The following commands summarize the recorded entry points. They do not authorize another run.

```bash
umask 077
export PYTHONPATH="$PWD/research/src:$PWD/spatial_pipeline/src"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
git status --short --branch
git remote -v
git ls-remote --symref https://github.com/mingrui-wu/UCAS-ML-Course-Project.git HEAD
(cd "$KIT" && sha256sum --strict -c SHA256SUMS)
python -m pip check
```

### A · Existing admitted development clip

Verify the prior source lock, full development cache, panel source and eight evaluation images. Use the original prompt, scene, mask, numbered proposals and chronological nearby observations on the candidate sheet. No answer, prior decision or historical feedback enters the request. Show the anchor, available displacements of six frames and available one-Hz observations up to 60 source frames either side. Require at least two context views with both sides where possible. Greedy generation uses a single beam, seed 0, no sampling and at most 220 new tokens. Keep the original processor and one response per candidate.

```bash
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r15_verify.py prepare
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r15_localize.py prepare
# Two independent builder returns precede issuance to two other readers.
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r15_localize.py issue
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r15_localize.py lock
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r15_localize.py verify
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r15_endpoints.py
```

The first GPU admission saw an idle device on two probes. The third probe declined it. No semantic model ran on that attempt. Subsequent checks found no eligible GPU. The admission-only wait was closed before the CPU run. The original verified weights were loaded at native BF16, upcast to FP32 and used with scaled dot product attention and 16 intra-op threads. The GPU tracking branch remained independent. No tuning on returns.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 TOKENIZERS_PARALLELISM=false \
  timeout --kill-after=60s 4500s nice -n 8 python -u -B research/src/course_r15_cpu.py
```

On the CPU-only scoring path the private eligibility guard checks the sealed input and device receipts before calling `course_r15_verify.py bind`. The paired comparison uses `course_r15_method.py` with a fresh output tag. M0 uses the original teacher code and must replay D's 30 canonical records, including IDs, geometry, options and answers. M2 modifies only the two reference checks in a process-local copy of SHA-pinned teacher functions. Shared items must match exactly. Distinguish pre-reservoir, selected, exact distinct, time-qualified and distinct timed units. Timing follows the [registered definitions](protocol.md). T1 roles are unordered and T2 roles remain ordered. T3 keys include both in-window endpoints and the target. T4 is a whole-path control. Training exports are private diagnostic copies only.

The CPU-only branch completed 20 requests with exit 0 in 4,087.36 seconds. In-process duration was 4,078.23 seconds. The cold start and external guard account for the different timing scopes. No fallback process launched. The CPU device and precision differ from the normal GPU execution. Their output equivalence is unknown. After the eligibility receipt, the controlled commands were as follows.

```bash
export CUDA_VISIBLE_DEVICES=''
python -B "$R/A/score_guard.py"
python -B research/src/course_r15_method.py compare-01
python -B "$R/summarize_method.py" compare-01 evidence-method-01
python -B "$R/suppression_scope.py" compare-01 scope-01
# Post-lock descriptive check of simultaneous failure conditions
python -B "$R/overlap-audit.py"
```

Both private ShareGPT diagnostic exports passed the instructor preflight. The paired command took 12.46 seconds with a peak RSS of 190,744 KiB. The [first-failure counts](method.json) preserve the frozen method. The [additional overlap and scope checks](scope.json) describe its limitations. Neither triggered rescoring. A label of missing view and competition can apply to the same loss. The numeric suffixes on the overlap keys are binary indicators of those conditions in order.

### B · Source and supply rules

The [inventory and command](supply.md) and [external catalogue](sources.md) record provenance, reuse rules and limitations. The course-kit inventory was replicated independently. The rounded individual UrbanEgo durations sum to 7,692 s while the catalogue reports 7,691 s in total. No external footage was acquired. Neither value implies an eligible yield. The [five-position ledger](pilot.csv) keeps unknown quantities blank. All positions share the failed prerequisite. The six method sources were never staged.

### C · GPU and control

Use a separate fresh shard and process for every registered attempt. A UUID lock, three idle checks five seconds apart and a final check precede launch. Require no compute process, zero utilization and more than 23,500 MiB free. The isolated process sees one card as logical `cuda:0`. All three actual workers used the same physical card sequentially. Each worker's exit, device release, source, cache, grids and export are checked independently of the course status.

```bash
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r15_guard.py prepare replay-01 --mode replay
python -B research/src/course_r15_guard.py launch replay-01
# After the traced failure and the separately registered repair
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r15_guard.py prepare repair-01 --mode repair
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r15_guard.py prepare control-01 --mode control
bash "$R/wait.sh" repair-01 "$REPAIR_ADMISSION_CUTOFF"
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r15_accept.py repair-01
bash "$R/wait.sh" control-01 "$CONTROL_ADMISSION_CUTOFF"
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r15_accept.py control-01
# The final check above failed. Diagnose that refusal on CPU.
CUDA_VISIBLE_DEVICES='' timeout 600s python -B research/src/course_r15_control.py diagnostic-01
```

The protected driver uses an isolated child of the original course profiler from `spatial_pipeline/`. Each clip has 450 frames, 15 Hz, 1280 by 720, 30 seconds, PTS origin zero and 1/15360 time base with step 1024. Tracking is 5 Hz and geometry is 1 Hz. Five discovery views, up to eight prompts, direct fusion, QA seed 0 and a cap of 2,000 per task apply. A single-clip diagnostic and a future batch-wide reservoir have different denominators. The two workers with completed exports passed teacher ShareGPT preflight, complete decode and technical checks. The failed trace produced no accepted export. No accidental cache hit or automatic replacement occurred. The recovered and control shards each processed one newly staged copy of a previously registered source. No new study source was processed.

The [failure diagnosis](recovery.md) reports the unsuccessful exact control, repeatability limits and independent checks. Stages are nested. Their durations and memory peaks must not be summed. The timed process covers the guarded command. The driver includes admission, checkpoint and postprocessing. Device sampling is at 250 ms. The wall timestamps include other concurrent work. Peak RSS is the maximum reported by GNU time. Worker disk deltas are measured between the wrapper snapshots and exclude the later diagnostic copies. SAM reported model loader key notices during tracking. The geometry dependency emitted a missing optional rendering dependency warning. No 3D Gaussian rendering ran. The [loader report](loader.md) preserves the separate CPU proxy, unavailable formal preflight and first-course-instance command.

## Review and reproducibility

The owner-mandated roles were invoked. Project role configurations specify gpt-6.3-astra at xhigh for the architect and core reviewer and gpt-6.2-sol at high for source reading and xhigh for practice work. The course architect reviewed design, scheduling, timeout policy and the control refusal. Source readers traced course interfaces, version boundaries and installed DA3. Practice tutors implemented and tested the tracer, recovery, supply, combiner and loader, and separate fresh contexts handled visual keys and localization. Core reviewers independently checked source allocation, the visual locks, the trace transition, recovery, normal control refusal, pilot gating, the fallback, transfer safeguards, the portable snapshot and the loader. The primary integrated the work, operated the devices and owns the interpretation. AI review supplies development evidence only. There were no human judgments in this run.

The final method reviewer verified the CPU branch and source seals, independently recounted the dispositions and exports, and found that every loss had competition. A separate post-lock check confirmed the overlap and unchanged baseline binding set. No new inference, geometry or labels entered that check. The reviewer did not review raw media or independently infer the true metric distances or directions.

Important changes made during review included a spatial mask match before promotion, matching the public reverse observation times to native outputs, complete control receipts before any pilot, authentic local QA and release records for aggregation, and exact compatibility with three allowed relative legacy receipt entries. The strengthened loader refuses token-count, frame-grid, supervision, metadata and collator mismatches. The prospective transfer adapter requires verifiable view membership and explicit independent support for positives and exclusions. It blocks unresolved suppressed tracks. These checks did not change a completed response or relax a scoring rule.

```bash
export CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -B -m pytest -q -p no:cacheprovider --basetemp "$FRESH_TEST_DIR" \
  spatial_pipeline/tests/{test_course.py,test_spatial_qa.py} research/tests/test_course_r{12,13,14,15}_*.py
# Public checkout with the portable subset
python -B -m pytest -q -p no:cacheprovider --basetemp "$OTHER_FRESH_TEST_DIR" \
  spatial_pipeline/tests/{test_course.py,test_spatial_qa.py} \
  research/tests/test_course_r15_{reference,loader,sam,repair}.py
```

The combined local suite passed 247 tests, including the new multi-source and zero-output case. The isolated public checkout passed 63 tests. Each reported three warnings from the SAM dependency stack about deprecated imports and CUDA autocast disabled in CPU tests. The separately controlled device guard passed 14 cases. These suites overlap. The 74-test pilot, method, allocation and acceptance subset passed with the final gate. A synthetic reservoir retained 2,000 of 2,400 T2 rows and matched a separate replay. Synthetic preflight fixtures do not show real production yield. An earlier synthetic shuffle expectation and two malformed test expectations were corrected before final use. No production decisions changed.

## Closeout

A separate release reviewer checked the 35-path candidate, including all 22 files covered by its owner-edition checksum list, its 88 new relative links, the control interpretation and the prospective method handoff. The earlier release hold was resolved by excluding historical comparison counts from the owner edition, identifying the suppression gap, separating the removal and failure frames and distinguishing archive integrity reads from new media processing. The reviewer cleared the sanitized edition. This review did not establish the correctness of any model answer or inspect private media. Recompute checksums and run the standard-library audit after appending this note.

The experimental and independent review work closed at 18:05:14 Asia/Shanghai on 31 December 2026, after 3 h 0 min 5 s. The elapsed time includes the 68-minute CPU verification and concurrent engineering work. It exceeded the preferred two hours and stayed within the four-hour limit. Publication verification follows closeout. There was no training or yield pilot. All experimental GPU workers had already released their devices. The instructor main revision was rechecked at 18:04:50 and was unchanged.

From either edition's record directory, verify its own file set and reconcile the counts without data or model access.

```bash
sha256sum --strict -c SHA256SUMS
python -B recount.py
```


## Owner edition

Only the current run's generated decisions and QA flows, new localization outcomes, technical controls and source accounting are included here. The local research record additionally contains the comparison against prior private reference assessments and their conditional windows. Those comparisons, all private registrations, signed mappings and earlier local studies are excluded. Checksums describe this edition only.
