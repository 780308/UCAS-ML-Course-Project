# Build interruption and CPU verification

The frozen source order has five positions. Two completed, one encountered a technical failure and two were blocked by the preceding failure. The last complete prefix is the entire scope of the downstream evidence audit. The five-input batch has no final selection. The 105 prefix rows cannot be combined with any later or older dataset in this run.

## Execution ledger

Local times are Asia/Shanghai, UTC+08:00, on 2026-12-30. The run began at 13:22:53. The prospective registration was sealed at 13:32:47. The input and operator receipts were checked from both the repository root and the course working directory.

| Frozen position | Guard start | Worker release | Guard end | Acceptance | Fresh process | Exit |
| --- | --- | --- | --- | --- | ---: | ---: |
| V01 | 13:33:58 | 13:38:05 | 13:38:11 | 13:38:36 | 1 | 0 |
| V02 | 13:39:02 | 13:43:03 | 13:43:16 | 13:43:44 | 1 | 0 |
| V03 | 13:43:58 | 13:46:59 | 13:47:00 | Failed | 1 | 1 |
| V04 | Unstarted | — | — | Blocked | 0 | — |
| V05 | Unstarted | — | — | Blocked | 0 | — |

The two accepted snapshots passed the course package preflight and complete cache checks. V01 had 1,537 cached files, 1,293 masks and 262 geometry observations. V02 had 988 files, 744 masks and 149 geometry observations. Each had 150 tracking samples and 30 geometry frames. Both clips met the complete decode clock and all eight image checks. The third attempt reused both accepted caches, then stopped inside the new worker before any new export. The previous two-input export remained byte-identical to the signed second snapshot. No partial artifact from V03 entered QA. The failed attempt produced 501 mask files before the interruption and never produced a completed perception receipt. Its log, partial tree, configuration, failure summary and GPU release were preserved separately. The parent propagated the exception before appending a third clip result. The resource table counts that failed worker explicitly even though the teacher summary lists only the two resumed clips.

## Failure diagnosis and stop decision

The reverse call in [the teacher SAM wrapper](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/spatial_pipeline/src/spatial_pipeline/modules/sam31.py#L186-L200) failed after resetting the session, reapplying the text prompt and starting propagation. The installed SAM package was 0.1.0 from 931158ed160467ef343b345a2e7d6a413d61ac45. Its [multiplex propagation](https://github.com/facebookresearch/sam3/blob/931158ed160467ef343b345a2e7d6a413d61ac45/sam3/model/sam3_multiplex_base.py#L1747-L1763) skips empty object sets. The [failing check](https://github.com/facebookresearch/sam3/blob/931158ed160467ef343b345a2e7d6a413d61ac45/sam3/model/video_tracking_multiplex_demo.py#L3411-L3414) raises the no-points error when the internal dictionary of conditioning outputs is empty. Object removal shortly before this failure is a plausible mechanism. The exact state transition was not logged. There is no evidence of a missing user prompt, out-of-memory failure or a corrected transient fault. No change to the prompt, tracking direction, model, environment or selection was made. No replacement, repeated perception or later GPU launch was authorized by the unresolved failure.

The guarded worker releases all reported no compute process, zero utilization and 24,076 MiB free. A following device sample after the failure still reported 31% utilization with 17 MiB used. A separate subsequent query at 13:48:29 again showed zero utilization, no compute process and 24,076 MiB free. No further worker was started. The three guarded commands took 688.19 s in total. The sum of their monitored allocated disk deltas was 844,886,016 bytes. This excludes staging, separate acceptance snapshots, review media and CPU verification. See [resources](resources.csv), [stages](stages.csv) and [stage totals](stage_totals.csv). Worker and prefix times are nested. The device peak includes the whole GPU. Framework peaks refer to the worker. Missing readings are left blank.

## Recovery and test record

The frozen failure branch preserved all positions and closes the gate for a five-input comparison. A separate destination copied the two approved caches and their source files into a fresh private tree. All cache bytes matched, CUDA visibility was empty, the clip entry required an authenticated hit before processing and both the launch path and parent perception were barred. The CPU-only reconstruction completed in 23.83 s, with two verified hits, no launches and identical bytes for every export file. The structural package preflight passed again. The accepted second snapshot is the diagnostic source. No incomplete prefix is promoted to a complete five-input result.

The following command record uses the same private aliases as the [methods](methods.md). R is the controlled run, P the separate prefix-verification area and A the final partial-audit operators. All commands require the matching committed inputs, environment and tool versions. Work on new output paths only.

```bash
# From the repository root, with the isolated environment active
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$REPO/research/src:$REPO/spatial_pipeline/src:$R/scripts"
export TMPDIR="$R/tmp" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
(cd spatial_pipeline && RUN="$P" CFG="$P/course.yaml" OUT="$P/course-output" \
  python -u -B "$P/scripts/cpu.py")
(cd spatial_pipeline && python -m pytest -q -p no:cacheprovider \
  tests/test_course.py tests/test_spatial_qa.py \
  ../research/tests/test_course_evidence.py ../research/tests/test_profile_course_isolated.py \
  ../research/tests/test_profile_course_gc.py ../research/tests/test_course_r09_grid.py \
  ../research/tests/test_course_r09_tracking.py "$R"/scripts/test_r11_*.py \
  "$R/audit/test_cap.py" "$A/test_approval.py" --basetemp="$R/synthetic/release-suite-01")
cd "$A"
python -u secure.py make first
# All first-stage visual packets must be independently reviewed here
python secure.py check first
python secure.py seal first
python -u secure.py make second
# All film reviews must be completed here
# The interrupted second film had no submitted judgements
python handover.py commit
python handover.py offer
# Compare only sealed visual records and questions in a separate namespace
python handover.py merge
python secure.py check second
python secure.py seal second
python reconcile.py
python -u inspect_locked.py "$NUMERIC"
python -u mask_views.py "$PANELS"
python cases.py create "$CASES" "$NUMERIC" "$PANELS"
# Technical inspection of every row is required here
python cases.py merge "$CASES"
# Initial assessment and revised post-lock assessment have separate destinations
python classify.py "$NUMERIC" "$CASES/combined.json" "$INITIAL_DECISIONS"
python resolve_edge.py 1 "$REVIEW_RATIONALE"
python classify.py "$NUMERIC" "$D/assessment-02/review.json" "$DECISIONS"
python final_handoff.py "$DELIVERY" "$DECISIONS" "$NUMERIC"
python reproduction.py "$DELIVERY" "$DECISIONS" "$NUMERIC"
```

The final combined suite passed 214 tests in 19.17 s. This includes 143 course and research regressions, 49 synthetic operator, counting and technical tests, a direct five-input teacher reservoir test with a one-item cap, and 21 final isolated transport and decision tests. The suite covers order and quarantine, unexpected cache states, failures, true empty output, sampled-out inputs, time endpoints, frame 449, disconnected intervals, identity swaps, missing masks, ordered roles, duplicates and conflicts, early access, corrupted locks, mutually exclusive grades, unknown and zero supply and the 66/67 boundary. The basic offline recount also ran on a synthetic fixture with missing rows and no bracketing pair. The final recount includes additional checks on the empirical union counts.

During setup an old operator receipt check used the wrong directory for two relative paths. Rechecking from the repository root resolved both. A syntax error in the private adapter generator was fixed before it generated any executable operator. The original source order file named the CSV digest ambiguously, so an addendum bound the ZIP and inventory separately before launch. Independent review corrected the empty exit-code test, added signed device and technical receipts and strengthened packet completeness and decision checks. A synthetic fixture initially miscounted two disjoint inclusive windows by one file. The explicit 61 + 46 source frames plus nine sheets passed. Earlier versions and failed checks were retained privately. These changes did not depend on QA results.

The isolated image reader returned large PNG files through a terminal output limit. The initial failed display trials did not count as inspection. The reviewer restarted the sequence with lossless chunks of up to 600,000 base64 characters, reconstructed the original PNG in memory and visually inspected it. The original second-clip context used this transport from the start and reopened an image omitted from a display batch. It confirmed 30 consecutive sheets and four original frames. Host reads stopped at 14:19:07. A resume attempt in the same context did not progress. No film judgement had been submitted for that clip. The two first-stage records and the complete first-clip film return were preserved. No technical evidence was associated at this point.

At 14:45:23 the only authorized replacement began with an unchanged second-clip packet and no inherited conversation or earlier visual judgements. The prior 139 access events were excluded. Each required image was read through the sandboxed verifier and displayed locally from the same read-only packet. A separate film commitment precedes any cross-view comparison. A fresh comparator sees the two sealed visual texts and anonymous questions. It can add compatibility and the reason, with no revision of either underlying decision. Verification checks all times, original digests, exact row order, individual observations, exclusion of earlier attempts and the joined second commitment. Five additional handover tests covered interrupted reads, missing or misordered new inputs, tampering and late reads. Both image delivery receipts and reviewer completion records are required. A read receipt alone cannot establish that a picture was understood.
