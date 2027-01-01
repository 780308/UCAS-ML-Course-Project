# Reproduction boundaries

The [registered design](protocol.md), [mechanical policy](quality-protocol.md), [supplemental lot checks](lots.md) and [prospective observation boundary](resource-scope-final.md) specify the experiment. The active code was run with an uncommitted research extension on top of ce61b5a482673605a683f1fd1a427b0791c1d993. A separate publication workspace follows the earlier evidence-construction branch. It copies reviewed modules only. The portable B1 builder inlines the two unmodified read-only path and JSON validators to avoid pulling in unrelated historical study code. The private control scripts, keys, receipts, canonical rows, raw answers, images, review logs and course-specific paths stay in the laboratory.

## Public checks

In a compatible environment from the repository root, with an installed teacher package and its dependencies, run the following. The tests use synthetic inputs.

```bash
export PYTHONPATH="$PWD/research/src:$PWD/spatial_pipeline/src"
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider research/tests/test_course_r18*.py
```

Verify the record in its own directory with `sha256sum --strict -c SHA256SUMS`. The checksums exclude their own file. Only aggregate data can be recalculated from the public record.

## Laboratory operations

The placeholders below refer to controlled directories. They are an operation record, without authorization to launch new jobs. Use a fresh destination for every reproduction. Do not re-run completed perception. Freeze new versions and use a separate, independently validated run ID for new experiments. The B1 builder requires its signed registration in the parent of its destination. The geometry script checks the original registered run and authenticated private method caches.

```bash
umask 077
git status --short --branch
git rev-parse HEAD
git remote -v
git ls-remote --symref https://github.com/mingrui-wu/UCAS-ML-Course-Project.git HEAD
(cd "$KIT" && sha256sum --strict -c SHA256SUMS)
source "$R/tools/env"
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/intake.py"
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r18_cases.py --runs "$D/runs" --out "$R/b1/cases/real-v1"
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r18_geometry_run.py "$O" "$R/geometry/attempt-03"
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/recover.py"
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/rehearse.py" 1
```

The private pilot and remainder commands used the same two authorized and independently locked boards, one per native configuration. The two pilots completed and were checked before the two larger invocations. Every output follows the frozen case order. Blinded readers only received anonymous view paths. Reference sealing preceded scoring and answer access.

```bash
bash "$R/tools/b1-run.sh" 7b pilot 2 1
bash "$R/tools/b1-run.sh" 8b pilot 4 1
bash "$R/tools/b1-run.sh" 7b remaining 2 1
bash "$R/tools/b1-run.sh" 8b remaining 4 1
```

M0 ran through the earlier guarded operator. It authenticates registered files, stages one approved input, requires one device per subprocess, verifies the complete cache, checks export and follows teacher QA order. No unguarded pipeline command is an equivalent rerun. The local forms below identify the controller and the per-block replay. Preserve the original schedule. The CPU commands consume authenticated caches only. No private viewer may be redrawn based on content.

```bash
python -B -u "$R/tools/m0.py" one 16 1
python -B -u "$R/tools/dispatch_wave.py" 17 18
python -B -u "$R/tools/dispatch_wave.py" 19 20
CUDA_VISIBLE_DEVICES='' python -B -u "$R/tools/wave_qc2.py" 4 1
CUDA_VISIBLE_DEVICES='' python -B -u "$R/tools/draw.py"
```

The clock, resource and artifact evidence resides with the run. Review the registered release chain in the private run before any reuse. A clean checkout has neither these inputs nor the prior reviewer credentials. The [formal plan](delivery-plan.md) remains separate from this reproducibility record.

## Recovery, the second wave and the measurement code

The controller authenticated and released devices between attempts. The first two exceptional production traces remain in the accounting. CPU inventory used the corrected isolation script after the first one stopped before completing its block. The first dispatch for the second wave stopped after P24. The next stopped on the stock tracking failure at P25 and the separate observation at P26. The third stopped on P27. A restart never reopened an input. The fourth command reused the signed block covering P21–25 and started its collector at block six. The failure-aware gate has its own checksum chain and accepts no unverified cache.

~~~bash
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/autocheck.py" wr01
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/gate3.py" 20
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/admit.py" 20
python -B -u "$R/tools/supervise.py" 21 30 1
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/isolate_exit.py" 24
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/isolate2.py" 24 1
python -B -u "$R/tools/continue_guard.py" 21 30 25 2
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/failed_slot.py" 25
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/two_events.py"
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/isolate2.py" 26 1
python -B -u "$R/tools/continue_guard2.py" 21 30 27 3
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/isolate_exit.py" 27
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/isolate2.py" 27 1
python -B -u "$R/tools/continue_guard3.py" 21 30 29 4
~~~

The commands above omit manual dispositions by design. Dry inspection does not issue the separate signed permissions. A replay must preserve original holds. The private artifacts include technical-failure and partial-restart records. The source list and the media remain controlled.

After signed issue, each strict reader got one isolated viewer. The controller processed returned responses and rejected missing or altered locks. Each completed packet was checked against original task records and technical evidence before inclusion in the timing comparison. The word treatments use external condition keys and shared immutable parents. Scoring requires every condition to have locked independently.

~~~bash
export CUDA_VISIBLE_DEVICES=''
python -B "$R/tools/wrapviews.py" W0 W1 W2 W3
python -B "$R/tools/wordrun.py" score
for group in a01 a02 a03 a04 a05; do
    python -B "$R/tools/autocheck.py" "$group"
done
python -B "$R/tools/throughput.py"
python -B "$R/tools/review_counts2.py" readers-02
~~~

The public grid is sufficient to reconstruct anonymous position and task sums, the full first-cause partition, wave totals, strict decisions and quality tiers. Reconciliation from the original source hashes, model answers, review responses or production caches requires controlled access.

~~~bash
python -B research/src/course_r18_accounting.py research/records/20270101-course-04-r18-01
~~~

## Remaining raw continuations

The continuation commands below ran under the same stock and device guards. A reviewer confirmed that clean processing and signed dispositions allow only a bounded next wave. Before that decision the operator replayed the original committed receipts, slot order, hashes, monitor traces, per-task counts and audit draw. It checked the pre-audit inventory against the 1,200 target and wrote separate release-blocked receipts. The next wave was never launched by a previous wave. Autonomous collection ended at the assigned bound.

~~~bash
python -B -u "$R/tools/supervise.py" 31 40 1
python -B -u "$R/tools/continue_guard3.py" 31 40 33 2
python -B -u "$R/tools/continue_guard4.py" 31 40 37 3
python -B -u "$R/tools/supervise.py" 41 50 1
python -B -u "$R/tools/continue_guard4.py" 41 50 43 2
python -B -u "$R/tools/continue_guard4.py" 41 50 47 3
python -B -u "$R/tools/continue_guard4.py" 41 50 49 4
CUDA_VISIBLE_DEVICES='' bash "$R/tools/queue_qc.sh" 10 10 5
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/gate5.py" 50
python -B -u "$R/tools/supervise.py" 51 62 1
python -B -u "$R/tools/continue_guard4.py" 51 62 55 2
~~~

For P35 and P42 the operator separately used the four-sample post-incident release and terminal-gap checks. A bounded gap can only be used to document a failed input. An incomplete monitor never certifies an accepted input. The timing summary was regenerated with separate keys for first-wave decisions and elapsed time after a key collision. A read-only wave checker initially imported the original admission module before setting its historical root. Reordering the imports allowed the same authenticated receipts to be checked. Neither reporting correction triggered perception. A separate reporting check correctly refused to read a failed slot before its disposition existed.

## Last wave incident and restricted continuation

A joint failure inspection and a separately verified inventory preceded the serial continuation. The initial control dry check rejected an explicitly empty device mask as expected. The controller then passed its no-launch dry check in the normal scheduler environment. Its private worker path and registration were unchanged. Separate CPU processes always hid devices. The serial dispatcher has no alternate device. In addition to the commands below, the incident closure required independent findings, an ownership check, signed dispositions and exact readback of the prior blocks.

~~~bash
python -B -u "$R/tools/continue_guard4.py" 51 62 57 3
python -B "$R/tools/after_57.py"
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/paired_57.py"
python -B "$R/tools/parallel6.py" dry
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/isolate2.py" 58 1
python -B -u "$R/tools/continue_guard5.py" 51 62 59 4
~~~

P59 was already assigned when an observation during environment preparation stopped later dispatch. The separate observation used the bound UUID lock as well as the run-local lock. A two-event inspection replaced the single-event draft. The original timeline still failed and all 36 rows remained in isolated inventory. See [operational exceptions](operations.md).

~~~bash
flock -n "$D/runs/.$uuid.lock" python -B "$R/tools/confirm_release.py" 59 1
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/isolate_59.py" 59
CUDA_VISIBLE_DEVICES='' python -B -u "$R/tools/isolate2.py" 59 1
python -B -u "$R/tools/continue_guard5.py" 51 62 60 5
~~~

After the P60 shutdown event, its signed inventory stayed separate. Only positions 61 and 62 remained to be attempted.

~~~bash
CUDA_VISIBLE_DEVICES='' python -B "$R/tools/isolate_exit.py" 60
CUDA_VISIBLE_DEVICES='' python -B -u "$R/tools/isolate2.py" 60 1
python -B -u "$R/tools/continue_guard5.py" 51 62 61 6
~~~

## Reconciliation, tests and AI assistance

The supervisor finished the last block and ran the final wave gate. These commands specify the actual CPU accounting paths. The independent sample is selected before any output from its reader. Its decision is needed before the final release-blocked inventory can be sealed.

~~~bash
export CUDA_VISIBLE_DEVICES=''
python -B "$R/tools/review_wave4.py" 62 6
python -B "$R/tools/lotwork.py" freeze 62
python -B "$R/tools/wrapviews.py" lot62
python -B "$R/tools/books4.py" 62 book-final1 final
python -B "$R/tools/costs4.py" 62 costs-final1
python -B "$R/tools/tables2.py" 62 book-final1 costs-final1 tables-final1
python -B "$R/tools/incidents3.py" 62 incidents-final1
python -B "$R/tools/coverage.py" book-final1 62 coverage-final1
python -B research/src/course_r18_accounting.py "$R/qc/tables-final1" --end 62
python -B "$R/tools/lab_pilot.py" book-final1 2
~~~

Both development exports used the teacher registry and preflight. Repeating the ten-example rehearsal from the full 62-position book reproduced the earlier ten parent IDs and canonical file byte for byte. The full 450-frame media checks and instructor preflight passed again. The synthetic CPU probe and sealed handoff are only a prerequisite for checking the native course runtime. See [loader readiness](loader.md).

The broad local CPU regression run passed 601 tests with three dependency warnings in 32.84 seconds. It covered the r15 through r18 research tests, the instructor's course tests and its spatial QA tests. The standalone r18 suite also runs on the publication parent with only the selected new modules. The broad regression requires the laboratory research tree.

~~~bash
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q -rs -p no:cacheprovider research/tests/test_course_r{15,16,17,18}*.py spatial_pipeline/tests/test_course.py spatial_pipeline/tests/test_spatial_qa.py
~~~

Codex coordinated the run and wrote the production controls, checks, statistical inventories and report. The course architect reviewed the parallel design, control choices and resource restrictions. The source reader checked the instructor revision and model and loader contracts. Practice tutors prepared the real-case and geometry implementations. Separate answer-blind contexts handled references, appearance scoring, strict inspection, region checks, wording tests and lot screens. The independent core reviewers examined paired scoring, geometry, monitoring, incident containment and quality decisions. Earlier drafts and negative results were retained in the laboratory. All visual judgments in this run are AI observations. No agent acted as a student respondent.

The publication parent is [54ce7b3](https://github.com/780308/UCAS-ML-Course-Project/commit/54ce7b3469921c08d03cb2718e3e46c17ebe9854) on the owner's evidence-based data construction branch. The branch continues the r16 and r17 study. The original checkout stays on its prior branch. The instructor's public main revision was checked again before publication and remained [6d4537e](https://github.com/mingrui-wu/UCAS-ML-Course-Project/tree/6d4537e3f816eb92e941a938a8d62a515fa4deb1).

After the last blind submission all six audit populations were on hold. The seal failed closed for the training draw. The following local commands retained the disjoint tiers, overlapping lists and original QA. The subsequent public summary uses only anonymous aggregates.

~~~bash
export CUDA_VISIBLE_DEVICES=''
python -B "$R/tools/wrapviews.py" lot62
python -B "$R/tools/lotwork.py" check 62
python -B "$R/tools/freeze_inventory2.py" book-final1 tables-final1 readers-02 r18-pilot-2 inspection-01
python -B "$R/tools/publish_tables.py" final1 inspection-01
python -B "$R/tools/report.py"
~~~

A fresh publication worktree is used to separate the reviewed branch from unrelated local changes. The Git commit containing this report identifies the published snapshot. It is distinct from the original execution checkout. The text received an editorial and independent check after table generation.
