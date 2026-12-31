# Reproducing the r16 continuation and the r17 audit

The [registration](protocol.md) precedes all observation of the new material. The operator retained the executed protocol byte for byte in a separate authenticated run. One link in the public copy points to this replay note in place of a local historical record. All inputs, original labels, reviewer maps, assignments, raw visual material, model weights and controlled operator scripts remain on the lab host. A public checkout can reproduce the algorithms on synthetic fixtures and the aggregate arithmetic. Recreating visual judgments from aggregates is impossible.

## Selection replay

Use source presentation frames 0 through 449 at 15 Hz, with the first decoded presentation timestamp as zero. Frame i has presentation timestamp 1024i ticks at time base 1/15360 s. Preserve original integer query frames for role checks. Eight unmarked 684 by 384 RGB proxies at 0, 64, 128, 192, 256, 320, 384, 449 approximate course evaluation. Only the actual course loader can establish the training input. The automatic reference answer is excluded from mechanical screening.

* S0 admits valid original questions on completed sources. A failed position remains unavailable.
* S1 requires the nearest evaluation image within 0.5 seconds for T1 and T2. T3 requires at least two images in the closed interval. T4 keeps the entire path. Integer frame comparisons give the same result as the registered one-microsecond tolerance on this clock. Use the earlier frame on ties.
* S2 admits S1 cases without a risk or unknown flag. In T1 through T3 inspect nonempty masks at geometry observations for border contact, size below one part in 1,000 and pairwise overlap. In T1 flag a nonpositive minimum or a closest point outside the first-to-99th depth percentiles of its own surface. In T2 and T3 recompute after replacing surface means with point-coordinate medians. In T4 remove the first and the last pose separately. A changed classification or failure to retain a valid decision constitutes risk. In T3 check all scheduled 5 Hz points from the lower aligned endpoint through the upper aligned endpoint, including both. Use the target track and same-frame authenticated masks only. A documented gap is risk. Missing boundaries or unverifiable status prevent a pass. A frame at index 449 can be seen even though no tracking point exists at 450.
* The mechanical production grades A, B and C mean S2, S1 outside S2, and S0 outside S1. Outcome C separately denotes support for another legal answer. Nobody edits an answer.

Use two measures of dependence. An evidence unit includes source and task. Add the nearest proxy frame and unordered pair of objects for T1. Add the nearest frame and ordered A, B, C for T2. For T3 use the target and the first and last in-window images, or the nearest strictly exterior images on opposite sides for low coverage. Retain explicit missing sides. T4 gets one unit per source. Separately, connected evidence groups ignore the nearest frame for static queries, collapse T2 role permutations and connect overlapping closed windows for the same T3 track. Disjoint time components stay separate.

For each source and task, order rows by the SHA-256 of the UTF-8 string `r12-42|` followed by the canonical identifier. Break ties by the identifier. Independently cap each strategy at the first row per unit and take the minimum of two and the three capped counts in that cell. Count equal question IDs once in the review union, preserving the status of every registration. The lab used its original local selection policy. The portable [capacity calculation](../../src/course_r17_capacity.py) reconstructs the draw from authenticated structural fields. The two public selection imports refer to this module. They replace the local dependency without publishing historical working files.

Production uses the first frozen original by SHA priority per unit, with separate priority domains for representatives, general audit and risk. Hash compact sorted JSON containing seed 42, the domain and identifier. Within each task take two general representatives from different units, in order, then one additional B or C representative from the remaining units. Never fill an absent stratum with a different task. See [production](../../src/course_r17_production.py) and [selection](../../src/course_r17_selection.py). The targeted sample and general rounds have different denominators.

## Lab procedure

Use the private interpreter with offline model and dataset access, bytecode disabled, one BLAS thread, and umask 077. The stock worker receives its single device only through the checked resource wrapper. All CPU analysis steps hide GPU devices. The original commands below use variable names for the private script root, sealed scope, batch, slot, pack, role, stage and attempt. Inputs and working directories are run-specific. Operator commands consume existing receipts and have single-use destinations. They must never be replayed against an existing run.

```bash
umask 077
(cd "$KIT" && sha256sum --strict -c SHA256SUMS)
python -m pip check
CUDA_VISIBLE_DEVICES='' python -u -B "$R/scripts/operators.py" open "$scope" "$batch"
python -u -B "$R/scripts/operators.py" slot "$scope" "$slot"
```

The protected worker invokes the instructor entry through the existing isolated profiler from `spatial_pipeline/`. The actual parameter file resolves all model paths to verified local inventories and provides one immutable input. Enforce a child process, an empty output tree, the exact source, a single expected cache and post-exit release. Reconcile worker status, real empty outputs, canonical QA, manifest counts, decoded RGB, PTS, masks, depth, poses and the export. Replay source order with seed 0 and a batch-wide cap of 2,000 per task for the paired research arms. For each production cache use a counting pass with zero cap, then a per-task replay cap equal to the greater of one and the total valid count across all four tasks. This retains every valid row. Keep native counts separately.

```bash
export CUDA_VISIBLE_DEVICES=''
python -u -B "$R/scripts/paired_v2.py" freeze
python -u -B "$R/scripts/paired_v2.py" merge
python -u -B "$R/scripts/freeze_reviews.py" "$scope" "$batch"
python -u -B "$R/scripts/portal.py" plan "$scope" "$batch"
python -u -B "$R/scripts/portal.py" launch "$scope" "$batch" "$pack"
python -u -B "$R/scripts/portal.py" finish "$scope" "$batch" "$pack" "$role" "$stage"
python -u -B "$R/scripts/technical.py" encode "$scope" "$batch" "$pack"
python -u -B "$R/scripts/technical.py" seal "$scope" "$batch" "$pack"
python -u -B "$R/scripts/areas.py" issue "$scope" "$batch" "$pack"
python -u -B "$R/scripts/areas.py" seal "$scope" "$batch" "$pack"
python -u -B "$R/scripts/books.py" propose "$scope" "$batch" "$attempt"
python -u -B "$R/scripts/books.py" approve "$scope" "$batch" "$attempt"
```

The paired commands apply only to the method set. Independent approval and different records are required between freeze and merge, between each issue and seal, and before approval. Localization is conditional on provisional T3 support. Each reader sees the same assigned items in two stages. The first lock prevents hindsight from altering proxy evidence. The second reviewer has a separate view. Technical inspection starts after all four locks. Region review receives no previous clicks. Native endpoint evidence and exact mask containment checks apply to each proposed T3 confirmation. Locked records are retained even if confirmation fails.

## Handling the second production batch

The initial stock command above applies to the method workers and the first six production positions. The sixth production worker ended in the original tracker without a usable cache. The pinned exception procedure preserves this registered position and its unknown yield. The operator verified the original idle release and two contemporaneous observer samples even though an unrelated job was using the board at the later evidence check. The original incident, observer, independent finding, new code and external receipt digests remain in controlled storage.

All subsequent workers require serial dispatch. In addition to the original guard, each eligible board must be observed idle over at least 180 seconds, with no sampling gap over seven seconds. The worker receives one predetermined UUID. The affected device and another intermittently active device are excluded. A second process observes from binding until after the recorded result. Further launches require accepted stock and supplemental releases, including ordered monitor samples that span the worker and show no competing or unexplained device client. Samples cannot rule out activity between measurements. All calls use non-reused log files and independent expected digests. The single-use private operator syntax below omits only the redirection to private logs.

```bash
CUDA_VISIBLE_DEVICES='' python -B "$R/scripts/late_report.py" production 6
CUDA_VISIBLE_DEVICES='' python -B "$R/scripts/dispose_06.py"
CUDA_VISIBLE_DEVICES='' python -B "$R/scripts/incident_gate.py"
CUDA_VISIBLE_DEVICES='' python -u -B "$R/scripts/passive.py" "$count"
export DISPATCH_PIN
python -u -B "$R/scripts/dispatch.py" precheck "$slot" "$board" "$window" "$attempt"
python -u -B "$R/scripts/dispatch.py" run "$slot" "$board" "$window" "$attempt"
```

The original complete-batch replay keeps refusing failed positions. An alternate reader reauthenticates only production batch 2 from the approved incident and original successful receipts. It preserves the original rows, unknowns, order, sampling code and all 20 source-task cells. Production books from that point forward must reopen batch 2 through the alternate reader. Missing pins stop processing. A separately reviewed decision must precede each approval. Never use these single-use operations to repeat an existing attempt.

```bash
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PYTHONPATH:$R/agent/technical"
export BRIDGE_PIN SURVIVOR_PINS
python -u -B "$R/scripts/recover_batch.py" freeze
export COMBINED_PIN
python -u -B "$R/scripts/recover_batch.py" inspect
python -u -B "$R/scripts/recover_batch.py" launch "$pack"
python -u -B "$R/scripts/recover_batch.py" finish "$pack" "$role" "$stage"
python -u -B "$R/scripts/recover_batch.py" technical encode "$pack"
python -u -B "$R/scripts/recover_batch.py" technical seal "$pack"
python -u -B "$R/scripts/recover_batch.py" areas issue "$pack"
python -u -B "$R/scripts/recover_batch.py" areas seal "$pack"
python -u -B "$R/scripts/recover_batch.py" books propose "$batch" "$attempt"
python -u -B "$R/scripts/recover_batch.py" books approve "$batch" "$attempt"
python -u -B "$R/scripts/recover_batch.py" deliver build "$batch" "$attempt"
python -u -B "$R/scripts/recover_batch.py" deliver readback "$batch" "$attempt"
```

The review views and region commands above are conditional on assigned packs and proposed T3 decisions, respectively. The ordinary batch path remains required for any later successful batch through technical checks and localization. Use the controlled alternate reader for cumulative reconciliation, since that also consumes the failed position.

## Additional prospective release checks in production batch three

The procedure above still refuses the slot 11 supplemental record. The original worker completed. The exit-time ownership gap and the high utilization readings at baseline memory are reported in [the incident account](REPORT.md#completed-worker-with-a-failed-supplemental-observation). A separate historical decision concerns completion and eventual release only. The earlier failure route cannot classify a completed worker. No earlier record was replaced.

The first proposed continuation failed independent review before any real admission. It could miss a short busy observation added after the idle snapshot. Its process verifier accepted inconsistent parent relationships and the start of a driver before the first observation. The second version checks the entire fresh source at every stock approval read, rejects incomplete or busy appends and verifies the initial snapshot is still fresh. It verifies the driver is a direct child of the control process, checks start ticks, session and process group, and requires a separate intermediate parent of the worker.

Only the reviewed second version may attempt the one-position trial. A separate decision on the trial outcome is required for positions 13 through 15. Recheck the original admission, historical exception, each preceding success and the arrival of at least 122 consecutive idle observations over 600 seconds after the preceding terminal checks. Every interval must be four through seven seconds and the newest observation no more than twelve seconds old. The original launcher receives the exact last 38 rows of this immutable snapshot. Preserve the original prechecks, immediate check, lock, worker and additional observer. The CPU observer of the local child tree supplements these controls. Process sampling cannot exclude short-lived activity entirely between observations.

The controller rechecks the review pins on each operation. The invocation below shows the single-use forms on the laboratory host. The private variables refer to independently retained approvals. Keep the scheduler's visibility unchanged, and never use an old run as a new destination.

```bash
CUDA_VISIBLE_DEVICES='' python -B "$R/exit-review/history.py"
export DISPATCH_PIN EXIT_CONTROL_PIN TRIAL_PIN
# Export FOLLOWUP_PIN only after independent acceptance of the trial.
python -u -B "$R/exit-review/continue_serial_v2.py" precheck "$slot" "$board" "$window" "$attempt"
python -u -B "$R/exit-review/continue_serial_v2.py" run "$slot" "$board" "$window" "$attempt"
```

The first integrated check exercised 141 cases. The two independent counterexamples above required further changes. The revised suite passed 157 cases, including the original availability checks. Earlier synthetic attempts corrected the fixture's run name and handling of immutable test files. The tests never authorize a live device. Operational code, protected paths and approval material remain local.

For position 15 the first precheck stopped at the immediate device test. The protected launcher never staged the source. The independent refusal record fixes the prefix, the exception, later device observations and the later external halt timestamp. The next attempt used a new passive record and a precommitted alternate card, excluding the original device and two previously excluded devices. Verify both actual qualification snapshots and all four live reads against that later timestamp. Freeze the selected UUID, check the dispatcher and operator pins and never change devices between precheck and application. The precheck and run directory suffix was 2. The original stock worker and monitor round remained 1 because it was the only stock launch. No attempt number changes the source or the evidence criterion.

## Interpreting contrasts

Aggregate K once per unit. A possible gain admits U or P only when the required endpoints exist. For each unit, a common confirmed K cancels. Otherwise subtract possible support among left-only rows from confirmed support among right-only rows to obtain the lower bound. Exchange possible and confirmed for the upper bound. Include zero whenever possible support is shared. Sum over units, keeping the support status of identical questions coupled. The interval describes emitted rows. No finite missing-source yield is imputed. Selection of rows with timing or lower mechanical risk cannot establish fitness for fine-tuning.

## Portable checks

Run from a checkout containing the course environment and this study. Keep the local spatial pipeline installed in editable mode with its console entry point. The synthetic handoff and transfer tests use five teacher files directly from Git. A checkout of the owner's branch alone may lack that teacher commit. Fetch its exact object only if missing, without merging or checking it out. The synthetic media fixture also calls an executable named `ffmpeg` in the active Python interpreter's directory with the `libx264` encoder. Make those prerequisites available in the dedicated environment before the suite. The missing-object path and encoder check were rehearsed in a separate empty Git repository.

```bash
set -e
teacher=6d4537e3f816eb92e941a938a8d62a515fa4deb1
if ! git cat-file -e "$teacher^{commit}" 2>/dev/null
then
    git fetch --no-tags --depth=1 https://github.com/mingrui-wu/UCAS-ML-Course-Project.git "$teacher" || exit 1
fi
test "$(git rev-parse --verify "$teacher^{commit}")" = "$teacher" || exit 1
python -B - <<'PY'
import os
from pathlib import Path
import subprocess
import sys

executable = Path(sys.executable).parent / "ffmpeg"
if not executable.is_file() or not os.access(executable, os.X_OK):
    raise SystemExit("The active Python environment needs a sibling ffmpeg executable")
encoders = subprocess.check_output([str(executable), "-hide_banner", "-encoders"], text=True)
if "libx264" not in encoders:
    raise SystemExit("The synthetic media fixture needs libx264")
PY
```

```bash
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/research/src:$PWD/spatial_pipeline/src"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
(cd spatial_pipeline && python -B -m pytest -p no:cacheprovider -q -rs \
  tests/test_{course,spatial_qa,sam31,captioner,config,export}.py)
python -B -m pytest -q -rs -p no:cacheprovider research/tests/test_course_r{15,16,17}_*.py
```

The public test run may skip the optional local historical policy comparison. The controlled lab run includes the original policy, local cache checks, reviewer access and receipt fixtures. Synthetic views establish software behavior only. The local full-size handoff fixture uses synthetic text and media placeholders. It tests packaging and budget arithmetic, with no formal course data or model invocation.


## Development package and future handoff

The private inspection folder contains canonical candidates, a grade and disposition index and matching videos. It has no training registration. Preserve the companion raw records and all parent links. Rebuild from an independently accepted book with every historical receipt before reading the final artifact. When the pilot has zero rows, only its inventory exists. A nonempty pilot uses the separate `spatial_qa_dev` registry. It is for lab structural rehearsal only. Teacher re-export requires a fresh temporary canonical input with adjacent `videos/`. Copy the selected media from the verified dataset subtree and recheck their digests before invoking the teacher CLI. Compare the resulting order against the pilot, including any rewritten parent relationships. A registration and a successful preflight cannot certify split rights or answers.

The static packaging check is separate from annotation and from model execution. Preserve the original handoff module at its frozen default layout for replay only. Use [the checked transfer entry](../../src/course_r17_transfer.py) for future offline inspection. Its lexical checks protect both teacher subtrees, the reserved validation directory, input, run tree and explicit model against mutual containment. Confirm actual mounts separately before a future authorized run. Never point these arguments to a pilot or use synthetic tests to claim a full-size training set.

With the intended complete dataset, supply ordered original canonical files and digests plus the independently frozen selected ID list and digest. The teacher exporter traverses the canonical collections in order, treating the selection as a membership set. The tool checks legal answer domains, the selected order, individual media bytes, original manifests and ShareGPT content. For generic media paths also supply original digests independently with `--media PATH SHA256` per file. When both the ordered sources and the selected ID list are supplied, the verifier reports the number of selected media inputs without independent binding in `unbound_selected_media`. With neither supplied, the structural check returns `null` for that field. Supplying just one of the two inputs fails the check. Strict source binding requires verified original receipts and answer domains, the canonical row order and all selected media pins. It exits with code 2 when these checks are incomplete. A content-addressed filename already commits its own digest. The user or independent reviewer must authenticate the expected pins separately from the archive being checked.

```bash
python -B research/src/course_r17_transfer.py \
  --require-source-binding --code-zip "$CODE_ZIP" --train-zip "$FUTURE_DATA_ZIP" \
  --source "$CANONICAL" "$CANONICAL_SHA256" \
  --ordered-ids "$IDS" "$IDS_SHA256"
```

This future command only reads the files. In the experiment, tests used the pinned teacher exporter on two synthetic collections, each with 501 T2 rows and 500 selected. Two synthetic videos exercised media relocation and ordered canonical binding. The tests changed media and re-exported the altered archive to check whether matching changed bytes could bypass the original identity check. The fixture measures program behavior. No synthetic example enters either live cohort. A 1,000-row one-device budget would correspond to 250 updates if each intended row reaches the native loader once. This is a conditional calculation. The actual course image, mounted checkpoint, metadata, prompt packing, token truncation, frame IDs and full-example coverage still require separate verification.

### Before a future fit

The [instructor recipe at the study revision](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/readme.md#L55-L81) requires 1,000 questions used once with the supplied configuration. It allows multiple questions on one clip. Evidence-unit diversity, full individual review of strict candidates and the separation of risk draws are research choices. Neither the annotation model nor the grade becomes the course checkpoint. The formal base is Qwen2.5-VL-3B-Instruct at this revision.

The availability recheck in the laboratory interpreter found neither LLaMA-Factory nor the datasets package. The [training loader check](../20261231-course-04-r15-01/loader.md) therefore remains pending for an authorized course environment. Preserve the exact same candidate order and media as the eventual training registration. Use a separate synthetic trace first to verify presentation frame indices, RGB resizing, processor packing and loss-bearing tokens without a fit. Compare the real loader to the candidate evidence assumptions before adapting the base. A frame discrepancy requires reviewing all affected evidence with the actual input. Keep the base evaluation and first valid fit protected. Additional matched policies require complete independent registrations and a separate decision.

## Reading the anonymized tables

Read the original [aggregate](aggregate.json) and 17 CSV tables at the first 33 inspections. The [supplement](supplement.json) preserves the later combined cutoff of 41. In the portable arithmetic output, `graded_parents` counts all 845 parents assigned a mechanical grade. The final `graded` disposition counts only 772 remaining inspection candidates after removing strict and withheld entries. In the supplement `available_units` counts distinct evidence units with at least one parent outside held groups. It includes unresolved and pending records. Only `strict_units` counts individually supported units eligible for the development pilot. Grade C means that the timing condition failed. Outcome C means that evidence supports a different legal answer.

* `opportunities.csv` counts whole registered groups. Shadow rows lack the instructor's reference restriction. They are neither selected questions nor evidence that the proposed descriptions are usable.
* `method-grid.csv` gives valid and selected counts, then raw, one-per-unit and matched capacities. `production-grid.csv` retains every registered source-task cell, including failures and observed zeros. `replay.csv` separately identifies CPU replay and retention. A failed worker contributes no distributed example. Its valid and selected fields remain blank. A successful empty clip has numeric zeros. The instructor's default sample cap is 100 per task. The native research runs use 2,000 per task. The CPU production recount retains the whole valid inventory.
* `grades.csv` partitions parent rows by mechanical state. `risk.csv` counts flags only where the timing check passed. Several flags may affect one question. `unknown` counts only unknown cases without a positive risk flag. The sum of flagged and unknown-only rows is the grade B total. Untimed cases enter grade C without a low-risk claim.
* `timing.csv` includes every candidate. `motion.csv` counts the fixed image pair, continuous recording and boundary status. A recorded ID is insufficient to establish visibility, physical identity, motion or direction. A tracking break cannot establish that a target disappeared.
* `audit.csv` gives general draws and risk additions by task and batch. `support.csv` counts each reviewed question once. `control` takes precedence over `matched_only` for the two overlapping method questions. The two general production draws use disjoint units. The additional risk item comes from the remaining B or C units in that task. A shortfall is not transferred.
* `transitions.csv` counts reader and item pairs. Both views are required for each reader. Here A is a supported legal judgment, X an affirmative defect, U uncertainty and P incomplete evidence. A uses a different alphabet from the mechanical grades. A shift from U to A is additional support after film access only. Any occurrence of P has precedence over the other transitions. Defects take precedence over ordinary changes, so an X to A transition is not counted as newly answerable. Two readings of a question do not double the question count.
* In `support.csv` the two `same` columns require the same legal judgment in both views for the named role. `same_all_four` requires agreement across both stages and both readers. `tech_A` denotes an independently recorded technical finding after label access. `first_K` requires the primary judgment and the technical evidence to support the original answer. `both_K` additionally requires independent confirmation. T3 requires the separate endpoint check before a K can count. `T1_no_scale` records the absence of independent metric anchors for this study. It cannot establish that scale was the only missing element. `X_other_same_defect` counts a second reader's corroborating defect classification, with neither stage contradicting it. No row is relabeled.
* `disposition.csv` separates strict parents, candidates retained for inspection and withheld component members. The all row includes unreviewed cases. Use the explicit union for evidence units and components because they can cross strata. Count formal eligibility independently. No reviewer approval in this record clears a video for formal training.
* `workers.csv` and `stages.csv` give observed elapsed time, sampled board usage, per-process RSS and process allocator measurements. The full clip, its component stages and the enclosing driver overlap. Do not add them together. A blank allocator field means the profiler did not obtain a reading. A measured zero would remain numeric. Empty exports can have a failed driver status even after successful perception. `visual.csv` measures time from first access to submission, including tool latency and interruptions. `observed_union_s` removes overlapping sessions. It does not estimate attentive time, human effort or the six-hour work clock.

## Machine-independent arithmetic

With an independently trusted copy of the checksums, the following commands verify the file list, recompute additive totals and check arithmetic consistency of the supplied overlap counts, uncertainty components, eligibility states, worker status, batch coverage, empty exports and the remaining deficit. They cannot reconstruct individual membership, establish the authenticity of visual judgments or independently derive uncertainty components from the aggregates. Those checks use controlled material.

```bash
record=research/records/20261231-course-04-r16-02
(cd "$record" && sha256sum --strict -c SHA256SUMS)
python -B research/src/course_r17_arithmetic.py "$record"
```

The record reports group and evidence-unit counts for each partition. Use full-cohort unions in `aggregate.json` when coverage layers or grades overlap. Only add subgroup counts when the key itself separates those strata. Missing-source rows have unknown yields. Blank yields must stay blank. Mechanical flags can co-occur. The targeted audit supplements the two general draws without estimating overall precision.


## Review workload for a possible production continuation

The [sampling function](../../src/course_r17_production.py) selects at most two general and one targeted representative per task per batch. T4 has one unit per clip, hence at most two in the final batch. The [allocation](../../src/course_r17_window.py) contains twelve batches of five and one batch of two. The calculation below bounds the number of *parents inspected* by core draws. Giving every future draw a different supported unit is deliberately optimistic. One child per parent cannot increase that maximum. No statement about future answer quality, formal eligibility or per-file yield follows.

This first calculation uses the original core cutoff and measures additional work across both existing and future positions. For this calculation, keep all core findings, assume the remaining registered positions are the only new sources, and require a distinct supported unit per example. Additional inspections use at most eight distinct parents per pack. Any later supplement counts toward the resulting minimum, with its outcomes reported separately. The denominator for the two average requirements includes every unstarted file, even a possible failure. The first calculation credits even units that are currently held. The second credits only current strict units. Both are planning scenarios. The unit constraint is our development choice. The course requires distinct examples.

```bash
python -B - <<'PY'
import csv
import json
import math
from pathlib import Path

root = Path("research/records/20261231-course-04-r16-02")
totals = json.loads((root / "aggregate.json").read_text())
production = totals["production"]
supply = totals["supply"]

def cap(n):
    return 9 + min(3, n)

sizes = [min(5, supply["candidates"] - n) for n in range(0, supply["candidates"], 5)]
done = len({r["batch"] for r in csv.DictReader((root / "audit.csv").open())})
assert sum(sizes[:done]) == production["positions"]
assert sum(sizes[done:]) == supply["remaining"]
remaining = sum(map(cap, sizes[done:]))
gap = max(0, 1000 - production["strict_units"])
print("Design ceiling across the whole plan", sum(map(cap, sizes)))
completed = sum(int(row["reviewed"]) for row in csv.DictReader((root / "disposition.csv").open())
                if row["task"] == "all" and row["disposition"] == "all")
print("Ceiling after past shortfalls", completed + remaining)
print("Future core ceiling", remaining)
print("Additional packs of at most eight if current findings stand",
      math.ceil(max(0, gap - remaining) / 8))
if supply["remaining"]:
    print("New units per remaining file if every existing unit were usable",
          round(max(0, 1000 - production["parent_counts"]["units"]) / supply["remaining"], 3))
    print("New units per remaining file if only existing strict units count",
          round(gap / supply["remaining"], 3))
PY
```

## Fixed supplemental review procedure

The [window change](extension.md) cancels the six-hour rule and fixes a delivery interval in the time zone Asia/Shanghai. The new rule controls new work only. It does not change an original cutoff. The scope is the first previously scheduled non-core packet of each of the three production batches in order, with at most eight parents each and no substitute. There is one exclusive reservation for the entire prefix. Each admission must precede 06:15 on January 1. Read back a complete packet before the next admission.

Use the original paired reader protocol and the recovery reader for the second batch. The independent admission record binds the three decisions, their receipts, the original schedules, the amended rule and the operator code. The series kept version 2 schema names in the version 3 controller. Supply all prior opening receipts from the independently maintained register before each operation. In addition to the bridge variables above, export the implementation digest, independent approval digest and the original empty list of opening digests before first admission.

```bash
export CUDA_VISIBLE_DEVICES=''
export EXTRA_V2_IMPLEMENTATION_PIN EXTRA_V2_ADMISSION_PIN
export EXTRA_V2_OPEN_PINS=''
series="$R/extra-v3/extra_series.py"
python -u -B "$series" admit
# Check the receipt independently and append its digest to the external ordered list.
export EXTRA_V2_OPEN_PINS="$verified_opening_sequence"
python -u -B "$series" issue
# Seal each return for both roles. Only the same returning reader receives that film.
python -u -B "$series" finish "$role" "$stage"
python -u -B "$series" technical encode
python -u -B "$series" technical seal
python -u -B "$series" regions status
# Only for a nonempty localization assignment
python -u -B "$series" regions issue
python -u -B "$series" regions seal
python -u -B "$series" complete
```

After the complete prefix, the new book reconstructs all earlier core packets and appends the supplemental returns. Preserve previous holds, add all new affected groups and check every formerly strict member. Keep initial and combined counts separate. The operator compares every returned ID against its original assignment, checks both visual locks before technical intake and requires a separate resolution for an eligible new wording variant. A reviewer must approve the exact cumulative receipt and the full admitted prefix before any release.

```bash
python -u -B "$series" prepare
python -u -B "$series" verify
# Require the separate private cumulative decision and its independent digest.
export EXTRA_V2_RELEASE_PIN
python -u -B "$series" build
python -u -B "$series" readback
```

These forms describe a controlled replay on equivalent authenticated inputs. Do not reissue a finished operation. The original cumulative inventories remain available for comparison, including any later withdrawal. The current eligibility decision applies only to the last independently verified package.

### Checking the extra counts from the public records

The core files stay at their registered audit cutoff. The [separate supplement](supplement.json) describes additional parents, revisions to group holds and the current combined inventory. The following offline checks use counts only. They cannot reconstruct a linked identity or authenticate the source files. Run with ordinary Python assertions enabled after verifying `SHA256SUMS`.

```bash
python -B - <<'PY'
import json
from datetime import datetime
from pathlib import Path

base = Path("research/records/20261231-course-04-r16-02")
core = json.loads((base / "aggregate.json").read_text())["production"]
report = json.loads((base / "supplement.json").read_text())
before = core["parent_counts"]
extra = report["supplement"]
now = report["cumulative"]
audit = report["review_union"]
packs = report["by_pack"]
tasks = report["cumulative_by_task"]
assert report["schema"] == "r17-supplement-1"
assert report["admitted"] in [[1], [1, 2], [1, 2, 3]]
assert [item["batch"] for item in packs] == report["admitted"]
limit = datetime.fromisoformat(report["admission_cutoff"])
assert limit == datetime.fromisoformat("2027-01-01T06:15:00+08:00")
for item in packs:
    assert 1 <= item["rows"] <= 8
    opening = datetime.fromisoformat(item["opened"])
    assert opening < limit and opening <= datetime.fromisoformat(item["completed"])
assert set(tasks) == set(report["extra_by_task"]) == set(core["tasked"])
for table in [extra, now, audit, *packs, *tasks.values(), *report["extra_by_task"].values()]:
    for field in ("outcomes", "grades", "dispositions"):
        assert all(type(v) is int and v >= 0 for v in table[field].values())
        assert sum(table[field].values()) == table["rows"]
    assert 0 <= table["strict_units"] <= table["available_units"] <= table["units"]
    assert table["units"] <= table["rows"]
    assert table["strict_units"] <= table["dispositions"]["strict"] <= table["outcomes"]["K"]
assert before["covered"] == report["core_reviewed"]
assert sum(x["rows"] for x in packs) == extra["rows"]
assert extra["rows"] + before["covered"] == audit["rows"]
assert audit["rows"] + now["outcomes"]["P"] == now["rows"] == before["rows"]
assert audit["outcomes"]["P"] == extra["outcomes"]["P"] == 0
for task, item in tasks.items():
    for field in ("rows", "units", "groups"):
        assert item[field] == core["tasked"][task][field]
    for code in "KCXU":
        delta = report["extra_by_task"][task]["outcomes"][code]
        assert item["outcomes"][code] == core["tasked"][task][code] + delta
for field in ("rows", "units", "groups", "strict_units", "available_units"):
    assert sum(x[field] for x in tasks.values()) == now[field]
    assert sum(x[field] for x in packs) == extra[field]
for field in ("outcomes", "grades", "dispositions"):
    for key in extra[field]:
        assert extra[field][key] == sum(x[field][key] for x in packs)
        assert extra[field][key] == sum(x[field][key] for x in report["extra_by_task"].values())
        assert now[field][key] == sum(x[field][key] for x in tasks.values())
assert report["held_groups"] == core["held_groups"] + report["additional_holds"]
assert now["dispositions"]["withheld"] >= core["held_candidates"]
assert report["net_strict"] == report["new_strict"] - report["withdrawn_strict"]
assert report["previous_strict"] == core["strict_all"]
assert report["new_strict"] == extra["dispositions"]["strict"]
assert 0 <= report["withdrawn_strict"] <= report["previous_strict"]
assert now["dispositions"]["strict"] == core["strict_all"] + report["net_strict"]
assert report["pilot"] == now["strict_units"] == 1000 - report["strict_gap"]
assert report["formal_released"] == 0 and report["formal_gap"] == 1000
print("Current strict development units", report["pilot"])
print("Current pending parents", now["outcomes"]["P"])
for task, view in report["supplementary_transitions"].items():
    source = extra if task == "all" else report["extra_by_task"][task]
    n = source["rows"]
    assert view["items"] == n and view["incomplete"] == 0
    assert 2 * n == sum(view["eight_" + k] for k in "AXU")
    assert 2 * n == sum(view["film_" + k] for k in "AXU")
    assert n == sum(view["technical_" + k] for k in "AXU")
    names = ("same_supported", "different_supported", "new_from_uncertain",
             "lost_to_uncertain", "both_uncertain", "involves_defect")
    assert sum(view[k] for k in names) == 2 * n
    motion_c = report["extra_by_task"]["T3"]["outcomes"]["C"] if task in ("all", "T3") else 0
    assert view["same_all_four"] >= source["outcomes"]["K"] + motion_c
    assert view["technical_A"] >= source["outcomes"]["K"] + source["outcomes"]["C"]
    if task in ("all", "T3"):
        assert view["motion_confirmed"] == report["extra_by_task"]["T3"]["outcomes"]["K"] + motion_c
    else:
        assert view["motion_checked"] == 0
    assert 0 <= view["motion_confirmed"] <= view["motion_checked"] <= n
all_views = report["supplementary_transitions"]["all"]
for metric, total in all_views.items():
    assert total == sum(report["supplementary_transitions"][k][metric] for k in tasks)
partition = report["cumulative_outcomes_by_disposition"]
for name, outcomes in partition.items():
    assert sum(outcomes.values()) == now["dispositions"][name]
for code in "KCXUP":
    assert now["outcomes"][code] == sum(group[code] for group in partition.values())
assert partition["strict"]["K"] == now["dispositions"]["strict"]
assert sum(partition["graded"][k] for k in "KCX") == 0
print("Extra paired reader observations", 2 * extra["rows"])
PY
```

### Supply sensitivity at the final cutoff

This is an upper bound on evidence breadth under three explicit assumptions. It does not predict which candidate will be supported. Keep all final group holds, require one item per unit and leave the unstarted files as the only new source of units. The second scenario also assumes no new independent distance reference. The third allows no more recoveries from the existing inventory. Under that assumption only new files could contribute further supported units. Supplementary work on older files is already counted at its observed yield. T1 through T4 units are disjoint by definition. Each isolated track without a complete pair lacks motion support, even if the row belongs to an available unit. The public no-pair figure counts questions, so subtracting it from an available-unit total would mix denominators. A valid endpoint at the tracking boundary is a different case. All three scenarios are optimistic about source clearance and review capacity.

```bash
python -B - <<'PY'
from pathlib import Path
import json
import math

base = Path("research/records/20261231-course-04-r16-02")
core = json.loads((base / "aggregate.json").read_text())
extra = json.loads((base / "supplement.json").read_text())
remaining = core["supply"]["remaining"]
final = extra["cumulative"]
by_task = extra["cumulative_by_task"]
active = final["available_units"]
assert active == sum(row["available_units"] for row in by_task.values())
assert final["strict_units"] == extra["pilot"]
assert remaining == 47
for rule, capacity in [
    ("Current holds", active),
    ("Current holds, no new T1 scale", active - by_task["T1"]["available_units"]),
    ("Only retained pilot units", extra["pilot"]),
]:
    shortfall = max(0, 1000 - capacity)
    print(rule, capacity, shortfall, round(shortfall / remaining, 3))
future_core_limit = sum(9 + min(3, min(5, remaining - i))
                        for i in range(0, remaining, 5))
additional = max(0, extra["strict_gap"] - future_core_limit)
print("Minimum further packets covering new files under the last scenario",
      math.ceil(additional / 8))
future_batches = math.ceil(remaining / 5)
without_T1 = future_core_limit - 3 * future_batches
print("Future core capacity without T1 support", without_T1)
print("Minimum further packets for new files without T1 support",
      math.ceil(max(0, extra["strict_gap"] - without_T1) / 8))
PY
```

### Combined reader and timing counts

Use the first 33 production items from the transition table, then the eight from the later packet. The source for the timing strata is `timing.csv`, already pooled over tasks. The supplementary A/B grades both require the timing condition. The code refuses to infer outcomes by timing if any supplementary item was grade C, since that case would require a separate cross-table.

```bash
python -B - <<'PY'
import csv
import json
from pathlib import Path

root = Path("research/records/20261231-course-04-r16-02")
extra = json.loads((root / "supplement.json").read_text())
observations = extra["supplementary_transitions"]
with (root / "transitions.csv").open() as stream:
    core = [r for r in csv.DictReader(stream) if r["scope"] == "production"]
fields = [
    "eight_A", "eight_X", "eight_U", "film_A", "film_X", "film_U",
    "same_supported", "different_supported", "new_from_uncertain",
    "lost_to_uncertain", "both_uncertain", "involves_defect",
]
print("Task", *fields)
for task in ["T1", "T2", "T3", "T4", "all"]:
    group = [r for r in core if task == "all" or r["task"] == task]
    rows = (extra["cumulative"] if task == "all" else extra["cumulative_by_task"][task])
    n = rows["rows"] - rows["outcomes"]["P"]
    counts = [sum(int(r[f]) for r in group) + observations[task][f] for f in fields]
    assert sum(counts[:3]) == sum(counts[3:6]) == sum(counts[6:]) == 2 * n
    print(task, *counts)
packet = extra["supplement"]
assert packet["grades"]["C"] == packet["outcomes"]["P"] == 0
with (root / "timing.csv").open() as stream:
    strata = [r for r in csv.DictReader(stream) if r["scope"] == "production"]
assert {r["condition"] for r in strata} == {"pass", "outside"} and len(strata) == 2
total = {key: 0 for key in "KCXUP"}
for r in strata:
    added = r["condition"] == "pass"
    counts = {key: int(r[key]) for key in total}
    if added:
        counts["P"] -= packet["rows"]
        for key in "KCXU":
            counts[key] += packet["outcomes"][key]
    assert sum(counts.values()) == int(r["rows"])
    assert int(r["rows"]) - counts["P"] == int(r["reviewed"]) + added * packet["rows"]
    for key in counts:
        total[key] += counts[key]
    print(r["condition"], counts)
assert total == extra["cumulative"]["outcomes"]
PY
```
