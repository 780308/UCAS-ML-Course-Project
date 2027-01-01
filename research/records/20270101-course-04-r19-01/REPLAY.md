# Reproduction and operational scope

Use an authenticated private lab copy with no uploads. The [registration](protocol.md), [device amendment](resource-update.md), [weak admission details](selection.md) and [search amendment](optimizer.md) define separate endpoints. The comparison runs from the [generation command](generation.md#reproduction). The original camera ballots, aliases, eligibility, controller logs, media and local checksum receipts are withheld. Checksum receipts are local integrity evidence, with no trusted external timestamp. Recreating the visual judgments requires fresh readers.

## Inputs and software

- Instructor main `6d4537e3f816eb92e941a938a8d62a515fa4deb1`. Verify [course requirements](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/readme.md#L41-L76), [training checks](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/train/train.sh#L74-L143), [the fixed recipe](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/train/train.yaml), the QA package and the evaluation sampler. The local QA sources and preflight match this revision.
- Actual lab checkout `ce61b5a482673605a683f1fd1a427b0791c1d993` plus local r15–r19 sources. Prior edits were preserved. The publication worktree descends from `0bf22682d7d18fa8481185f01f7b0a78b09bbaef` on the evidence-based data branch, continuing the related r18 experiments. The publication commit is separate from the executable snapshot.
- Use the r18 final production, risk and screen ledgers, the inspection index, r16 method receipts, r18 diagnostics, source manifests and the pinned course package. No new model downloads, training instances, test scenes or evaluation labels. Python 3.12.16, PyTorch 2.7.1+cu126, PyAV 16.0.1, NumPy 1.26.4 and SciPy 1.17.1. The spatial-course environment passed pip check.
- Startup was 2027-01-01 14:32:08 +08. Registration was sealed at 14:33:06, the resource amendment at 14:36:44, selection details at 14:43:34 and search correction at 14:54:30. The lab volume had about 639 GiB available. RAM was about 399 GiB available. No active job allocation variables were detected. The device check, full tree replay and blind controller have separate private receipts.

## Production reconstruction

1. Match the original receipts and decision keys. Keep every historic hold and the 712 operationally quarantined rows out. Rehash the complete admitted source trees. Run the unmodified teacher QA generator over each ordinary source using seed 0 and cap 2,000 per task. Verify all valid rows were retained and the source-indexed canonical dictionaries are identical to the archived parents. Original teacher M0 uses Qwen2.5-VL-7B-Instruct, SAM 3.1 Multiplex, MoGe-2 ViT-L and DA3 Nested direct fusion. Reuse the caches. This is a CPU QA replay.
2. Verify the original PTS and RGB at all eight inputs. Compare all unordered media pairs using grayscale 96 by 54 normalized RMS thumbnails over the eight-by-eight sample grid. Require two matching images in both directions to flag a pair. The minimum second-match distance was 0.1379, above 0.03. No flags among 861 pairs. Device 0 was measured at zero utilization at all four prelaunch samples with 13,811 MiB free. One existing context remained throughout under the owner's revised authorization. The bounded worker reserved 64 MiB in the Torch allocator. The worker left the original process roster intact. The image distances and 25 path ratios agreed with CPU calculations. No shared-device perception ran.
3. Enforce the separate review and admission rules. The first valid optimization maximizes represented units with 1,000 binary member variables active. With coverage fixed use costs of −100,000 per supported parent, +20 per item sharing a historical U unit and the fixed support penalty, then a sub-unit rank term from the original hash order. Require a feasible integer certificate, zero relative MIP gap, distinct IDs, normalized questions and physical semantics, and recheck the overlap constraints. Keep the exact selection and sample receipts private.
4. Run the official exporter from the pipeline directory. Retain the ordered canonical file and IDs separately. Test the same dataset against preflight and the unmodified dataset-validation block in the teacher train script through the video-header checks. Skip GPU selection, model resolution and the actual launch. Verify manifest order, exact strings, media map, containment, no extras, full PTS decode, sampled RGB hashes and archive readback.

```bash
umask 077
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/research/src:$PWD/spatial_pipeline/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(
  cd spatial_pipeline
  spatial-qa-export --canonical "$CANONICAL" --ids "$IDS" --output "$FRESH_DATA" --dataset-name spatial_qa
  python -B ../gemini_demo/scripts/preflight.py --data "$FRESH_DATA" --dataset spatial_qa
)
python -B research/src/course_r19_recount.py --ledger "$R18_LEDGER" --freeze "$MEMBERSHIP" --dataset "$FRESH_DATA"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest -p no:cacheprovider -q --basetemp "$FRESH_TEMP" \
  research/tests/test_course_r19*.py research/tests/test_course_r18*.py \
  research/tests/test_course_r17_{export,production,handoff}.py \
  spatial_pipeline/tests/test_course.py spatial_pipeline/tests/test_spatial_qa.py
```

The public recount takes an authenticated private ledger and membership directory. It reruns the optimizer and draw, and verifies export identity. It cannot certify the original blind judgments. Tests cover the pilot gates, single-second reversals, null short-view unit keys, greedy conflicts, duplicate semantics, failed solves, sample separation and malformed exports.

## Verification controls after repair

The executable hooks used the originally reviewed selection module and a separate [post-format check](../../src/course_r19_release.py). The [public recount](../../src/course_r19_recount.py) also requires every eligible parent with a nonpositive formatted value to be quarantined by connected group. A separate historical first version predates this check and intentionally fails the repaired policy. The earlier and later verification rules both remain in the controlled directory.

The combined original and regression suite passed 184 tests in 10.09 seconds on the staged source snapshot. The environment reported Linux 6.8 and driver 570.169. All visual judgments were scoped AI reviews. No human outcomes were substituted or inferred. The course architect examined scope and budget, a source reader checked instructor files, release terms and external metadata, a practice tutor implemented the real generation comparison, and fresh practice tutors read the isolated visual packets. Independent reviewers recomputed camera paths, comparison keys, selection constraints, corpus counts and teacher compatibility, and separately audited the historical publication set. No agent granted final fit permission.

The first display script and initial device launcher each needed one local invocation correction before producing evidence. One supplied a string to a path reader and one lacked the supervisor argument. No incomplete output was counted. A repeated monitor timeout for an unreturned ballot was resolved with the original membership held fixed. The local checkout and published tree retain different archival scopes. The controlled records and earlier private studies remain in place.

## Additional freezes and cost

The numeric and connected-scope repair was recorded at 15:09:14, the separate E1-only [supplement](supplement.md) at 15:15:36 and the five additional [precautions](precaution.md) at 15:25:51. Keep every prior version and original ballot. The supplemental union uses the same draw and overlap constraints. It first obtains an exact minimum for the number of admitted supplements and holds this count fixed for the remaining objectives. The public recount reproduces the budget, ID order, membership, draw and physical mapping given the private checked decisions. The private records retain the raw visual evidence and the controlled decisions themselves.

The shared device check used the revised bounded policy. Other processing used cached perception and CPU. New storage at the third full version included about 6.9 GiB of study workspace including a separate publication checkout, 2.3 GiB of dataset copies and 4.5 GiB of private handoff variants. These include two rejected deliveries. Only the current audited archive may be considered for handoff. No unverified external media entered any version.

All 29 sealed visual packets account for 741 submitted ratings, including repeated checks and the late duplicate panel. The page access logs give 593 distinct page entries summed per packet. Cumulative first-page-to-submission duration was 5,453.2 seconds across parallel readers, spanning 3,293.7 wall seconds. This is elapsed time including reasoning and tool latency. It is not a human-equivalent labor estimate. Final physical checks and cross-round counts finished at 15:33:18 +08, 61 minutes 10 seconds after launch, before independent publication review. Tests passed with no changes to teacher sources.
