# How did one reader's motion judgments change with full video?

**Course 04 · 20261229-course-04-human08-01 · film-contact r01 · paired r01 · controls r01 · 29 December 2026 · Asia/Shanghai**

[First issue](20261229-course-04-human08-frames.md) · [Second issue](20261229-course-04-human08-film.md) · [Aggregate counts](20261229-course-04-human08-paired.json)

**Decision.** None of the six low-coverage pairs supported the same unique direction twice. No expansion under the registered rule. One reader completed both rounds in fixed order. No model, label change, training selection or validation was involved.

## Receipt and clarification

The submitted film original matched the registered assignment, order, timestamps, digest, paths and citation checks. The original automatic outside-contact check returned false. Before pairing, the reader explicitly confirmed both declarations referred only to the scheduled eight-image round, confirmed no additional contact or judgment and authorized recording the clarification and continuing. The original check remains recorded as unsuccessful. Both original fields and the free-text note were preserved byte for byte. This return was accepted following a separate, case-specific review. The declaration is self-reported. Neither the reader code nor the digest proves identity.

The PC retained the second raw file at 22:55:46 and recorded the clarification at 22:58:11. These are local file and record times, not estimates of reading time. The separate decision was bound to both original digests, the reader, exact edition, sheet and three-event history. Its independent digest was fixed on the lab host before acceptance. The original registration, both deliveries, all earlier modules, prior seals, original locks and other checks were unchanged. The lab rechecked the existing chain, archived the film original, decision and fourth receipt at 23:02:04 lab time and returned a new digest to the PC. Only a fresh process with that digest could match the two verified originals after reading the complete history again.

The lab compared authoritative source identities, task, English prompt and interval. The PC verified that both positional lists are permutations, independently recovered every pairing from the decoded eight-picture pixel digests, checked the English questions and intervals again, recomputed coverage at 15 Hz and compared all 18 states and nine transitions. All 72 images matched the nine films. The aggregation code written separately for the PC used the original response fields and the validated time layers. All counts and the decision agreed. No answers were paired by screen position.

## Preregistered result

D means one evidence-supported direction under the form rules. N means a definite exclusion of all four offered directions. All observed N entries recorded a stationary target. U means unresolved or declined. M is explicitly unusable media. Both D and N are definite. Coverage counts only samples inside the original inclusive question interval. Each first-round clip displayed the same eight images.

| In-window images | Pairs | Retained | Revised | Now uncertain | Newly decidable | Still uncertain | Missing | Same D / both D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3 | 0 | 0 | 0 | 3 | 0 | 0 | Undefined |
| 1 | 3 | 1 | 0 | 0 | 2 | 0 | 0 | Undefined |
| At least 2 | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 2 / 2 |
| All | 9 | 4 | 0 | 0 | 5 | 0 | 0 | 2 / 2 |

The zero-image layer had two U to D and one U to N. The one-image layer had two U to D and one N to N. The higher layer had two identical D to D and one N to N. Overall, definite entries rose from four to nine in the structured fields. Exactly two pairs supported a unique direction in both views, with zero switches among those two. The two low-coverage layers have no D/D denominator. Their expansion count of 0/6 uses all selected low-coverage questions. Repeated exclusions and the two higher-coverage direction pairs cannot trigger expansion.

All five initial U responses reached the target identity step. Four could not confirm the same target across the interval under the continuity question. The fifth reached the landmark step but had no cited later picture and no confirmed later landmark position. That item also contained the film direction discrepancy described below. Available exterior timestamps do not establish that the target can be recognized at those timestamps. The sequence of controls can also constrain what the reader manages to record.

## Interface feedback and sensitivity

The same item drew interface comments in both rounds. Its structured film direction disagreed with the direction explicitly mentioned in its comment. Keep both records. Do not treat the comment as a corrected label or the structured direction as an uncontested judgment. No ground truth adjudication was performed.

A separate offline Chrome 159 test on the four fictional items reproduced the two dependencies without touching a real form. A before-image and an interior image left only the unresolved option for the later landmark. A strictly later citation enabled all nine positions. A single-axis component enabled just that axis as principal direction. A compatible diagonal enabled both constituent choices. Changing components cleared the old direction. No console or page errors occurred. This explains the recorded control states. It cannot reconstruct an unlogged click sequence or establish motion in the footage.

**Exploratory sensitivity check.** Holding every pair in its original layer and counting the disputed film direction as U changes one U to D into U to U. The totals become four retained, four newly decidable, one still uncertain and zero in the other three categories. Definite film entries fall to eight of nine. Three new directions and one new exclusion remain. The expansion decision is unchanged. The primary locked table remains intact.

## Implications

Pause low-coverage expansion. First check cross-image identity and visibility at the actual sampled times and make disabled choices explain their prerequisites in any future edition. A direction chosen independently can be checked for consistency and a mismatch recorded without silently changing either field. This is a design recommendation. No additional case, run or formal questionnaire was authorized by the analysis. Fixed order, repeated viewing, one reader, small strata and interface dependencies prevent causal claims, physical accuracy estimates or automatic rejection of all low-coverage questions. This result supplies no training labels.

## Execution and review

The instructor main remained at `6d4537e`, PC review checkout `35a647a`, lab and personal research branch `ce61b5a`. The research sources and records were local working files. The lab used the existing `spatial-course` environment with Python 3.12.16, the unchanged 02A cache and registered order seeds. The PC used Python 3.13.5, PyAV 16.1.0 and Pillow 13.0.0. No new seed, GPU, checkpoint, inference, validation data, held-out source, perception run, training, export of labels or push was used. The lab run and prior receipt directories occupied 436,112,297 and 15,418 apparent bytes before record maintenance. No quota tool was available.

| Stage | Wall seconds | Peak KiB | Evidence |
| --- | ---: | ---: | --- |
| Targeted regression | 2.97 | 127804 | 122 tests passed, lint passed |
| Second return | 12.92 | 743004 | Original, decision and external receipt |
| Reverification and matching | 12.38 | 745832 | All nine registered pairs |
| PC independent replay | 24.96 | Unmeasured | 72 exact picture matches and identical states |

The final lab module `research/src/course_human08_close.py` has SHA-256 `[digest retained locally]`. An unused import was removed after the first synthetic test. The aggregate JSON has SHA-256 `[digest retained locally]`. The caller compared the private result digest with the lab file. Originals, ordered direction details, mappings, notes, media and receipts remain private.

```bash
umask 077
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR="$R/tmp"
export PYTHONPATH="$PWD/research/src:$PWD/spatial_pipeline/src:$PWD/research/tests"
ruff check --no-cache research/src/course_human08_*.py research/tests/test_human08_*.py --output-format concise
python -B -m pytest -q -p no:cacheprovider --basetemp "$R/tmp/review-tests" research/tests/test_human08_*.py research/tests/test_course_r08_*.py
# Separate requests through private standard input, accept followed by compare.
python -B research/src/course_human08_close.py
```

The private PC tools were `close_courier.py accept`, `close_courier.py compare`, `check_pairs.py`, `aggregate_pairs.py` and `render_pairs.py`, each called with Python and `-B`. The local owner-only review page was checked offline at 1280 and 390 px with all media references, filters and citation navigation. Codex handled custody, analysis and documentation. The architect audited the handling of prior contact. A practice tutor supplied the independent PC counter, checked 147 synthetic layer/state combinations and reproduced the UI dependencies. The core reviewer examined the exception path, synthetic transitions, denominators and anonymized interpretation. Human decisions came solely from the reader.

*Public snapshot. Full local fingerprints and private paths are omitted.*
