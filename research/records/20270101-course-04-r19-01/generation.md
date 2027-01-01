# Course 04 r19 generation and sampling results

Five authenticated r16 development caches completed the registered CPU-only comparison at local repository HEAD `ce61b5a482673605a683f1fd1a427b0791c1d993`. The sixth historical method position remains failed with unknown yield. G0 reproduced the original ordered canonical byte stream at teacher seed 0 and 2,000 per task. G1 re-ranked unchanged G0 parents using the fixed eight-image timing gate, the number of exactly sampled geometry frames, cached r18 geometric agreement and a seed-42 SHA tie break. G1 retained one representative per proxy evidence unit. Historical ratings played no role in selection.

| Arm | T1 | T2 | T3 | T4 | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| G0 exact teacher replay | 67 | 14 | 199 | 5 | 285 |
| G1 evidence-priority representatives | 22 | 12 | 11 | 5 | 50 |
| G2 newly generated on the original 450-frame view | 0 | 0 | 0 | 0 | 0 |
| G2 first 211-frame view | 7 | 6 | 0 | 0 | 13 |
| G2 second 211-frame view | 3 | 0 | 0 | 0 | 3 |

The five original views expose exact native geometry at frame zero. Each of the ten derivatives has 211 contiguous source frames and eight exact sampled geometry frames. The derivative decoder verified every RGB pixel against the parent frame and every presentation timestamp against a rebased 15 Hz clock. The review used the same unmarked 684×384 image presentation as the prior method study, with timestamps printed outside the image area.

The generator checked authenticated masks, RGB and depth on the same image grid. It used category and visible-color cues only where the recorded rival set allowed a distinct name. T1 required positive D0 and filtered distances with absolute difference at most the greater of 0.5 estimated metres and 25% of the filtered estimate. T2 required agreeing trimmed and erosion-filtered positions and rejected a conflicting plain-mean direction. T3 required complete 1 Hz support inside exact sampled endpoint windows, a stable sampled description, stable visible support, coherence at least 0.75, displacement at least 1.0 estimated metre and a 15-degree direction margin. To hold the direction axes constant through a camera turn, it back-projected each observed mask, transformed its position to world coordinates with its frame pose, then expressed the whole path in the first camera's axes. All thresholds are mechanical screens. The geometry estimates and automatic binding still require independent evidence.

The two short views produced 97 G2 T3 opportunities after the recorded reference and support prechecks. Thirty-two repeated teacher parent semantics. Fifty-six failed visible-area or boundary checks, four failed displacement, three lacked direction margin and two failed coherence. Zero passed. Across both cuts, 199 additional target-window checks lacked an interior or endpoint geometry support and 20 changed their sampled name. Contexts and repeated windows share parents.

Four source clips produced a new G2 candidate. The six ordered T2 rows all represent the same three visible masks at one sampled time on one parent clip. They supply one unordered support context. The ten T1 rows use ten distinct geometry pair-and-time contexts and lack independent metric scale. All 16 rows have new parent role/time keys compared with the 285 original rows. The two derivatives share a parent and the generated rows have development-only status.

The fixed-cost G0/G1 sample has 12 entries per arm across four common clips, including four shared entries read once. A fifth clip has one unmatched G0 card and no G1 draw from the three eligible review tasks. The G2 draw has three T2 cards from the same support context and four T1 cards on three clips. The combined queue has 28 unique answer-free cards. The measured generation and mechanical gates supply the counts above. Independent visual judgments, native loader compatibility, metric accuracy, formal eligibility and training benefit require separate evidence.

## Reproduction

Use the authenticated historical r16 and r18 method artifacts and the existing r19 preregistration. Supply the authorized private run root as `RUN`, a new attempt name and four CPU indices available under the host allocation. The observed command bound four CPU cores and set every numerical worker pool to one thread. Python 3.12.16, PyAV 16.0.1, OpenCV 4.11.0, NumPy 1.26.4 and SciPy 1.17.1 were used. It completed in 181.99 seconds with 444,384 KiB peak RSS and exit 0. All ten derivatives were read back and the final metadata readback verified unchanged G1 rows, disjoint G2 parent keys, retimed sample clocks, positive numeric strings and answer-free review cards.

```bash
umask 077
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/research/src:$PWD/spatial_pipeline/src"
export TMPDIR="$RUN/generation/tmp"
taskset -c "$ALLOCATED_CPUS" /usr/bin/time -v python -u -B \
  research/src/course_r19_generation_run.py "$RUN" "$FRESH_ATTEMPT"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 taskset -c "$ALLOCATED_CPUS" python -B -m pytest \
  -q -p no:cacheprovider --basetemp "$RUN/generation/$FRESH_TEST_DIR" \
  research/tests/test_course_r19_generation.py \
  research/tests/test_course_r18_geometry.py \
  spatial_pipeline/tests/test_spatial_qa.py
```

The final suite passed 39 tests in 1.06 seconds. An earlier synthetic motion fixture failed because it briefly reversed the intended path, then passed after the world positions were corrected. The real run completed on its first attempt. This note contains no raw questions, answers, private media paths, identities or review keys.

## Independent eight-frame screen

An independent fresh AI reader saw 28 anonymized prompts with the original unmarked frame sheets for each of nine views. No answer, QA ID, generation arm, technical diagnostic or previous verdict entered the packet. Four common prompts were scored in both arms from one locked reading. We checked the response lock before joining the private key. The columns below are mutually exclusive.

| Arm and coverage | Cards | Categorical match | Categorical disagreement | Both T1 references localized | Gap | Ambiguous | Inapplicable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 on four common sources | 12 | 1 | 0 | 0 | 5 | 5 | 1 |
| G1 on four common sources | 12 | 1 | 1 | 2 | 0 | 5 | 3 |
| G0 outside common coverage | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| G2 short views | 7 | 0 | 0 | 2 | 3 | 2 | 0 |

The G2 short views provided two localizable numeric questions on one source. All three ordered relative-direction questions lacked sufficient evidence. The two T1 prompts have different physical query keys. The three T2 role permutations share exactly one time and target set. The sampled four T1s span three parent clips, as verified by the private review map. A draft had mistaken four query contexts for four sources. Distinct role/time keys do not establish distinct visual support. The gate requires two sources and remains closed. No claim about metric correctness, real model improvement, comparable same-media effects, or official-loader compatibility follows from these screens.

The categorical matches came from two different non-shared prompts. G1 adds some visible references but has no demonstrated improvement in the number of categorical matches. Screening fixed-budget rows with one reader on this small correlated pool cannot estimate comparative precision. No generated derivatives enter E1.

### Counting correction

The first internal subtotal used the native control unit field for every arm. That field is empty for derivatives, collapsing the two positive short-view contexts into one. The archived original subtotal is superseded. The [scorer](../../src/course_r19_screen.py) counts G2 by parent, task, unordered physical target set and exact parent query frames. The [recomputed table](comparison.json) now records two localized contexts on one source. Native G0/G1 continue to use task-specific evidence units, including ordered T2 roles. This correction leaves the source gate unchanged.
