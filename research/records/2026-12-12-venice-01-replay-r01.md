# Venice 01 CPU replay · r01

## Prediction frozen before replay

2026-12-12T22:36:03+08:00 · Asia/Shanghai · lab4090 / 20261212-venice-01-replay / r01 · PC M09 · parent [20261212-venice-01](20261212-venice-01.md).

The [PC review](20261212-venice-01-pc-review.md) and M05 predict 9, 10, 3, 5 and 3 of 30 geometry frames with 0, 1, 2, 3 and 4 visible tracks respectively. The stronger prediction is exactly six frames with two usable references and at most one on the other 24. Either a different count or a frame with at least three usable references refutes it. Count after anchor and name checks, before geometry and overlap. The baseline totals are 30 reference failures plus six overlaps for T1 and 102 reference failures for T2. A match of totals alone cannot establish the per-frame claim. This check is prospective relative to this replay. The pilot and automated answers were already known.

Use the unchanged archived frames, prompts, masks, geometry, order and manifest configuration. No intervention or new perception. Retain the overlapping five-minute Venice example and the short excerpt in one source group. Stop dependent checks and local review preparation on any unresolved integrity or item mismatch.

Prepare review materials locally only. Transfer requires separate approval. If a new run is approved, try a disjoint 30 s segment of the same source before an independent route.


## Run record and evidence boundary

**Measured 2026-12-12, Asia/Shanghai.** The private CPU replay started at 22:36:27 with the resource check. The local review packet was verified by 22:44:07. Operator was Codex on the lab host. The [original pilot](20261212-venice-01.md#L59) remains the only perception run. No new footage, inference, GPU use, training, formal loader, remote Gemini session or external handoff. This is a diagnostic sample with no held-out split.

- **Kit.** Read the root instructions first. The six ordinary files were isolated in a fresh owner-only location outside the checkout for validation and execution. The ZIP was initially unpacked in a fresh private ignored staging area before relocation. No independent sender digest was supplied. The internal SHA-256 list passed 5/5, a transfer-integrity check with no source authentication. The unmodified replay script SHA-256 was `6df953722f5df95dc58efbda36d5f969b2c4bd4c4d15e742d4f89281c5748624`.
- **Version.** Personal `research/venice-4090-pilot` at `5fc5df1e4654d7465a6d5c215dc1d7a0dea93409`, with just the supplied untracked archive at entry. Public teacher HEAD and original baseline were `main` at `ec26c02abfe30bec18208610210369c81e43fae5`. The clean instructor pipeline tree was `53ccd4628c73463012c990ac17b09b05dceb9a72`. Used [course instructions §§3–8](../../spatial_pipeline/README.md) on that tree.
- **Patch.** SHA-256 `10e30fb04d85db8c8db79693e3dde74b16af32383aeda12a94a199eb76019b66` matched. Only the clean status page and the then-absent [PC snapshot](20261212-venice-01-pc-review.md) were targets. Reverse check failed as expected on the archive. Forward check succeeded. Applied once without staging. Superseded steps 1 and 3 immediately in the [current action](../../PROJECT_STATUS.md#current-action--2026-12-12--venice-01). The snapshot records historical recommendations. Preserved the original ZIP and template. A byte-identical [template copy](REPORT_NOTE_TEMPLATE.md) is now available to future sessions.
- **Inputs.** One DORA WalkingTours Venice file 44469489, requested interval [60, 90) s. See [attribution and permissions](20261212-venice-01.md#L12), [input hashes](20261212-venice-01.md#L61) and [pilot setup](20261212-venice-01.md#L80). Rechecked full source, prepared example, retained input, clip and exported media. The four short copies matched byte for byte by digest. The expected manifest SHA-256 `afbfe29851383413de8ac658cd53b4413b8f73fee00de1e6119c1da2858b8b3c`, run YAML `ae8f17aede73b468e8e8c274b5c90ced5553e1efeda9dee9fc660a004202d1b9` and resolved YAML `2e9f98ae2925611afa5b92338b8b17aee73afffc47e1625fcf7c82a1bb7feaf6` matched. One original parent, one clip digest, one manifest source, no excluded copy. Original exit 0, completed 1, resumed 0, failures 0, duplicate inputs 0. No split or cross-split performance claim.
- **Controls.** Archived Qwen2.5-VL discovery, SAM 3.1 Multiplex tracking, MoGe-2 depth and DA3 poses with direct fusion. Checkpoint provenance remains in the [pilot inventory](20261212-venice-01.md#L55). No model loading required. Used manifest QA configuration, seed 0, cap 100 per task across the batch, 5 Hz tracking, 1 Hz geometry, five discovery frames and eight prompts. Caps did not bind.
- **Environment.** Conda `spatial-course`, Python 3.12.16, NumPy 1.26.4, SciPy 1.17.1, PyAV 16.0.1, Pillow 11.3.0. Installed torch 2.7.1+cu126, torchvision 0.22.1+cu126 and xformers 0.0.31 per package metadata. See [pilot inventory](../env/20261212-spatial-course.txt). CUDA was hidden. Driver, device health and current GPU availability were outside scope. Free space was about 223 GiB on root and 204 GiB on shared storage, with 469 GiB RAM available. Personal quota remained unconfirmed.

### Commands and measurements

Private variables below represent the verified repository, external kit, original run, original data root, earlier private pilot tools, new private review workspace and motion subdirectory. Helper scripts and detailed outputs remain local. Use a fresh destination for any new revision. The packet step has already completed. Do not repeat it for this receipt.

```bash
umask 077
(cd "$KIT" && sha256sum -c SHA256SUMS)
cd "$REPO"
git status --short --branch
git rev-parse HEAD HEAD:spatial_pipeline
git status --porcelain=v1 --untracked-files=all -- spatial_pipeline
git ls-remote --symref https://github.com/mingrui-wu/UCAS-ML-Course-Project.git HEAD
sha256sum "$PATCH"
git apply --stat "$PATCH"
git status --short -- PROJECT_STATUS.md research/records/20261212-venice-01-pc-review.md
git apply --reverse --check "$PATCH"
# Historical action only, after checking the archive, targets and prior receipts.
git apply --check "$PATCH" && git apply "$PATCH"
# The authorization correction and prediction were saved before replay.
sha256sum "$RUN/course-output/dataset/manifest.json"
conda activate spatial-course
export ROOT="$REPO" AUD DATA RUN
PY="$(command -v python)"
MOTION="$AUD/motion"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export run_id=20261212-venice-01
cd "$REPO/spatial_pipeline"
export PYTHONPATH="$PWD/src"
/usr/bin/time -v -o "$AUD/time.txt" python -B "$KIT/lab_replay.py" "$RUN/course-output" --input-video "$DATA/input/wtours_venice_30s.mp4" > "$AUD/replay.json"
python -B "$WORK/check_pilot.py" > "$AUD/pilot.json"
python -B ../gemini_demo/scripts/preflight.py --data "$RUN/course-output/dataset" --dataset spatial_qa > "$AUD/preflight.txt"
python -B "$AUD/items.py" > "$AUD/items.txt"
PYTHONPATH="$PWD:$PWD/src" python -B "$AUD/static.py" > "$AUD/static.txt"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/src" "$PY" -B "$MOTION/audit_motion.py" "$RUN/course-output" "$MOTION/motion.json"
MPLCONFIGDIR="$AUD/mpl" MPLBACKEND=Agg PYTHONPATH="$PWD:$PWD/src" python -B "$AUD/diagnostics.py"
python -B "$AUD/packet.py" > "$AUD/packet.txt"
```

The motion helper used the activated interpreter as `PY` and ran independently. Its wall time and RSS were reported by the executing agent from the terminal. Only the main replay retained a timing file. Commands above group the checks by purpose. Private FFmpeg previews used only archived frame PNGs. The first schema probe assumed a `tracks` array in geometry metadata. Inspection showed `objects` and `observations`, with `tracks` in tracking metadata. Used that mapping for all checks. The optional ffprobe executable was unavailable. PyAV supplied stream metadata and presentation timestamps. Neither issue required an install or a change to the original data.

| Check | Result | Wall time / peak host RSS | Storage |
| --- | --- | --- | --- |
| Supplied CPU replay with separate input | Exit 0, matched | 14.92 s / 112,128 KiB | Private JSON and timing |
| Independent motion audit | Exit 0, both teacher records and counters reproduced | 15.59 s / 141,496 KiB | Private code and interval ledger |
| Decode, export checks, discovery, plots and review staging | Passed, including local preflight | Not separately timed | 5,349,322 bytes of review files at staging, 58,796,786 bytes in the separate packet including its checksum list |

No GPU allocation or VRAM measurement. These are overlapping CPU checks of existing output. The storage figures count logical file bytes in the two new private directories at that checkpoint. The kit, original run and working tree are excluded.

## Export and three clocks

The supplied script verified the expected manifest, recorded video and metadata, separate input, exported video copy, clip timing and T1/T2 counters. Its `matched` status has that limited meaning. Additional checks covered the entire file inventory, hashes for all four registered artifacts, confined relative paths, registration and exact ShareGPT correspondence. Each of two rows had one user question with one video placeholder, one assistant answer and the same single video. Local [preflight](../../gemini_demo/scripts/preflight.py) passed for two samples and one video. FFmpeg decoded the entire export. PyAV also decoded the staged copy. Both [QA IDs](../../spatial_pipeline/src/spatial_pipeline/qa/generate.py#L55) were reconstructed from the ordered identity fields and matched the archived record. Both canonical questions matched the exact templates, evidence times, visible object membership and replayed records.

| Clock | First and last decoded frames | Interpretation |
| --- | --- | --- |
| Original source within [60, 90) | 60.009950 s to 89.989900 s | Actual retained PTS, separate from the requested cut |
| Prepared MP4 | 0.016000 s to 29.995950 s | Duration 29.996633 s, 1920 × 1080, time base 1/60000 s |
| Question clock | 0 to 29.979950 s | Decoded PTS minus first PTS. Prompt times round to two decimals |

Both decodes yielded 1,798 frames in the interval with identical relative PTS and a 1,001-tick increment. Matched by in-window order. On 160 × 90 block-averaged luma grids the median per-frame mean absolute difference was 0.209 and maximum 0.451 in 8-bit levels. This supports alignment across the re-encode. Original RGB pixel identity was never assumed. The [sampling rule](../../spatial_pipeline/src/spatial_pipeline/modules/dataloader.py#L32) reproduced all 150 tracking and 30 geometry frames. A separate **simulation** selected the first frame at or after each half-second tick, capped at 60 per [§8](../../spatial_pipeline/README.md#L238). It contained all 30 geometry indices and seven frames in the accepted T3 evidence interval, including the four geometry observations. Actual training sampling, resizing and answerability remain unknown. The demo's two-frame cap only exercises the workflow.

## Static replay

Both predictions matched on the same clip. In temporal order the 30 frames had 13 distinct geometry tracks, 43 observations and three distinct usable tracks across the entire clip. Only two of the three were ever usable together. Neither static task yielded a valid candidate.

| Count in a geometry frame | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Visible tracks, predicted frames | 9 | 10 | 3 | 5 | 3 |
| Visible tracks, measured frames | 9 | 10 | 3 | 5 | 3 |
| Usable references, measured frames | 20 | 4 | **6** | 0 | 0 |

**Retrospective correction to the prediction rationale.** The frozen prediction above is preserved. With the [teacher enumeration rules](../../spatial_pipeline/src/spatial_pipeline/qa/generate.py#L83), the old totals already imply the six-frame count. If a frame has u usable references, its ordered T2 count after naming is u(u−1)(u−2). The sum is zero, so every u is at most two. The remaining 36−30 T1 pairs therefore imply exactly six frames with u = 2. Likewise, 19 frames below two tracks and 22 below three imply three two-track frames and eight with at least three. Those eight contribute 33 pairs and 17 unordered triples. Starting with three tracks in each leaves nine excess pairs and nine excess triples. A fourth adds three of each, and a fifth would add more triples than pairs. Hence exactly three four-track frames. The 43 observations fix the one-track and empty counts. This is a reproducibility check. The new evidence locates the failures in specific frames and links them to masks and selection.

### Frame ledger

Each row below describes **each** listed geometry index. A range is inclusive. The private timeline retains full PTS. A means only anchor-ineligible, C only name collision, AC both flags on one observation, U a usable reference. Empty names and unset anchor flags both occurred zero times. Depth counts use the full observation set before reference filtering. T1 entries give first failures at reference / overlap. T2 entries count ordered triples failing reference. Zero candidates on a sparse frame count separately as unavailable.

| Geometry index | Decoded frame | Visible | A | C | AC | U | Valid depth and world point | T1 ref / overlap | T2 ref | Shared pixels of main pair |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 1 | 1 | 0 | 0 | 0 | 1 | 0 / 0 | 0 | — |
| 1 | 60 | 2 | 0 | 0 | 0 | 2 | 2 | 0 / 1 | 0 | 205 |
| 2 | 120 | 2 | 0 | 0 | 0 | 2 | 2 | 0 / 1 | 0 | 155 |
| 3 | 180 | 3 | 1 | 0 | 0 | 2 | 3 | 2 / 1 | 6 | 141 |
| 4 | 240 | 4 | 1 | 1 | 1 | 1 | 4 | 6 / 0 | 24 | 120 |
| 5 | 300 | 3 | 1 | 0 | 0 | 2 | 3 | 2 / 1 | 6 | 150 |
| 6 | 360 | 3 | 1 | 0 | 0 | 2 | 3 | 2 / 1 | 6 | 158 |
| 7 | 420 | 3 | 1 | 0 | 0 | 2 | 3 | 2 / 1 | 6 | 125 |
| 8 | 480 | 4 | 1 | 1 | 1 | 1 | 4 | 6 / 0 | 24 | 325 |
| 9 | 540 | 1 | 1 | 0 | 0 | 0 | 1 | 0 / 0 | 0 | — |
| 10–16 | 600, 660, 720, 780, 840, 900, 960 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | — |
| 17–19 | 1019, 1079, 1139 | 1 | 1 | 0 | 0 | 0 | 1 | 0 / 0 | 0 | — |
| 20 | 1199 | 1 | 0 | 0 | 0 | 1 | 0 | 0 / 0 | 0 | — |
| 21 | 1259 | 1 | 0 | 0 | 0 | 1 | 1 | 0 / 0 | 0 | — |
| 22–23 | 1319, 1379 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 | — |
| 24–25 | 1439, 1499 | 1 | 1 | 0 | 0 | 0 | 1 | 0 / 0 | 0 | — |
| 26 | 1559 | 3 | 0 | 0 | 3 | 0 | 3 | 3 / 0 | 6 | — |
| 27 | 1619 | 4 | 2 | 0 | 2 | 0 | 4 | 6 / 0 | 24 | — |
| 28 | 1679 | 2 | 2 | 0 | 0 | 0 | 2 | 1 / 0 | 0 | — |
| 29 | 1739 | 1 | 1 | 0 | 0 | 0 | 1 | 0 / 0 | 0 | — |
| **Totals** | **30 frames** | **43** | **18** | **2** | **7** | **16** | **42** | **30 / 6** | **102** | **8 co-visible frames** |

The [name check](../../spatial_pipeline/src/spatial_pipeline/qa/generate.py#L29) counts aliases from all visible tracks, including those ineligible at the anchor. For each failed candidate take the union of the observation flags once. A candidate with both flags can get them from different members.

| Denominator | Anchor only | Collision only | Both | Total with a reference failure |
| --- | ---: | ---: | ---: | ---: |
| 43 observations | 18 | 2 | 7 | 27 |
| 36 T1 unordered frame-pairs | 12 | 2 | 16 | 30 |
| 102 T2 ordered frame-triples | 24 | 0 | 78 | 102 |

- **T1.** 19/30 frames lacked a pair. In the other 11, 30 of 36 pairs failed naming. The same pedestrian and carried garment formed the six survivors at decoded frames 60, 120, 180, 300, 360 and 420. All six passed geometry and shared 125–205 pixels, above the inclusive 32-pixel rejection threshold. At 240 an extra garment name collided and at 480 an extra pedestrian name collided. The main masks still intersected by 120 and 325 pixels, respectively. Those two pairs had already failed naming. No extra overlap rejections should be added. Intersecting pixels back-project to identical surface points, so relaxing the threshold could manufacture near-zero distances.
- **T2.** 22/30 frames lacked three tracks. The other eight supplied 5 × 1 + 3 × 4 = 17 unordered triples. Six viewpoint assignments per triple yielded 102 candidates. All failed naming. None reached the separation or angular tests. Lowering angular margins cannot recover these cases.
- **Geometry.** Applied [depth criteria](../../spatial_pipeline/src/spatial_pipeline/qa/geometry.py#L12) to all 43 geometry masks. Each needs at least 64 positive finite depth pixels covering at least half the mask. One bird observation at frame 1199 had 0/536 and no world point. It was alone. No static candidate failed at the geometry gate. This local defect and the lack of a usable third reference have different effects.

### Discovery and anchoring

The primary agent inspected unmarked RGB first in this replay, with prior exposure to the PC hints and original report. These visual impressions are AI observations. The five indices are zero-based positions in the sorted geometry list. Only these five received discovery calls. The other 25 empty phrase lists are placeholders. The [selector](../../spatial_pipeline/src/spatial_pipeline/pipeline.py#L115) reproduced all eight ordered prompt and discovery-frame pairs from 16 parsed phrases. It prioritized index 21 by the count of phrases starting with non-person terms, took its three eligible phrases and filled the remaining slots round-robin. One group phrase was filtered at index 0.

| Index | Decoded frame | Clip seconds | Unmarked RGB cues | Parsed / selected | Nonempty forward anchor counts per selected prompt | All visible / usable here |
| ---: | ---: | ---: | --- | ---: | --- | ---: |
| 0 | 0 | 0.000000 | Dark shirt and backpack, trees, arched facade | 2 / 1 | 0 | 1 / 0 |
| 7 | 420 | 7.007000 | Yellow top, dark garment on arm, neighbor in turquoise trousers | 3 / 2 | 1, 1 | 3 / 2 |
| 14 | 840 | 14.014000 | Blue top and shorts, cream top with striped skirt and hat, burgundy top | 5 / 1 | 0 | 0 / 0 |
| 21 | 1259 | 21.004317 | Dark shirt and sunglasses, bird, taxi sign and hat display | 3 / 3 | 0, 1, 0 | 1 / 1 |
| 29 | 1739 | 29.012317 | Navy top, sunglasses, porter cart and hat display | 3 / 1 | 0 | 1 / 0 |

Short descriptors below summarize the saved prompts in selection order. A retained track can occur away from its own anchor. Mask counts span the clip. The last column counts masks from that prompt at its own anchor. The tracked and geometry views overlap and must not be summed.

| Prompt cue | Index | Forward anchor / matched reverse counts | Retained tracks / eligible | Tracking masks | Geometry masks | At anchor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dark shirt and sunglasses | 21 | 0 / 0 | 1 / 0 | 17 | 3 | 0 |
| Bird in flight | 21 | 1 / 1 | 1 / 1 | 11 | 2 | 1 |
| Taxi stand and sign | 21 | 0 / 0 | 0 / 0 | 0 | 0 | 0 |
| Dark shirt with backpack | 0 | 0 / 0 | 4 / 0 | 74 | 16 | 0 |
| Yellow shirt | 7 | 1 / 1 | 4 / 1 | 55 | 11 | 1 |
| Blue jacket | 14 | 0 / 0 | 0 / 0 | 0 | 0 | 0 |
| Blue shirt and sunglasses | 29 | 0 / 0 | 1 / 0 | 11 | 2 | 0 |
| Dark jacket on arm | 7 | 1 / 1 | 2 / 1 | 43 | 9 | 1 |
| **Totals** | | **3 / 3** | **13 / 3** | **211** | **43** | **3** |

At 14.014 s the visual cues agreed with the PC hints, but the five parsed descriptions concerned a blue jacket, a phone user, a walking person in blue, a white shirt with brown backpack and a red shirt with sunglasses. Only the blue-jacket phrase was selected. It produced no saved nonempty forward anchor and no track. Matching the other phrases to exact pedestrians would require evidence absent here. Two hat wearers had brownish bags. No saved discovery phrase specified a straw hat and brown bag. The hat display at index 29 was described but unselected. The taxi stand at 21 was selected but yielded no track. These are distinct losses.

All 211 registered masks were readable, boolean, nonempty and on the expected grid. All 43 geometry observations matched the tracking map and [viewer masks](../../spatial_pipeline/view_results.py#L40). The [SAM record](../../spatial_pipeline/src/spatial_pipeline/modules/sam31.py#L163) shows five zero-anchor passes, three singletons and no multiples. The singleton passes also had reverse matches. No cross-prompt duplicate suppression was recorded. Counts refer to nonempty forward anchor masks after filtering. They cannot recover raw model replies, confidence, discarded masks or physical identity. Tracking metadata, depth arrays and masks lack independent file digests from the original manifest. Consistency with the hashed geometry metadata constrains these findings but cannot authenticate those files individually. No causal attribution to the whole source, model internals or hardware follows.

## Motion and local review

The [motion generator](../../spatial_pipeline/src/spatial_pipeline/qa/generate.py#L158) reproduced both canonical records in full. A separate interval enumeration matched every first-failure count. Only the assigned private review area holds the per-window ledger, overlays, anonymous mapping and automatic labels from this verification.

**T3 object motion.** Of 13 tracks, eight had fewer than four reliable observations. The other five gave 42 overlapping windows. The manifest's 49 rejections combine eight track-level exclusions and 41 window failures. There were no additional duration or coverage exclusions among windows with at least four observations. The [motion test](../../spatial_pipeline/src/spatial_pipeline/qa/geometry.py#L68) uses the initial camera frame. It checks net horizontal displacement ≥0.8 model m, coherence ≥0.65 and clearance from the inclusive 12° ambiguity band. It then checks the reference against competitors across the interval. Windows are correlated.

| Track cue and clip span in seconds | Windows | Short displacement | Low coherence | Angle margin | Reference | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Backpack cue, 3.003–9.009 | 10 | 5 | 4 | 0 | 1 | 0 |
| Backpack cue, 24.007–27.010 | 1 | 0 | 0 | 0 | 1 | 0 |
| Backpack cue, 26.009–29.012 | 1 | 0 | 0 | 0 | 1 | 0 |
| Pedestrian, 1.001–8.008 | 15 | 0 | 0 | 14 | 0 | 1 |
| Carried garment, 1.001–8.008 | 15 | 0 | 0 | 14 | 1 | 0 |
| **Total** | **42** | **5** | **4** | **28** | **4** | **1** |

- Evidence came from decoded frames 60, 120, 180 and 240 at 1.001, 2.002, 3.003 and 4.004 s. Span 3.003 s, maximum gap 1.001 s. Inspection of 16 tracking samples across the interval showed a consistent yellow top, dark garment and neighboring pedestrian. No clear identity switch or total occlusion was visible at these samples. Detached mask islands inflated early boxes. Restricting to the largest connected component at both 4- and 8-connectivity changed the angle by 0.037° and retained the class with 0.489° clearance.
- Net displacement was 3.790 model m with coherence 0.9504. The original clearance was **0.526°**. Rotating the displacement by 1° toward the nearest ambiguity band would reject it. Rotating 1° away would retain it. Touching the boundary already rejects the window. For a fixed origin, 3.790 × sin(0.526°) ≈ 0.035 model m is the shortest horizontal endpoint change to that boundary. This sensitivity calculation gives neither the actual measurement error nor evidence for a different answer.
- **Static control unavailable.** The 13 geometry tracks carried ten person descriptions, two garment descriptions and one airborne bird description. RGB shows landmarks, but the selected taxi stand has no track and the hat display was unselected. No verified static track with sufficient observations was available. Eligible static windows and filtered static windows could not be studied. The false-motion rate is unknown.

**T4 camera motion.** The 30 camera poses span 0–29.012317 s. Leading gap 0, trailing gap 0.984317 s, largest gap including endpoints 1.001 s against 1.6 s allowed. Recomputed [translation headings](../../spatial_pipeline/src/spatial_pipeline/qa/geometry.py#L84) from the entire estimated 35.151 model m horizontal path. Six equal arc sections of about 5.858 model m gave chord lengths 5.857, 5.850, 5.854, 5.793, 5.765 and 5.855. Each exceeded the 1.953 consistency floor, and both endpoint chords exceeded 0.5. Signed intermediate changes were −5.211°, −1.142°, +6.414°, +16.089° and −15.339°. Their absolute sum was 44.195°. Subtracting the absolute endpoint difference of 0.810° gave 43.385°, below the 65° limit. All gates passed. Counteracting bends matter even when the endpoint difference is small. Pose drift, visible-surface bias, direct-fusion scale agreement and true 3D motion remain unresolved.

### Review readiness

Integrity and item checks preceded preparation. The fresh owner-only packet outside Git and the run tree passed checksums on 15 files excluding its checksum list, full media decoding and two exact question round trips. The anonymous area contains one byte-identical unmarked video, random identifiers, original English questions with options and a time-origin note. No labels, overlays, links to the originals, hashes or internal identifiers appear there. A separate internal area holds the join on dataset version, QA ID, video SHA-256 and SHA-256 of the exact UTF-8 question without a video placeholder or normalization. It also holds separate response and decision templates, initial labels, sampling timeline, geometry, plots and the protocol. Physical paths and individual file checksums remain private. The owner can access both areas. Isolate access before any later authorized review.

No transfer occurred. **Human review 0/2.** Keep 0, answer-only correction 0, rewrite or exclude 0, pending 2. Anyone exposed to the kit, report or labels is ineligible for these blind responses. Before reveal, independently lock the response or abstention, supporting clip times, answerability, viewed evidence, rationale and exposure status with a timestamp and digest. Reveal the initial label only afterward. Preserve the original response and record adjudication separately. Full RGB diagnostics cannot certify formal sampled-frame answerability.

### Verification and corrections

The read-only `core_reviewer` independently verified the short copies, export, local packet, 1,798 decoded frames, pixel equality for the 30 geometry images and in-memory re-encoding matches for the 150 tracking previews. Independent back-projection recovered all 42 valid world centroids to within 4 × 10⁻¹⁴ model m of the stored values. The remaining observation had zero valid depth. Static counts, 42 motion windows, the T3 margin and T4 chord analysis agreed. This is numerical consistency with the stored estimates. No human or external measurement was involved.

The reviewer identified missing helper environment exports in the transcript. Added them, identified the motion timer source and limited the depth-check wording to 43 geometry masks. The primary checked the Markdown rows against the private structured results for all 30 frames, five discovery entries, eight prompt passes and five tracks contributing windows. The primary also rechecked scope, links, privacy, stored checksums and template identity. The review used the [configured roles](../../.codex/config.toml) with `course_architect` and `core_reviewer` on gpt-6.3-astra at xhigh, `source_reader` on gpt-6.2-sol at high and `practice_tutor` on gpt-6.2-sol at xhigh.

**Re-review passed on 2026-12-12** for the CPU replay, sanitized record and local packet. No unresolved technical blocker was found for this scope. The reviewer did not independently check the remote HEAD, terminal-only timing or visual identity. Answer correctness, formal eligibility and transfer approval remain outside that verdict.

## Decision and follow-up

1. Retain both rows as diagnostics. Keep thresholds fixed. Treat the six-frame result as within-clip consistency. The [earlier PC review](20261212-venice-01-pc-review.md#research-decision) is historical. No local-to-PC sync is implied.
2. If separately authorized, change **only the 30 s window** first. In source time order, inspect the existing five-minute example on a 30 s grid, map its timestamps to the original and skip every interval overlapping [60, 90). Select the first window with three distinguishable spatially separated objects at a planned discovery instant and a fixed landmark recognizable at four or more consecutive geometry ticks. Before inference, record the names, times, separation and landmark. Stop and document shortages if none qualifies. Recheck the course revision, personal quota, shared space, scheduler and one-card allocation. Keep source group, encoding, weights, settings, prompt selection policy, sampling, seed and limits fixed. Report valid T1 and T2 separately, each with a threshold of at least one, plus eligible, rejected and falsely accepted fixed-object windows. A positive case demonstrates feasibility on this source. A null case does not exclude other windows. This targeted search cannot estimate route-wide yield. Only then consider an independent route.
3. Preserve the PC proposal on **answer-only corrections to viewer-relative position questions**. Teacher T2 changes viewpoint. T3/T4 remain diagnostics. PC reports nine earlier questions across three sources, five rewrites and no answer-only correction, with human review pending. Plan ten questions per development route on three routes and, only if no corrections, three additional routes at ten each. Keep development separate. Group by original video, route and near duplicates before selection. Freeze formal samples, English choices and wording, sampled RGB, initial model and prompt. Reconfirm the official training and assessment protocol before deciding. If frozen formal answers differ, match B/C data, order, seeds, optimization, steps and evaluation. If B=C, tune the common data once and compare with base A. This cannot estimate the correction effect. Selection experiments answer a different question. No experiment in this paragraph was launched.

## 20261212-venice-01-replay · Venice static QA audit · r01

- **Identity** — 2026-12-12, Asia/Shanghai, lab4090 / 20261212-venice-01-replay / r01. Parent run 20261212-venice-01. PC M09, prediction M05.
- **State and destination** — Measured CPU replay, results and analysis. Local preparation complete. Human review pending.
- **Question and rationale** — Why did static QA yield zero rows? Saved artifacts allow a check before spending GPU time or changing thresholds.
- **Prediction and comparison** — Hold clip, instructor tree and QA settings fixed. Expect six frames with two usable references and at most one elsewhere. This is a same-sample check within one Venice source group.
- **Provenance** — Kit 5/5 checks passed. Historical two-document patch applied once and scope corrected. Teacher ec26c02, archive 5fc5df1. Expected manifest, separate input, export, both QA IDs and clocks matched. See [run record](#run-record-and-evidence-boundary) and [export checks](#export-and-three-clocks).
- **Observation** — The script matched 30 frames, 13 tracks and 43 observations. Visible counts 0–4 occurred in 9/10/3/5/3 frames. Usable counts 0–2 occurred in 20/4/6. T1 lost 30 of 36 pairs to references and six to overlap. T2 lost all 102 ordered triples to references. Additional checks found two earlier collisions among eight co-visible person–garment frames. T3 cleared the exclusion band by 0.526°. T4 passed six-section and coverage checks.
- **Interpretation and limits** — The six-frame prediction held. Saved phrases and masks locate failures, with no independent original hashes for tracking, depth or masks. Static controls, metric truth and formal sampled-frame coverage remain open.
- **Decision and next test** — Prepare review materials locally only. Transfer requires separate approval. If a new run is approved, try a disjoint 30 s segment of the same source before an independent route.
- **Report sentence** — On one Venice clip, no frame supplied three usable references and every remaining two-reference pair failed mask separation. Use the [frame ledger](#frame-ledger) for aggregate reporting only.
- **Review and AI assistance** — Codex coordinated the kit replay, unmarked RGB inspection, export and local packet checks. The architect assessed the design, the source reader traced the gates, the practice tutor audited motion and the independent reviewer checked reproducibility. Human review 0/2. Two pending. Anyone previously exposed is ineligible for blind review.
- **PC handoff** — Link `research/records/2026-12-12-venice-01-replay-r01.md` to M09 and M05. Retain the two diagnostic rows as pending. Identify unexposed reviewers and obtain the official sampling specification before assessing training coverage.
