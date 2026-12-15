# Venice 01 · PC audit and return to the lab

> Historical PC review, public edition. The [lab replay](2026-12-12-venice-01-replay-r01.md) and [second window](20261212-venice-02.md) supersede the sequence below. The original handoff remains private. This version omits item keys and answer details. No transfer is authorized by this note.

Reviewed 12 December 2026 (Asia/Shanghai). The engineering pilot passed for one clip. Keep its two rows in the diagnostic set pending review. The pilot measured data generation. The next decision concerns which training labels can be checked and corrected under a fixed budget.

| Anchor | Verified identity |
| --- | --- |
| Personal branch at review | [5fc5df1](https://github.com/780308/UCAS-ML-Course-Project/commit/5fc5df1e4654d7465a6d5c215dc1d7a0dea93409), run `20261212-venice-01` |
| Parent and instructor main | [ec26c02](https://github.com/mingrui-wu/UCAS-ML-Course-Project/commit/ec26c02abfe30bec18208610210369c81e43fae5). Git trees for `spatial_pipeline` and `gemini_demo` and the tutorial blob match. The Git blobs of the [profiler](../src/profile_course.py) and [course YAML](../../spatial_pipeline/configs/course.yaml) match both SHA-256 values in the run record. |
| Source group | DORA Venice, file `44469489`, original interval [60, 90) seconds. Keep the overlapping five-minute example in the same group. |
| Lab artifacts | [Run record](20261212-venice-01.md) and [stage CSV](20261212-venice-01-stages.csv). Expected private dataset manifest SHA-256 `afbfe29851383413de8ac658cd53b4413b8f73fee00de1e6119c1da2858b8b3c`. |

## What the PC could check

The PC read the published summaries, source, course tutorial and proposal. It did not rerun GPU inference. The lab recorded 155 passing tests, successful decoding and a two-row preflight. The full telemetry, masks, camera matrices, exact exported questions and MP4 are private on the server. The [static preflight](../../gemini_demo/scripts/preflight.py) checks registration, roles, placeholders and media presence. Actual model input, label correctness and cross-route generalization require separate evidence.

- The CSV has 15 distinct nested intervals. The single top-level call took **272.9964 s**. The separate 61.466 s preparation step and process startup fall outside that interval. The course runner copied this prepared MP4. A longer source would exercise the cutter. SAM took **177.1229 s / 64.88%**. The process log summary reports 1,106 device samples and the CSV counts 1,092 within the call. The latter includes 708 during SAM. Overlapping rows cannot be added.
- Sampled whole-card peak was **19,534 MiB / 19.08 GiB** during SAM at 250 ms cadence. Peak live tensor usage was highest during Qwen (16.11 GiB). The lab separately recorded a 16.11 GiB host RSS peak. Recheck actual device availability before each run.
- Net output growth was **768,270,336 bytes / 732.68 MiB**. Depth and pose together account for 474.84 MiB. The training package measured about 54.02 MiB on the lab filesystem. At the same per-clip cost, 120 comparable clips would require about **9.10 hours of serial calls and 85.86 GiB of retained outputs**. This sensitivity estimate excludes raw footage, downloads and temporary storage. It exceeds the **67 GiB shared free-space snapshot** at launch. Remeasure before any expansion. Prefer reusing verified perceptions for QA-only analysis.

## Why the static tasks produced zero rows

The [candidate generator](../../spatial_pipeline/src/spatial_pipeline/qa/generate.py#L83) counts combinations of tracks visible in a geometry frame. Its name filter uses both unique phrasing and [anchor eligibility](../../spatial_pipeline/src/spatial_pipeline/modules/sam31.py#L203). The first failed check takes the count. The 100-per-task caps never bound this run.

| Task | Evidence from the lab record | Consequence |
| --- | --- | --- |
| T1 distance | 19/30 frames had fewer than two tracks. Of 36 pairs over 11 frames, 30 failed reference eligibility and the remaining 6 failed mask separation. | Exported 0. The 8 co-visible person/jacket frames cannot be matched one-to-one to the 6 mask rejections from this summary. |
| T2 relative direction | 22/30 frames had fewer than three tracks. All 102 ordered triples from 8 frames failed at the reference check. | 17 unordered frame-triples × 6 roles. No frame had three simultaneous eligible references. The angular classifier received no candidate. |
| T3 object motion | 8 tracks lacked observations. For the remaining interval counts, 5 failed displacement, 4 coherence, 28 direction, 4 naming, 1 survived. | Keep track and interval counts separate. Overlapping intervals are correlated. |
| T4 ego-motion | 1 eligible trajectory, 1 selected. | One source supplies one path, with no estimate of class accuracy. |

**A checkable prediction for the lab.** Given 43 geometry observations and the reported counts, the histogram for 0, 1, 2, 3 and 4 visible tracks per frame must be **9, 10, 3, 5, 3**. Three frames have exactly two tracks (22 − 19). The other eight multi-object frames contribute 33 pairs and 17 unordered triples. For each count n ≥ 3, C(n,3) − C(n,2) + 2 is non-negative and vanishes only at 3 or 4. Its sum here is 17 − 33 + 16 = 0. This gives five frames with three tracks and three with four. Subtract their observations and the three pairs from 43 to resolve the remaining frames. These are inferred counts pending a direct metadata check. A crowded RGB image can still have few pipeline tracks.

## What the images and geometry support

The PC independently decoded part of the original [DORA WalkingTours video](https://doi.org/10.21942/uva.25189275.v1) using PyAV 16.1.0. File size and the published MD5 in Figshare metadata match the lab record. The PC read the initialization data and DASH fragments 11–17 (zero-based, bytes 41762674–68188011 inclusive). SHA-256 of the seven concatenated media fragments is `1e77fb948930932f0ce3b33ed1016f46e1491f64bd380c5787a07f8790f46ee4`. There were 1,798 decoded frames in [60, 90), from PTS 60.009950 to 89.989900 s. The PC has not verified the full original or the lab MP4. Verify each transfer against its own file digest. Compare the raw source with the lab re-encode by aligning timestamps and checking corresponding RGB views.

- **T3** · The source endpoints omit the queried motion. The estimate clears the direction rejection band by only **0.526°**. Visible surface motion can include occlusion and pose drift. [Geometry](../../spatial_pipeline/src/spatial_pipeline/qa/geometry.py#L68) · [Direct fusion](../../spatial_pipeline/src/spatial_pipeline/modules/fuser.py#L15).
- **T4** · The implementation tests intervening translations in six equal-distance sections. Full path checks require the private translations and time coverage. [Classifier](../../spatial_pipeline/src/spatial_pipeline/qa/geometry.py#L85).
- **Review state** · Both questions have an AI-assisted, answer-aware plausibility check. Human verdicts and exact Gemini frame coverage remain pending. A reader who has seen these answers must record that exposure. Keep a fresh blinded reader for formal evaluation.

## Lab handoff · CPU first

Set `RUN` to the private Venice 01 run directory and export it. From the personal checkout, verify the commit and the teacher HEAD, then run this read-only check on the original lab host. A mismatch is a reason to investigate provenance before extending the run.

```bash
python -I - <<'PY'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import os

out = Path(os.environ["RUN"]) / "course-output"
ds = out / "dataset"
manifest_bytes = (ds / "manifest.json").read_bytes()
assert sha256(manifest_bytes).hexdigest() == "afbfe29851383413de8ac658cd53b4413b8f73fee00de1e6119c1da2858b8b3c"
manifest = json.loads(manifest_bytes)
source, = manifest["sources"]
artifacts = manifest["artifact_sha256"]
assert {"qa_pairs.json", "train.json", "dataset_info.json"} <= artifacts.keys()
for rel, digest in artifacts.items():
    path = (ds / rel).resolve(strict=True)
    assert path.is_relative_to(ds.resolve())
    assert sha256(path.read_bytes()).hexdigest() == digest, rel
metadata = (out / source["clip_dir"] / "metadata.json").read_bytes()
assert sha256(metadata).hexdigest() == source["metadata_sha256"]
clip = json.loads(metadata)
assert (len(clip["frames"]), len(clip["objects"]), len(clip["observations"])) == (30, 13, 43)
counts = Counter(item["frame_id"] for item in clip["observations"])
hist = Counter(counts[f["frame_id"]] for f in clip["frames"])
print("Visible track count -> frames", dict(sorted(hist.items())))
assert hist == {0: 9, 1: 10, 2: 3, 3: 5, 4: 3}
rows = json.loads((ds / "qa_pairs.json").read_bytes())
assert Counter(q["task"] for q in rows) == {"T3": 1, "T4": 1}
for row in rows:
    assert artifacts[row["video_path"]] == source["video_sha256"]
    assert row["metadata"]["timestamps_s"]
PY
```

1. **Lab → PC, private transfer.** Keep the originals immutable. Supply reviewers with pseudonymous IDs, exact wording and options, the timing needed to answer, and unmarked RGB. Keep a separate private crosswalk with QA ID, original-source interval, media hash and clip-relative timestamps. Withhold answer keys, overlays and geometry from the reviewers. For each frame-based decision record sampler implementation, selected indices, PTS and post-resize dimensions. Label provisional sampling as such until the actual training loader is available. Preserve raw logs privately.
2. **PC → lab.** Match on dataset version, QA ID, media digest and exact question/options digest. The [ID formula](../../spatial_pipeline/src/spatial_pipeline/qa/generate.py#L56) excludes question and answer text. Hash the canonical question including choices as UTF-8 with no normalization, before the [exporter](../../spatial_pipeline/src/spatial_pipeline/qa/llamafactory.py#L16) adds `<video>`. Lock the independent response, answerability, evidence times and exposure status before revealing the key. Then adjudicate keep, answer-only correction, unsupported/rewrite and unresolved. Keep a parent ID for each rewrite. No automatic label enters the human-reviewed count.
3. **Next lab diagnostic.** On existing outputs count reference failures by anchor eligibility, name collision and shared masks per frame. Check a confirmed static reference for T3 false motion, including intervals rejected by the filters. If none is trackable, mark the check unobserved. After checking space, quota and GPU allocation, use one fresh authorized 30 s clip from a different route with at least three distinctive, separated, co-visible objects and a fixed landmark. Keep the default baseline first. Compare per-frame coverage, usable references, rejection stages, answerability and cost. This targeted selection probes a mechanism. Estimate prevalence on separately sampled routes.
4. **Record the return.** Add run ID, parent source and interval, commit, evidence hashes, review counts and unresolved cases to a dated entry. Update [PROJECT_STATUS.md](../../PROJECT_STATUS.md) after the checks. Keep public changes to sanitized summaries. Keep raw frames, manifests, full prompts, credentials and review keys private.

## Research decision

The PC checked the 2 December proposal, pilot tables and saved trainer states (2 and 7 steps on synthetic demo data). The nine earlier questions span three source groups. The PC sampling proxy supported 9/9 revised prompts at eight frames and 0/9 at two under the original time queries and ±0.25 s tolerance. Five items were rewritten for endpoint sampling. The pilot recorded zero answer-only corrections. Human adjudication is pending. Neither these rewrites nor the Venice rows supply a matched label intervention.

Preserve the proposal's question about **answer correction on viewer-relative position questions**. The instructor's [T2 template](../../spatial_pipeline/src/spatial_pipeline/qa/templates.py#L8) asks for C's quadrant when standing by A facing B. Keep it distinct from image left/right. T3/T4 diagnose motion. Use these tasks as pipeline probes unless a scope change is explicitly agreed.

- Before formal sampling freeze routes, near-duplicate groups, the initial VLM prompt, eligibility rules and an audit budget. Keep all derivatives of an original route together. Construct English single-choice questions at sampled instants about a target's position relative to another object or the image midline from the viewer's perspective. Freeze the questions and options before obtaining first-pass answers with a fixed VLM and prompt. Blindly decide answerability on the sampled RGB inputs. Share exclusions across arms. Count verified answer-only changes by route.
- Suggested feasibility check only, subject to available data and reviewer time: audit ten questions on each of three development routes, then ten on each of three additional routes if the first pass yields zero corrections. Report shortages. Keep the formal training and evaluation sets separate. These counts are a planning suggestion. The course budget and formal sample size remain open.
- If no answer-only changes remain after the agreed extension, report the audit. When the official settings and eligible data are available, if the frozen training sets coincide, fine-tune the common B=C set once under tutorial §2.3 and compare with A. That comparison measures the effect of fine-tuning. The effect of answer correction remains unidentifiable. If corrections cluster on one route, label findings exploratory. A matched random-versus-quality-filtered comparison would study selection and needs its own decision and controls.
- For a supported comparison use A, the base model, B, the initial labels, and C, the corrected labels. Match video, question, choices, order, sampling, initialization, optimizer, seed, steps and decoding for B/C. Use independent held-out routes with two human reviewers blind to predictions. Report paired C−B accuracy in percentage points, improvements, regressions, invalid answers as wrong, and per-route denominators. Report the course server score separately.
- [Tutorial](../../ML_Course_Project_Tutorial.pdf) pp. 1–3 specifies RGB plus text, numeric or single-choice output, a common Qwen2.5-VL family and budget, and analysis of failures. The [release checklist](../../readme.md) still leaves the source pack, public validation, exact training configuration and assessment details open at this revision. The two-frame Demo is a wiring check. Reconfirm the release before formal training on Gemini.

AI assistance on PC covered source and document comparison, CSV arithmetic, RGB inspection, methodological review and this handoff. No human sign-off or new training result is claimed.
