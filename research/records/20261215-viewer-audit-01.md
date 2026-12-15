# Viewer-relative position audit · batch 1

**20261215-viewer-audit-01 / r01** · 15 December 2026, Asia/Shanghai · lab RTX 4090 host · PC M11/M12 · parent [20261212-venice-02 / r01](20261212-venice-02.md#decision-and-next-experiment). This development audit asks whether human adjudication can change just the answer to an otherwise supported item. Instructor T2 changes the observer's viewpoint and contributes no items here.

## Registered design and data boundary

The 10:33:45 protocol predicted at least eight distinct feasible questions on the new walk. No human correction rate was predicted. A clarification at 10:37:55 specified visible horizontal extent, chronological options, independent exposure and sampling ledgers. This preceded selection and first labels. SHA-256 of the local protocol and clarification, respectively, was `cd585038e784f7a7e31022fa948005d214cec25fed2c0fc35d246b93ca0a1d1c` and `ebbce3f1be96786a593b657d41f8c237fb6684117bc8fcfcb7ff5a3729c0fd62`.

The plan requires three previously unused independent development routes with ten items each. Only the [Chiang Mai source](20261215-chiangmai-01.md#source-and-split) qualified here. The existing raw inventory contained Venice and derivatives. No approved unused alternatives were found. The study excludes all of Venice, Zurich Spiegelgasse, Sousse El Kobba and Mexico City Eje Central, their parent routes and known close matches. Distinct source identity, location and observed street and temple scenes support a new group. The complete Chiang Mai route and all crops, encodes, timestamps and teacher outputs share one development group. A and the instructor replication share an original and the opening interval. Neither provides a held-out evaluation of the other. Formal course source lists remain unavailable.

Two eligible sources are missing, equivalent to 20 planned slots. For planning only, the same [DORA v1 catalogue](https://api.figshare.com/v2/articles/25189275/versions/1) lists Kuala Lumpur (44473407) and Amsterdam (44474683) under CC BY 4.0. Their combined originals require approximately 15.71 GiB before working space. Neither has been downloaded or checked for visual eligibility. Verify authorization, reuse conditions, exclusions, duplicates, capacity and independence before adding any source.

## Sampling and question construction

- Screen complete consecutive 30 s blocks from zero, at most one item per block. Cycle through one-time object reference, two-time midline, one-time midline and two-time object reference. Continue the same slot after a rejection. Stop at ten. Reject indistinguishable references, unstable identities, diffuse regions, ties, directional hints in the question, role swaps, repeated targets, repeated pairs and near-duplicate layouts. Use only visible RGB and task definitions. No initial answers, QA metadata or teacher masks informed selection.
- Inspect 11 blocks in [0, 330) s. Reject [210, 240) because a wall and a rapid change of view prevent a reliably shared pair. Ten blocks remain, with five single and five dual items, five object and five midline references. Count one item per question, including a dual-time question with a single ordered pair as its response.
- The [instructor sampler example](../../spatial_pipeline/README.md#L239-L250) motivates a **simulation** of 2 Hz capped at 60 per block. The first displayed frame starts the clock. Pick the first presentation timestamp (PTS) at or after each half-second tick, requiring queried frames within 0.25 s. All 19,800 presentation indices in the screened interval were accounted for, with 660 simulated sample slots. For a single time expose 10 s, for paired times expose 10 and 12 s. The 15 designated samples landed exactly on target. Retain frame index, PTS at 1/15360 s per tick, source and block time, source dimensions, resized dimensions, visibility and hashes internally.
- The model and reviewers get the same one or two unmarked full-frame RGB images per item. Resize 3840 × 2160 to 896 × 504 with Lanczos and save clean PNGs. The visible position is halfway between the leftmost and rightmost visible points. Judge that position relative to the image midline or the other object's corresponding midpoint. Shuffle two single-time or four ordered dual-time choices using Python random.Random(0) in accepted order. AI checked visibility. The formal training loader must be checked again per item, including any subsequent cropping or resizing. This audit does not test a video-input model on all 60 frames.

## Model and blind review

Use the offline [instructor-pinned Qwen2.5-VL-7B-Instruct](../../spatial_pipeline/scripts/prepare_models.py#L23) at `cc594898137f460bfe9f0759e9844b3ce807cfb5`. Transformers 4.57.6, slow processor, native dtype, evaluation mode, seed 0, one independent greedy generation per item, one beam, repetition penalty 1.0, maximum eight new tokens. The fixed system instruction asks for one uppercase option letter using the supplied images in time order and the viewer's perspective. Accept only one applicable uppercase letter after removing surrounding whitespace. Preserve raw outputs, token IDs and failures privately without retry. The model instruction and configuration digest is `2ff43d1b1b9c640a4bc010e9a0544d87e47ee2ca419bf579e10c510c8b2fc8a1`. The CPU processor check confirmed a grid of 1 × 36 × 64 patches for each of 15 pictures.

The anonymous local packet contains only random handles, consecutively numbered images, exact English wording with ordered options and needed times, and a blank response table. Validate the file inventory, distinct image and text hashes, PNG chunks, permissions, absence of symlinks and empty response fields. Keep the versioned identity crosswalk, per-time evidence, initial outputs, internal hashes and blank adjudication form outside the blind area. Filesystem separation under one account is an operational safeguard. Use separate reviewers without key access. No packet has been sent.

Lock independent answerability, choice, times, reason and prior exposure with reviewer code and timestamp before opening initial responses. Preserve each locked file and record its hash. Reconcile anonymous ID, version, exact UTF-8 text and ordered image hashes. Use K for retained, C for answer-only change, X for rewrite or exclusion and U for unresolved. Assign new child IDs to changes of target, wording or time. A pending human decision or missing valid initial label remains U. Keep AI assessments separate.

## Execution and accounting

See the [shared source](20261215-chiangmai-01.md#source-and-split) and [run conditions](20261215-chiangmai-01.md#execution) for the original digest, environment, teacher `ec26c02`, checkout `5230b96` and device controls. Only two untracked report drafts were present at launch. Technical preflight identified a second plausible reference in one draft. Before inference a size qualifier disambiguated it. Both identifiers changed, the private parent was preserved and the choices and image stayed fixed. The first CPU replay was interrupted after 23.08 s. A fresh CPU check in 33.27 s matched 660 ticks, ten permutations and all 15 time and pixel comparisons. Both the initial and revised processor checks passed. At 12:38:00 the 32-file input inventory was frozen with SHA-256 `41d90c942d45bf557db17c9bd97aeda2b36d3a179771af4460aeb1fb8e6aaa4d`. The label script SHA-256 `b0524bc4cffc0f9ee9a969512f87f819d765b52b9eb23be928b681c20c3e3d0d` also covers the explicit repetition penalty and unset temperature outside the model JSON.

The following is a local execution trace. Variables stand for private directories. The launcher ran the timed command once from the course directory after device checks. No question content or key is part of this repository.

```bash
conda activate spatial-course
cd "$REPO/spatial_pipeline"
CUDA_VISIBLE_DEVICES='' python -B "$WK/decode.py" A 10
CUDA_VISIBLE_DEVICES='' python -B "$WK/extra.py" 10
CUDA_VISIBLE_DEVICES='' python -B "$WK/stage.py"
CUDA_VISIBLE_DEVICES='' python -B "$WK/cpu_test.py"
CUDA_VISIBLE_DEVICES='' python -B "$WK/refine.py"
CUDA_VISIBLE_DEVICES='' python -B "$WK/cpu_test.py"
CUDA_VISIBLE_DEVICES='' python -B "$WK/replay_a.py"
CUDA_VISIBLE_DEVICES='' python -B -u "$WK/freeze.py"
export CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/usr/bin/time -v -o "$AUD/time.txt" python -u -B "$WK/label.py"
CUDA_VISIBLE_DEVICES='' python -B "$WK/verify_a.py"
```

| Stage | Elapsed | Memory | Evidence |
| --- | ---: | --- | --- |
| Offline first labels, 12:38:02–12:38:17 | 14.20 s process | 17,120 MiB sampled on GPU 7, 16,167.56 MiB allocated, 16,630 MiB reserved, 5,056,560 KiB host peak RSS | Exit 0, 62 device samples, maximum gap 0.252 s |
| Within the inference process | 8.83 s internal | bfloat16 | Includes 4.80 s loading and 3.11 s across generation and decoding |

Net allocated growth across run, handoff and review directories was 69,632 bytes during labeling, including logs and bookkeeping. The prebuilt blind directory occupied 10,731,520 bytes. The process released GPU 7 at 12:38:17. The instructor call started later. Export preflight and T1–T4 are inapplicable here.

[Coverage by route](20261215-viewer-audit-01-coverage.csv) counts ten frozen items on one route. Ten outputs matched their input hashes and parsed, with zero pending labels and zero parse failures. All ten remain unresolved. N = 10 = K 0 + C 0 + X 0 + U 10. No independent human decisions were received. D = K + C = 0, D/N = 0/10 and C/D is undefined. Each missing route has N = 0 and both ratios undefined. Unfilled slots are outside U. Parser success measures output format alone.

## Verification and AI assistance

Codex prepared the English items, checked RGB, ran the locked model and reconciled hashes. See the [shared technical roles and publication scope](20261215-chiangmai-01.md#verification-and-ai-assistance). The independent technical reviewer checked the input inventory, 15 images, skipped views, timing, prompt hashes, choice order, revised IDs, blank forms, parsing and accounting. The reference clarification preceded labeling. The report now specifies that direction clues in the question were excluded. No technical check counts as a human response.

## PC M12 report note · r01

**Data construction, partial.** The predicted minimum of eight technically feasible items was met. One previously unused development walk yielded ten frozen viewer-relative items with parseable first labels, but no human comparison was available to estimate answer-only changes. Visibility judgements, model framing and simulated sampling could still affect answerability. This audit cannot measure a training effect.

**Decision.** Seek unexposed human responses on the locked material and separately resolve the two missing source permissions. Inspect evidence, wording and disagreement where N falls below ten or D below eight. Stop expanding if any pure answer change appears. A change on just one route is exploratory. Consider a second batch only if each first-batch route has N = 10, D ≥ 8 and U = 0, and total C = 0. At most 30 more items on three new routes would bring the two-batch ceiling to 60. No expansion, transfer, training or formal evaluation took place. Use the aggregate table for PC M12. Retain the parent and date above.
