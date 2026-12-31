# Run record and reproduction · 20261231-course-04-r16-01

## Scope and decision

The [preregistered test](protocol.md) addresses method implementation and the ability to construct a training set with defensible references. The current method decision is whether an additive verifier increases the number of distinct evidence units that support the original answer. Test replacement of the verifier with a larger model only with matched proposals. This is an internal development comparison. No formal tuning or model evaluation is part of this run.

The timer started at 18:51:23 on 31 December 2026 in Asia/Shanghai (UTC+08). The operator was Codex on the lab server. The registration was stored at 18:52:24, before the first weight transfer at 18:52:43. The ordered source check finished at 18:55:30. The first paired result was targeted for 19:21:23. Substantive work was limited to 19:36:23 with review and delivery by 19:51:23. The [outcome](REPORT.md) records actual completion and missing measurements.

The operator worked on `research/viewer-answer-correction` at `ce61b5a482673605a683f1fd1a427b0791c1d993` with existing local changes and private operational scripts. The new method files were hashed in the private run. The publication parent is [b73072a](https://github.com/780308/UCAS-ML-Course-Project/commit/b73072ad444afdcd8c8b5432cfec656e3ae90d1c) on `research/evidence-based-data-construction`. This follows the [r15 handoff](../20261231-course-04-r15-01/next.md) on the same study branch. A separate worktree isolates publication from pre-existing local work. The eventual publication commit is distinct from the execution base.

## Source boundary

- Upstream HEAD was verified on `main` at [6d4537e](https://github.com/mingrui-wu/UCAS-ML-Course-Project/commit/6d4537e3f816eb92e941a938a8d62a515fa4deb1). The annotation pipeline tree was `53ccd4628c73463012c990ac17b09b05dceb9a72`. The authenticated local kit supplied the matching [README](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/readme.md#L41-L95) and [evaluation sampler](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/eval/eval.py#L28-L60). The execution branch does not ship that evaluator. The teacher implementation was unchanged.
- The frozen allocation contains six slots in five provisional source blocks. Eligibility is limited to the training side, with prior development associations and unverified route independence. The operator checked the r15 allocation receipts, prior exclusion ledger, archive size, kit manifest and prior registration. The archive was not rehashed or opened for a new clip. The five separate yield slots, earlier exposed material, sealed studies, Istanbul, validation and protected sources were excluded. No new source was substituted. No training release follows from this check.
- The original 18-file model inventory was rehashed. The replacement target is [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b), revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, Apache-2.0. The [Qwen ModelScope mirror](https://modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct/files) advertised the same four lengths and SHA-256 digests. The mirror listed shard revision `1610d9f98460d59272cd9963efdf92f0cd3c8dc9`. The pinned Hugging Face metadata remained authoritative for acceptance.
- Direct HTTP downloads used resumable requests and individual file checks. All four large direct transfers repeatedly failed with curl status 92. A bounded native Xet attempt did not deliver a usable shard. Mirror attempts used aria2 1.37.0 with independent control files. The first window used four files with eight ranges each. A resumed window used two files with sixteen ranges each. The operator stopped only that own transfer and resumed with one file and sixteen ranges to finish the smallest shard first. A stopped transfer, a nominal sparse-file length or a header match never counts as a verified shard. Retained bytes are estimated from completed pieces and partial 16 KiB blocks in the final aria2 state. Direct prefixes cover overlapping ranges and are excluded from this progress measure.

## Environment and operating checks

The existing `spatial-course` environment had Python 3.12.16, PyTorch 2.7.1+cu126, Torchvision 0.22.1+cu126, xFormers 0.0.31, Transformers 4.57.6, PyAV 16.0.1, Pillow 11.3.0 and safetensors 0.8.0. `python -m pip check` found no broken requirements. The solver and environment were unchanged. The driver was 570.169. The host exposed eight RTX 4090 cards with 24,564 MiB each. At the source check, about 734 GiB remained on the data volume and 459 GiB of host RAM was available. A per-user or group quota entry was unavailable. The control ledger retains the queries, actual timestamps, commands and resource samples privately.

The GPU wrapper checked scheduling constraints and a UUID lock, then three samples five seconds apart and an immediate prelaunch check on the chosen card. Each required no compute process, zero utilization and more than 23,500 MiB free. The worker saw one device as `cuda:0`. The wrapper checked release after process exit. Both models use native templates, BF16, SDPA, a single example per generation and greedy decoding. GPU generation uses no automatic device placement. The short instruction must return the right color. The stress test intentionally requests the entire 512-token output to check memory at 4,096 tokens. The stress output is excluded from semantic scoring. A length-limited real verifier response would be rejected.

## Recorded invocations

Commands below use environment variables for private paths. The operator ran CPU checks with CUDA hidden. The authenticated admission, stock worker, acquisition and device wrappers remain private. The following invocations indicate their interfaces and the operation they guarded. They do not grant permission to open footage or allocate devices.

```bash
umask 077
export PYTHONPATH="$PWD/research/src:$PWD/spatial_pipeline/src"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -B -u "$R/download.py"
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r16_stock.py preflight
bash "$R/vlm.sh" 7b smoke7-01 smoke
CUDA_VISIBLE_DEVICES='' python -B research/src/course_r16_weights.py "$MODEL" --prefixes "$R/weights"
CUDA_VISIBLE_DEVICES='' python -B "$R/admission-test/launch.py" admit --smoke7 smoke7-01 --smoke8 smoke8-01
```

The last command exercised the real access check and failed at the missing complete 8B receipt. The six-slot processing path never ran. The full checkpoint check for a later authorized retry is `python -B research/src/course_r16_weights.py "$MODEL"` without the prefix option. Require all four upstream digests, consistency of every file with the local manifest and a fresh device check before GPU use.

## Portable checks

From the repository root, use the Python environment above and an empty temporary directory outside the repository. This checkout can exercise the synthetic components without project media or model weights.

```bash
export PYTHONPATH="$PWD/research/src:$PWD/spatial_pipeline/src"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
python -B -m pytest -q -rs -p no:cacheprovider \
  spatial_pipeline/tests/test_course.py spatial_pipeline/tests/test_spatial_qa.py \
  research/tests/test_course_r15_reference.py research/tests/test_course_r16_*.py
```

The isolated publication checkout passed 133 tests. One comparison with the earlier unpublished r12 module was skipped. That comparison ran in the broader local suite. The following command there passed 361 tests in 12.96 seconds. The three warnings concerned two deprecated dependency interfaces and CUDA being unavailable to the deliberately CPU-only test. These suites overlap.

```bash
python -B -m pytest -q -p no:cacheprovider \
  spatial_pipeline/tests/test_course.py spatial_pipeline/tests/test_spatial_qa.py \
  research/tests/test_course_r{12,13,14,15,16}_*.py "$R/admission-test/test_admission.py"
```

For processor-only replay with existing verified configuration files, put each result in a fresh directory. The same image list, prompt and group order go through both native processors. The GPU wrapper uses the same inference entry point without `--prepare-only` after independent device and model checks.

```bash
for family in 7b 8b; do
  model="$OLD"
  if [ "$family" = 8b ]; then model="$MODEL"; fi
  python -B research/src/course_r16_vlm.py --family "$family" \
    --model-dir "$model" --out "$D/preflight-$family" --smoke --prepare-only
done
```

The final matched synthetic preparation used `--requests "$D/materials/requests.json"` in place of `--smoke`, followed by `course_r16_match.match` and `course_r16_pairs.authorized_groups`. A negative check called `locked_proposals` with both returns absent. It refused to create arm results. See [the paired tests](../../tests/test_course_r16_pairs.py) for the self-contained fixture and failure cases.

## Design and review audit

The application keeps stock discovery, masks, depth, pose and answer generation fixed. All three arms share the source order, seed 0 and one global research reservoir per task with capacity 2,000. This cap is specific to the pilot. The stock arm uses the original generator. The 7B and 8B variants append eligible proposals and retain the complete original sequence before sampling. A separately recorded filter rejects collisions. Baseline rows displaced or newly selected by the reservoir remain distinguishable from new proposals.

1. [Reference enumeration](../../src/course_r16_additive.py) calls the original teacher code twice with only its two reference checks varied in the shadow pass. It requires one missing role, the original discovery phrase and a valid forward anchor. Geometry eligibility precedes group ranking. A suppression conflict or unresolvable competing class blocks the chosen group. There is no second draw.
2. [Panel assembly](../../src/course_r16_pairs.py) binds presentations to the full authenticated cache and the single-source teacher output. Every crop is tied to an observed mask at the actual scheduled frame. Original reference images are unmarked. For motion the two fixed original images must each have a frame number, a location, an explicit consistent identity and a concrete description. Automatic parsing only proposes a binding. A verifier may still be visually wrong.
3. [Input and response checks](../../src/course_r16_match.py) recheck both processors, system instructions, group order, PNG bytes, decoded pixels, grids, lengths and inference receipts. The operator pins both case and request manifests externally before the first inference. The complete selected group is excluded from both arms if either input exceeds 3,584 tokens. A missing arm fails the comparison. No missing result can be recoded as a token overflow.
4. [Blind review](../../src/course_r16_blind.py) exposes only anonymous questions, timestamps and RGB images. The first view follows the teacher indices 0, 64, 128, 192, 256, 320, 384, 449 at 684 × 384. This is an evaluation proxy. The formal training loader was not exercised. A verified first lock is needed before opening exact query frames, each full motion interval or the whole camera-path clip. The second lock precedes any association with technical outputs. Only the synthetic handoff ran. No real proposal or answer was independently judged.
5. [Accounting](../../src/course_r16_counts.py) matches rows at original query frames and scores distinct support separately. One evidence unit includes the clip and task. T1 adds nearest evaluation image and unordered pair. T2 adds nearest image and ordered A/B/C. T3 adds target and fixed endpoints, with missing sides separate. T4 has one path. Multiple supported questions in one unit count once. Uncertainty on the exact same shared row is coupled across arms. Incomplete source coverage disables the per-registered-position bounds.

The owner-requested roles were used. The course architect checked the paired design. The source reader traced the instructor revision, evaluation interface and model provenance. Practice tutors implemented the stock controls, inference, paired receipt checks, evidence accounting and synthetic tests. Codex integrated the experiment, wrote the candidate and review code and operated the controlled run. An independent core reviewer identified admission, temporal grounding, source binding and denominator problems. A separate fresh AI reader saw only generated images and an anonymous question through read-only Bubblewrap mounts. It inspected eight images, then 61 consecutive frames after the first lock. This tested sequencing and abstention. It measured no method gain. No human reviewed a study item.

The first technical review rejected a parser that could accept a list of tracking times without localizing both motion endpoints. A synthetic counterexample also showed that a caller-supplied empty list could mask a missing model arm. Follow-up tests now reject both cases. Further fixes check the source hash embedded in each video path, exact integer identifiers, full review coverage and distinct native processor receipts. The mandatory private outer launcher validates both complete smoke receipts, source provenance, the successful synthetic suite and the first worker's post-exit technical acceptance. Its negative path was exercised. A successful three-arm launch remains unverified.

Earlier development failures were retained. An initial generated-video staging harness lacked an environment variable. A separate synthetic blind test used an invalid categorical placeholder. Both were corrected in their test setup. The stricter native ID and endpoint checks were followed by a new run of both test suites and the two-processor synthetic assembly. The pinned 7B worker was preserved byte-for-byte, including one unused import. The public branch omits private operational launchers, raw media, questions, answers, identifying hashes, mappings, credentials and model data.

### Follow-up safeguards

The main method snapshot was pinned at 19:18:43. A new CPU integration check finished at 19:19:09. A later review demonstrated two possible misuse cases in a future multi-item run. A caller could submit only completed positions to a helper that accepts any study size. The initial blind helper also accepted an alias mapping at response time without requiring a separate pin created before access.

The [outer controls](../../src/course_r16_controls.py) and [negative tests](../../tests/test_course_r16_controls.py) were pinned separately at 19:26:30. The registration wrapper requires six distinct original positions and five blocks, retains missing positions and checks each completed source. The review wrapper binds the study map before releasing the first images, rejects a same-frame assignment swap and checks that commitment again before sealing the response. They passed the two added synthetic checks, bringing the local suite from 359 to 361 and the portable suite from 131 to 133 passes. The original locks were preserved. The one-item visual walkthrough preceded these wrappers. They were never exercised on course material.

For a later trial, use the outer controls with a separately recorded commitment and a trusted receipt for the complete source allocation. Rebind the run-specific orchestration to the exact admitted smoke directories. The old private coordinator expects the first attempt names and has an expired stop time. It must stay archived. No real launch, scoring or training-side release was authorized by a synthetic result.

## Stop and continuation boundary

The original launcher reserves at least 330 seconds for a fresh stock worker. The last possible start was 19:30:53. A direct time check at 19:31:10 rejected a fresh worker. The model admission check had already failed. No source, group or reviewer was consumed to compensate. The remaining transfer window applied only to the requested weight acquisition. There is no scheduled continuation.

Partial acquisition is recoverable using the saved client control files. In a newly authorized window, recheck the two public inventories, preserve the previous run, resume each unfinished file in a separate attempt directory, and independently verify every full content hash. The partial-state bitmap is useful for planning transfer time only. Model selection, sampling order, the original code baseline and evidence thresholds should remain fixed across the continuation.
