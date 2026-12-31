# Tracking recovery and control regression

## Verdict

V03 passed its isolated technical recovery. The unmodified replay failed. V01 completed its worker, release, cache, QA and export checks with zero interventions. **The full V01 regression failed.** The five new yield slots remain unstarted. The patch is a tested candidate for the observed failure. It has no general release approval.

See the [registered recovery criteria](recovery-protocol.md), [control differences](control.json) and [stage measurements](resources.csv). The two executions of V01 were on the same physical GPU. The environment inventory, weight manifest and 182 package entries matched. The recorded configurations differed in three directory fields only.

## Failure and narrow repair

The original teacher [SAM wrapper](../../../spatial_pipeline/src/spatial_pipeline/modules/sam31.py#L185-L241) propagates forward, resets and prompts again for reverse propagation. Native IDs are session-local. For the new V03 trace the seventh concept and eleventh propagation call were in reverse. The tracking grid is every third source frame.

| Action during backward propagation | Tracking index | Source frame | Observation |
|---|---:|---:|---|
| Original conditioning record | 145 | 435 | The only conditioning key belonged to the earlier object |
| Another object enters the tracker | 136 | 408 | The detector supplied a mask and encoded state for this object |
| The earlier object is removed | 131 | 393 | Stock removal left a live object with zero conditioning keys |
| Next inference | 130 | 390 | The stock tracker raised its missing-points exception |

The [tracer](../../src/course_r15_sam.py) recorded 6,294 events for the failed replay. Its 501 mask files were temporary pre-deduplication outputs. The replay establishes the transition in this run. No such internal trace exists for the original incident.

The [process-local repair](../../src/course_r15_repair.py) requires a precise pre-removal state. The surviving object must have a genuine aligned mask at birth, the corresponding encoded output, the correct per-object row and a stock-resize spatial match. Promote that existing output to conditioning memory before the original removal. Check its ID, input, stored mask, score and consolidated state again afterwards. Keep the native removal and reverse pass. The code refuses a mismatched footprint, including equal-area masks at different locations. The first proposed check missed that case. It was corrected and retested before GPU use. The trace installation header describes initial tracing. A separate enable event records activation of the patch.

An independent review matched 6,278 pre-transition events after removing the extra enable event, sequence and clock values. One promotion preserved the input and stored mask with 19,709 and 1,784 foreground pixels on different grids respectively. The surviving reverse track produced public observations only at source frames 384, 387 and 390. It retained separate identity in the tracker and was ineligible as an anchored reference. An internal birth can precede visible tracker output during backward propagation.

V03 completed 13 forward or backward passes, covering eight prompts and 1,200 emitted frame results, 150 scheduled tracking points and 30 geometry frames. It retained 452 mask observations across 21 tracks and 88 geometry observations across 18 tracks. These post-deduplication counts have different denominators from the interrupted replay. The output contained 45 T3 rows, three with at least two evaluation samples, on two distinct target and sample pair combinations. No correctness or physical identity claim follows.

## V01 refusal

The two snapshots each contained 1,537 files. All 1,293 masks, 150 tracking frames, 30 geometry frames, 30 MoGe depths and normalized tracking records matched. The new trace had 13 passes, 1,200 emitted results and zero promotions. The control stage rejected the complete pose directory. No r15 control approval or pilot permit was issued.

- The 30 DA3 reference depth arrays changed. Separately, all 30 camera-to-world matrices and the 262 visible-surface world positions changed. All other geometry metadata agreed.
- With direct fusion, the [teacher fuser](../../../spatial_pipeline/src/spatial_pipeline/modules/fuser.py#L33-L50) uses MoGe depth and intrinsics together with the DA3 camera pose. Reference depth is saved separately. On CPU the [original projection](../../../spatial_pipeline/src/spatial_pipeline/modules/fuser.py#L151-L198) applied each pose history to the same masks, depth and intrinsics. It exactly recovered 262 of 262 positions for each version. Both canonical exports were reproduced from their own frozen metadata.
- Match by source digest, task, full ordered frame sequence and ordered roles. All 21 items paired. No query text, options or answer changed. All seven T1 evidence records matched. All 14 T3 geometry records changed. Maximum angular difference was 0.13818246 degrees, horizontal displacement difference 0.00593661 in model metre units, and coherence difference 0.00083839. No paired T3 crossed the original displacement, coherence or angular exclusion rule. This is a matched-item result on one control.
- The [teacher generator](../../../spatial_pipeline/src/spatial_pipeline/qa/generate.py#L55-L69) uses the digest of the complete metadata in every QA ID. It [sorts by ID within each task](../../../spatial_pipeline/src/spatial_pipeline/qa/generate.py#L241-L256). All 21 IDs and all 21 positions changed. The training rows matched as a multiset. Their order differed. Comparing row numbers would create false disagreements.

## Mechanism and design consequence

The [pose entry point](../../../spatial_pipeline/src/spatial_pipeline/modules/pose.py#L87-L105) requests ray-based pose with a fixed middle view. The installed DA3 revision draws random subsets for [ray RANSAC and refitting](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src/depth_anything_3/utils/ray_utils.py#L390-L493). Its [nested scale procedure](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src/depth_anything_3/model/da3.py#L374-L439) also contains conditional sampling. The QA seed controls the downstream reservoir. Historical device random state and numerical kernel selection were unavailable. Stochastic pose estimation is a supported explanation for the failure of exact repeatability. The evidence cannot isolate the contribution of each source of variation.

**Use one full, independently verified cache per source for a paired generation experiment.** Hold RGB, masks, depths, poses, derived positions, metadata and order fixed. The [portable shared-cache interface](../../src/course_r15_reference.py) checks tree contents before and after the comparison. A caller must authenticate and approve the tree first. For a future isolated tracker regression, hold geometry inputs fixed prospectively and recompute derived coordinates. Any such protocol needs a new registration. The present release decision stays closed.
