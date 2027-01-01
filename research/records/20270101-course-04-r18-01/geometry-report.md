# Course 04 r18 · Geometry and timing results

The [frozen protocol](geometry-protocol.md) governed B2, B3 and B5. The registration was fixed at 09:27:36 Asia/Shanghai on 1 January 2027. Five authenticated r16 development caches reproduced 285 canonical M0 questions byte for byte. Their eligible task counts are 67 distance, 14 relative direction, 199 object motion and 5 camera motion. The sixth r16 method position remains failed with unknown yield. The experiment reused CPU geometry and authenticated video and mask assets. No production pool entered this comparison.

## B2 · Depth and positions

D0 reproduced all labels and checked cached nearest distances and visible-surface means. The 2-pixel D1 mask erosion and depth-tail check returned an estimate for all 67 T1 pairs. The median absolute D1 minus D0 difference was 2.519 in model-estimated metres, with a 90th percentile of 9.377. Relative change was defined on the 58 pairs with positive D0 separation and had a median of 45.3%. The median of the larger displacement among the two reported nearest points was 4.016 in model-estimated metres. These differences indicate sensitivity to surface support.

All four local D1 perturbations could be evaluated on 66 pairs. The median maximum distance from the D0 value to those four variants was 2.896. Centering the same four values on D1 gave 0.414. The D1-centered envelope was smaller on 66 of 66 pairs. This is a comparison of local perturbations with a common D1 construction. Independent metric references were unavailable, so neither estimator earned a measured accuracy claim.

| Position estimator | T2 same / changed / rejected / unknown | T3 same / changed / rejected / unknown |
| --- | --- | --- |
| D0 visible-surface mean | 14 / 0 / 0 / 0 | 199 / 0 / 0 / 0 |
| Recomputed plain mean | 14 / 0 / 0 / 0 | 199 / 0 / 0 / 0 |
| Coordinate median | 6 / 0 / 8 / 0 | 158 / 2 / 39 / 0 |
| 10% trimmed mean | 14 / 0 / 0 / 0 | 166 / 1 / 32 / 0 |
| 10% trimmed mean after D1 | 14 / 0 / 0 / 0 | 159 / 2 / 38 / 0 |
| Trimmed compact interior | 6 / 0 / 8 / 0 | 149 / 2 / 45 / 3 |

The sign of the horizontal angle was also checked on surviving estimates. In table order after D0, the T3 sign reversals were 0/199, 2/160, 2/167, 3/161 and 12/151. T2 had none. On the same T3 survivors the X and Z component sign reversals were respectively 0 and 0, 2 and 2, 2 and 1, 3 and 1, then 12 and 1. An angle can cross zero while keeping the same class. The only plain trimmed-mean class change went from forward to backward. The median, trimmed mean after D1 and compact interior each produced one forward to right and one forward to backward change. No changed answer enters the training pool.

The five trees contain 150 DA3 reference depth arrays and zero matching native DA3 intrinsics records. The teacher writes native intrinsics into the in-memory pose object, while its direct fuser and export retain MoGe intrinsics in geometry rows. D3 therefore has zero compatible live caches. The tests exercised the teacher shared-scale branch with a synthetic compatible cache and a known translation scale. D4 was deferred.

## B3 · Static false motion and retention

The prior sealed method ledger supplied three motion K windows across three overlap-connected groups defined separately for two track IDs in one clip. Each had confirmed binding. Three stationary X windows share one connected track group in one clip. The historical readers were independent AI contexts. Each recorded the full original closed film interval, yielding 12 complete coverage records. For X the technical record confirms an affirmative defect and required coverage. It provides no independently localized same-frame mask proof. The stationary comparisons below refer to the original text and associated automatic track. They cannot certify a physical identity or rigid landmark. Window counts overstate the number of independent objects. No new binding was attempted and the binding safety condition for a general improvement remains unverified.

| Filter or position change | Stationary windows rejected / 3 | Supported motion preserved / 3 | All T3 rows with the original label / 199 |
| --- | ---: | ---: | ---: |
| Teacher D0 | 0 | 3 | 199 |
| Displacement 1.0 / 1.2 / 1.5 / 2.0 | 0 each | 3 each | 193 / 190 / 185 / 177 |
| Coherence 0.75 | 1 | 3 | 169 |
| Coherence 0.85 | 2 | 3 | 143 |
| Coherence 0.90 | 3 | 2 | 128 |
| Direction margin 15 / 20 degrees | 0 each | 3 / 2 | 193 / 182 |
| Combination 1.0, 0.75, 15 | 1 | 3 | 161 |
| Combination 1.2, 0.85, 20 | 2 | 2 | 128 |
| Visible-area-ratio flag | 2 | 1 | 72 |
| Border-contact change | 0 | 2 | 157 |
| Both area and border flags | 0 | 2 | 161 |
| Visible-support change with robust-direction disagreement | 2 | 3 | 167 |
| Coordinate median | 3 | 3 | 158 |
| 10% trimmed mean | 3 | 3 | 166 |
| 10% trimmed mean after D1 | 3 | 3 | 159 |
| Trimmed compact interior | 3 | 3 | 149 |

On the 16 stationary first-to-later frame pairs, the median D0 centroid displacement was 3.339 in model-estimated metres. The corresponding median was 2.264 with plain 10% trimming and 2.187 with the compact interior. The 16 frame comparisons share overlapping windows on one target. Removing three repeated frame comparisons leaves 13 different track and time pairs. Their median 3D displacements are 3.970, 2.781 and 2.754 respectively. None has a confirmed local match. These are apparent centroid changes for one track associated with a stationary textual referent.

Local matching within the authenticated target masks measured zero of 16 stationary frame pairs and 6 of 18 motion frame pairs. Each moving window had at least one missing comparison, so the matched-point motion check is unknown on all six reference windows. A model-relative reference qualified for just three additional M0 rows, all unreviewed. The diagnostic rejected all three. They contribute no verified outcome. No control had an eligible anchor. Actual fixed physical-point drift remains unresolved. Shape and border proxies do not establish occlusion without corroboration.

The plain trimmed mean is a useful next paired candidate on fresh training-side sources. It preserved all of these T2 labels, preserved the three supported T3 controls, and rejected all three windows of the one stationary instance. Its one changed T3 direction across the full set remains unverified. The selected old controls do not establish 90% true-motion retention, population precision or a formal generation policy. Keep M0 for production. Decisions involving object binding, position changes or revised labels require independent evidence.

## B5 · Conditional 211-frame option

| Task | M0 rows | Exact short-view match | In one short view but off grid | Crosses or lies partly outside a cut | Remain 30 seconds | Exact old evidence units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | 67 | 37 | 30 | 0 | 0 | 23 |
| T2 | 14 | 12 | 2 | 0 | 0 | 12 |
| T3 | 199 | 35 | 114 | 50 | 0 | 19 |
| T4 | 5 | 0 | 0 | 0 | 5 | 0 |

There are 37, 12 and 35 distinct exact parent, role and complete frame-sequence keys for T1, T2 and T3. Splitting each key into individual parent, object and query or endpoint frame observations yields 54, 7 and 35 distinct keys, respectively. Including interior T3 geometry frames raises the last count to 67. The 35 motion windows involve only seven parent and track combinations. Under the original 30-second evaluation proxy, 11 have two in-window images and 24 have one.

The 35 T3 endpoint matches occur on four parent clips. They are eligible metadata pairing opportunities under the assumed endpoint-inclusive sampler. These rows already exist under M0. The clock hypothesis and identification evidence need a formal loader check and a paired visual study before using the short views. Keep the 30-second E1 specification.

## Reproduction and scope

The successful CPU attempt ran from 09:35:12 to 09:37:25 Asia/Shanghai, with 133.54 seconds elapsed and 349,684 KiB maximum RSS. Slot-level times were 11.852, 94.694, 5.684, 9.509 and 10.928 seconds. The first attempt stopped on comparing a canonical JSON receipt with the file-level digest. The second encountered an OpenCV requirement for contiguous feature vectors. Both failure records were retained. The third used canonical and byte-level receipts for their respective purposes and made the vectors contiguous. All 41 targeted tests passed, including regression checks for the image correspondence and missing DA3 intrinsics.

In the lab spatial-course environment run from the repository root using private authorized paths in the placeholders.

```bash
export CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/research/src:$PWD/spatial_pipeline/src"
python -m pytest -q -p no:cacheprovider research/tests/test_course_r18_geometry.py research/tests/test_course_r17_production.py spatial_pipeline/tests/test_spatial_qa.py
python research/src/course_r18_geometry_run.py "$VERIFIED_R16_RUN" "$NEW_R18_GEOMETRY_ATTEMPT"
```

The supporting [anonymous aggregate](geometry-aggregate.json) reports each registered variant and missing branch. Raw rows and historical controls remain under the private run. The geometry findings have no formal release authority. Independent experiment acceptance is reported in the parent r18 record.
