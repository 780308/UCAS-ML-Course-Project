# When a reproducible motion label lacks visible support

**Report note · course 04 r06 · 28 December 2026 · development data only**

[Methods and audit](20261228-course-04-r06.md) · [Timing](20261228-course-04-r06-coverage.csv) · [Supply](20261228-course-04-r06-supply.csv) · [Scenarios](20261228-course-04-r06-capacity.csv)

## Research question

Can correcting verified training answers improve video spatial reasoning at fixed cost? This requires an unchanged question that a viewer can answer from the model's input. We first ask what evidence is missing when a motion label is reproducible, whether another interval on the same track can recover a usable question, and whether the remaining sources can supply 1,000 reviewed rows.

## Why the label can be unstable

The [course generator](../../spatial_pipeline/src/spatial_pipeline/qa/generate.py#L158-L202) follows the mean of the visible 3D surface in the camera axes at the start of the question. Imagine walking past a stationary object. The near edge can hide the far edge, moving the mean of the visible points while the object stays attached to the same place. Occlusion, a changing segmentation boundary, local deformation, depth error and camera pose error can all shift that mean. A sparse sample can also omit the instant that distinguishes two possible motions. Repeating the geometry calculation tests reproducibility. Establishing physical translation takes additional visual evidence.

In the [earlier diagnostic](20261228-course-03.md#agreement-with-the-human-choices), all 22 generated directions were reproducible. Fifteen human choices reversed the forward/backward axis. The independent AI readings supported a unique direction in three eight-frame cases and one full-video case, with no shared positive case. Earlier fixed features also showed appreciable apparent displacement. These findings motivate individual review. They do not establish whose answers were correct.

## Evidence and design

We adapted the independent first judgment and source tracing in [Yang et al., Appendix B.1, PDF pp. 13–14](https://arxiv.org/pdf/2412.14171v2#page=13). Reviewers see unmarked RGB and the original English prompt. They can report unclear identity, an invalid option set or insufficient evidence. Their evidence and choices are locked before diagnosis. Related items enter a separate queue for verification. Following the tracking and registration checks in [Wu et al., PDF pp. 4 and 15–17](https://arxiv.org/pdf/2512.19683v2#page=15), we compare appearance, masks and neighboring objects in both time orders and align camera and visible-surface paths. The monocular course footage lacks the paper's independent sensor measurements. Model distances and historical landmarks supply sensitivity checks only.

The present audit verified 20 clips and all 825 question identities. In the 18 selected windows, the evaluation proxy always supplied exactly two in-window images and never sampled the end exactly. The last image preceded the end by 0.73–3.73 s. Of 36 in-window image occurrences, 14 coincided with tracking observations and eight with geometry. Complete cache coverage at the intended rates cannot establish continued identity between sampled times. No new human conclusions have been collected.

The first review reuses six previously seen windows from two target groups. Prior exposure, shared endpoints and the fixed order limit interpretation. The second study freezes six representative–variant pairs from the separate 15-clip extension. It predicts at least one change from a positively established invalid option set in both views to the same supported direction in both views. Zero rescues count against the prediction only when all six pairs resolve. We will report reverse changes and unresolved pairs. Both endpoints change in every pair, and each viewing condition has one assigned reviewer in the design. Any observed difference can reflect timing, scene evidence, reference axes, question meaning, resolution or the reviewer.

## Supply and next decision

![Projected time-eligible candidates and shortfalls under five selection rules](20261228-course-04-r06-supply.svg)

Of 825 prompts, 226 meet the timing rule and 67 evidence groups contain a passing prompt. A second prompt with different sampled frames adds just 17 rows. Unlimited repetition adds 159 rows to the one-per-group count. At the observed rate, even complete retention would yield 904 candidates from 80 clips. The 96-row deficit is conditional on the source exclusions and a constant yield. It precedes further losses to ambiguity, overlapping evidence and human review. Independent source availability and usable yield remain unknown.

We will first test the frozen window comparison after the current review and separate authorization. Later pilots should favor whole-object translation against stable landmarks, check actual loader times and track yield by task. Only verified answer changes on otherwise identical training rows can identify an answer-correction effect. If a matched comparison becomes feasible, train each adapter independently from the same base. Whenever the verified edits include a T3 answer, test whether T3 accuracy increases. With edits in multiple tasks, the contrast estimates the effect of the full correction set. A future video-versus-text-only check can probe language priors independently of frame sampling. No rescue rate, answer-correction rate or training gain has yet been measured.
