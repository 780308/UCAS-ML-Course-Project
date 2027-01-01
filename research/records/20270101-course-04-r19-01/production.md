# Training-side evidence, choices and limitations

The owner prioritized complete delivery of the course dataset. The [course rules](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/readme.md#L41-L76) permit optional filtering and multiple distinct questions per clip. The [r18 formal quality goal](../20270101-course-04-r18-01/lots.md) remains a separate unmet research target. The new E1 arm uses unmodified teacher labels with audited selection risks, including ambiguous examples. It cannot enter the strict Gold and Silver population en bloc.

## Production recovery

- Keep 712 operationally isolated parents outside the production decision. Among 3,370 archived questions the other 2,658 reproduced exactly on 42 sources in 81.83 seconds after hashing 52,655 cache files. Each local replay used the same cap and seed. All valid records were retained. No new perception, sealed review access or source substitution.
- Exclude all held groups, historical X/C/U parents, missing technical evidence, nonpositive distances, prior negative or ambiguous rapid-screen units and the additional mask, stability and continuity risks listed in [selection](selection.md). These checks left 1,566 before the new census. Preserve all past screen exclusions, including the rapid speed panel. Do not retroactively change the 10 historical Gold ratings.
- The [whole-pool screen](pilot.md) considered 154 survivors. The resulting eligibility and prior negative screens block 84 units in the combined ledger, leaving 1,380 eligible rows before the scope check. A fresh reader assessed 17 explicit object-task disputes at the original query frame or at 5 Hz through the actual interval. The second reader independently found the same inapplicability 14 times and the same alternative twice. On one item both objected but gave different diagnoses. Retain that exclusion by unit. The 16 concordant findings block 13 whole connected scopes and remove another 113 eligible parents. These are AI decisions, without any change to a reference answer.
- At that point 1,267 records remained. The time-overlap constraint for T3 introduced 798 incompatible pairs. The maximum under those rules was 1,030. The first greedy draft had failed even before these additional holds. The [integer program](optimizer.md) solves for coverage without relaxing the overlap rule, retaining question identities, labels and the original 30-second videos. A waiting process exited with status 143 before an intake lock was available. Its restart checked the original locks. No partial selection or draw occurred in the interrupted attempt.
- The first complete membership contains 1,000 items on 41 clips, using 352 evidence units and 167 connected groups. Nine historical Gold parents and all 11 new camera-path Silver parents appear here. One historic Gold item was omitted by the new filters without changing its old status. These Silver items are already included in the thousand. Never train again on a separate pilot roster.

## Interpretation

A question is distinct at the physical prompt, role and time level. T1 and T2 units use the nearest evaluation frame and, respectively, an unordered pair and ordered triple. T3 uses the first and last samples inside the interval where possible, otherwise strict outer brackets. T4 uses one path per video. Evidence units count shared image support. A connected group can contain different units. A full budget cannot be interpreted as 1,000 independent observations.

The time rule and eight frames describe a proxy. The training loader has not been verified on the course image. T1 retains model-estimated metres. Shared masks, endpoint drift, camera scale, ambiguity, thin temporal coverage and selected related clips remain potential sources of label noise. There is no causal estimate of annotation or model improvement. Never infer label accuracy from a byte-exact replay. The pilot is restricted to camera paths and carries no assurance for the other families.

## First complete version

[The full first-freeze table](first-freeze.json) retains task-level evidence reuse, clip counts and risk counts. The first complete selection was frozen at 14:59:29 before drawing any of the final audit examples. The private engineering package passed archive verification at 15:00:57. Archiving does not authorize its use while audit decisions are pending.

| Task | Distinct parents | Clips | Units | Connected groups | Time rule | Historical Gold | Pilot Silver | Automatic only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | 378 | 38 | 163 | 93 | 103 | 0 | 0 | 378 |
| T2 | 103 | 12 | 64 | 16 | 17 | 0 | 0 | 103 |
| T3 | 501 | 26 | 107 | 40 | 130 | 4 | 0 | 497 |
| T4 | 18 | 18 | 18 | 18 | 18 | 5 | 11 | 2 |
| Union | 1,000 | 41 | 352 | 167 | 268 | 9 | 11 | 980 |

Risks overlap. The largest evidence unit supports 11 questions with different physical queries. There are 500 boundary warnings and 295 distance-tail warnings. Thirty-six different questions reuse 24 units associated with old undecided parents. None of the old undecided parents was admitted. The old U decision stays unresolved. Distinct timestamps do not compensate for a genuinely hard-to-recognize target. Only the original presence of the teacher record and its computational consistency are guaranteed for all parents.

The first version concentrates 501 motion questions on 37 source-specific target tracks. One target contributes 45 rows. The largest time intersection over union on one track is 7/9. Of those 501 prompts, 61 have no evaluation proxy image in the interval, 310 have one and 130 have two. Continuous tracking through the brackets cannot prove visibility or answerability. These are distinct training queries with substantial shared evidence. Treat any measured E0/E1 difference as a baseline result under this particular policy.

## Failed first audit and repair

Three fresh contexts were assigned the original random 60 and disjoint targeted 20 under aliases that hid the strata. After two waiters timed out or were delayed, one reader still had no submission. A sealed contingency sent exactly the same 26 questions to a standby in a fresh order. First valid receipt by time was declared before the standby issue, independent of content. The late primary subsequently submitted. Its 26 votes yielded no new explicit contradiction. The late responses contain 7 localizations, 5 categorical matches, 9 uncertain and 5 gaps. The two contexts agreed on the outcome categories for 21 of the 26. Never pool them with the primary sample.

[The first audit](audit-early.json) counted 11 localizable distance questions, 24 categorical matches, one inapplicable motion item, 12 uncertain and 12 gaps among the random 60. The risk panel comprised only T1. It had 14 localizations, five uncertain and one gap. The only inapplicability was independently confirmed on the original 5 Hz interval. Two original T1 values were positive before rounding but the actual serialized answers were zero. The independent reviewer caught these two failures. The first archive is withheld. Its original manifests and ballots remain unchanged.

[The correction](repair.md) excludes all three connected sets. Twenty-eight additional candidate parents were held, including 25 previously selected. The remaining 1,239 candidates have exact overlap-constrained capacity 1,004. The corrected selection replaced 26 entries, since maximizing coverage also affected the optimum outside those groups. No new question, edited answer or replacement clip was used.

## Second complete version

Selection was frozen at 15:09:19. This version has 364 T1, 107 T2, 511 T3 and 18 T4 from 41 sources. It covers 342 units across 164 connected groups. Of the 1,000, 270 pass the old time proxy. Eight Gold and 11 Silver records are included as original parents. The 981 remaining rows are weak-only. There are 495 edge warnings, 286 distance-tail warnings and 57 distinct questions sharing 23 units associated with undecided historical items. The largest unit contains 11 queries. T3 spans 36 video-specific tracks, with a maximum of 45 prompts per track and maximum temporal IoU 7/9. Its coverage counts are 69 with zero proxy images inside, 307 with one and 135 with two. The repaired archive is a separate private export with the same fixed training budget.

[The second freeze](second-freeze.json) passed the corrected numeric check. It failed the [second independent audit](audit-second.json). The random 60 contained 15 localized distances, 22 categorical matches, 13 gaps, seven ambiguous cases and three inapplicable motion questions. All three were confirmed in independent reviews using the actual intervals. The 20 targeted distance rows had seven localizations, eight gaps and five ambiguous cases. The two audit rounds shared 28 prompts. Seven changed their outcome category. This illustrates reader uncertainty, and the rounds are not statistically independent.

The second archive was also withheld. Its three additional connected components remove 37 eligible parents including 26 selected items. The maximum falls to 978 under the original weak policy. No failed archive may be used for training. The [supplemental policy](supplement.md) addresses the 22-item minimum shortfall separately.

## Third complete version (v04)

The [supplemental checks and sensitivity analysis](supplement-result.md) supported a new freeze at 15:28:06. The 963 ordinary and 37 supplementary questions all keep the teacher M0 record and full 30 seconds. The earlier failed versions remain ineligible. Delivery is a single version.

| Task | Distinct parents | Clips | Units | Connected groups | Time rule | Historical Gold | Pilot Silver | Automatic only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | 366 | 37 | 157 | 92 | 101 | 0 | 0 | 366 |
| T2 | 99 | 12 | 54 | 14 | 19 | 0 | 0 | 99 |
| T3 | 517 | 24 | 102 | 37 | 137 | 2 | 0 | 515 |
| T4 | 18 | 18 | 18 | 18 | 18 | 5 | 11 | 2 |
| Union | 1,000 | 41 | 331 | 161 | 275 | 7 | 11 | 982 |

The recorded warnings overlap. There are 487 boundary warnings, 285 T1 depth tails, four small masks and four overlapping masks. Fifty-eight distinct selected prompts share 23 evidence units with a different prior U record. These figures can overlap the supplemental sensitivity results. T3 uses 35 video-specific target tracks and up to 55 prompts on one track. The largest pairwise temporal intersection over union is 7/9. There are 64, 316 and 137 motion prompts with zero, one and two in-window proxy images. One evidence unit serves up to 11 distinct prompts. Repeated views and automatic labels limit the effective information in a training epoch.

## Third audit and delivery

Three fresh panels inspected the [final sample](audit.json) after the freeze. One waiter timed out awaiting the final lock. A second waiter used precisely the same issued ballots. The 60 random prompts included 22 T1, four T2 and 34 T3. Fourteen distance queries were localizable. Two T2 and 27 T3 decisions matched. Nine judgments were uncertain and eight had an evidence gap. The 20 targeted T1 prompts yielded nine localizations, five uncertain and six gaps. Neither sample triggered an explicit objection. Three supplements were in the random sample. The risk sample is uninformative about motion risks. No T4 happened to enter either sample.

Thirty-two of the final 80 appeared in at least one earlier audit. The panel overlaps were 25 with the first and 28 with the second, with two and three changes in outcome category respectively. Earlier failures drove exclusions. The final panel is descriptive and cannot certify the accuracy of the thousand. Keep every unresolved finding. The private archive was read back against the physical dataset and independently recounted. The three complete versions have separate manifests. Only v04 is designated for the next authorized pre-training checks.
