# Course 04 r12 · Generation, selection and identification-time capacity

**20261230-course-04-r12-01 · r12-1.0 · 30 December 2026 · Local CPU development audit**

Only one development clip remained eligible for individual inspection. All three equal-size draws selected the same camera-path question. **There is no contrast with which to rank the strategies here.** Three motion windows yield only one potential identification time on one target. No visual identity judgment or rewritten question was produced. The current audit cannot support a training release.

The owner approved the [revised research direction](../../DATA_CONSTRUCTION.md) before this study. It puts evidence-aware generation and selection first. Same-input answer correction remains a conditional subexperiment. The [prospective rules](protocol.md) preceded the new cache intake. The execution record (local archive) includes versions, code, timing, checks, corrections and limitations.

## 1. What was counted

H20 and H15 below are overlapping [historical aggregates](../20261228-course-02a.md), never pooled with D. Only D used clip-level caches, geometry and question structure. The formal human08 register supplied exposed clip keys only. No answer, prior judgment, preview or protected media entered selection. One prior scene concern was already among the five B exclusions. The pre-issue additional controls removed zero further clips. After the nine actual human exposures, only one clip remained. All five source blocks remain reserved.

| Step | Clips | T1 | T2 | T3 | T4 | Rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H20 prior total | 20 | 177 | 58 | 577 | 13 | 825 |
| H15 extension | 15 | 108 | 36 | 500 | 11 | 655 |
| After B and the overlapping scene | 10 | 57 | 30 | 122 | 7 | 216 |
| After additional pre-issue controls | 10 | 57 | 30 | 122 | 7 | 216 |
| D after actual exposure | 1 | 8 | 18 | 3 | 1 | 30 |

The net removals from H15 were 439 and 186 rows. D remains previously processed development material. Even the H15 and H20 time counts (180 and 226) describe candidate coverage. No formal training row is authorized by this audit. [Exclusion counts](exclusions.csv).

## 2. Where the generator loses candidates

Counts below are pre-reservoir opportunities. T1 uses unordered pairs at geometry frames, T2 ordered triples, T3 enumerated windows after track eligibility, and T4 one path per input. Do not sum these unlike opportunity units or convert them into recoverable questions. An unavailable frame with too few tracks contributes no combination for that task.

| Scope | Task | Candidates | Reference rejection | Other rejection | Valid | Timed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| H20 | T1 | 20,186 | 20,004 | 5 | 177 | 48 |
| H20 | T2 | 450,912 | 450,726 | 128 | 58 | 20 |
| H20 | T3 | 9,334 | 2,583 | 6,174 | 577 | 145 |
| H20 | T4 | 20 | 0 | 7 | 13 | 13 |
| D | T1 | 2,009 | 2,000 | 1 | 8 | 3 |
| D | T2 | 56,058 | 56,028 | 12 | 18 | 6 |
| D | T3 | 891 | 228 | 660 | 3 | 0 |
| D | T4 | 1 | 0 | 0 | 1 | 1 |

D had eight concept passes, 33 tracked objects, 296 reliable geometry observations and four objects whose reference was eligible in at least one geometry frame. These objects need not be simultaneously eligible. The original generator left 9 reference-eligible T1 pairs and 30 ordered T2 triples. Mask overlap rejected 1 and 12 respectively. The strong combinatorial effect of a single repeated or ineligible object makes the rejection counts large.

For motion, 10 tracks failed the observation minimum before enumeration. Of 891 windows, 506 failed motion consistency, 228 failed reference eligibility or uniqueness, 81 failed annotation coverage, 65 failed displacement and 8 failed the direction margin. Three survived. The recorded teacher total of 898 rejection events includes those 10 tracks. The correct window rejection numerator is 888. All 30 valid structural IDs matched the untruncated approved export. No first answers were extracted or changed.

**Additional descriptive check after the first run.** Of the 228 reference failures, 2 had only an ineligible instance reference, 4 had only a name collision and 222 had both. Both checks failed in 1,992 of 2,000 T1 and 55,992 of 56,028 T2 reference rejections. Different objects in one combination can contribute the two flags. The teacher checks literal names and categories. A duplicate string and a visually ambiguous target are different observations. [Generator flow](generation.csv) · [All rejection units](reasons.csv) · [Reference failures](reference_losses.csv).

## 3. Policy capacity and overlap

S0 retains structural candidates. S1 applies the existing time conditions. S2 is the subset passing the registered mechanical stress tests within S1. No visual judgment went into these counts. The 0.1% mask-area cutoff, border rule, depth tails and stability checks are exploratory choices. A flag does not invalidate a question. A pass does not prove it answerable. The screen (local archive) and policy logic (local archive) state the exact tests and order.

| Task | S0 raw | S1 raw | S2 raw | S0 capped | S1 capped | S2 capped | Matched per policy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | 8 | 3 | 0 | 5 | 3 | 0 | 0 |
| T2 | 18 | 6 | 0 | 12 | 6 | 0 | 0 |
| T3 | 3 | 0 | 0 | 1 | 0 | 0 | 0 |
| T4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| Total | 30 | 10 | 1 | 19 | 10 | 1 | 1 |

The raw pools cover 9, 5 and 1 connected evidence groups. A reuse unit also distinguishes T2 roles, nearest sample or T3 frame pair as defined in the protocol. All three timed distance rows had a minimizing point in a depth tail. The six timed relative-direction rows shared a single unordered group. All six had small-mask and edge flags. Each flag means at least one queried mask met the condition. The same mask need not trigger both. No timed row was missing a required technical check. Only T4 survived S2, including the two endpoint-drop tests. The motion stress test on time-passing questions has an empty denominator.

| Stage | S0 ∩ S1 | S0 ∩ S2 | S1 ∩ S2 | All three | Union |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw question IDs | 10 | 1 | 1 | 1 | 30 |
| Capped question IDs | 6 | 1 | 1 | 1 | 23 |
| Capped evidence units | 10 | 1 | 1 | 1 | 19 |
| Matched question IDs | 1 | 1 | 1 | 1 | 1 |

Capped S0 and S1 share all ten S1 units, but four representatives differ because the cap is applied independently within each pool. ID Jaccard is 6/23. The only matched stratum had one available choice for every policy. The illustrative 10/10/20/5 per-policy audit lacks 44 of 45 slots under matching. Ignoring cross-policy matching but respecting those task quotas, the separate capped deficits are 28, 35 and 44. The two surplus S0 T2 slots cannot fill other tasks. This finite audit target is unrelated to the course training budget. [Capacity](capacity.csv) · [Intersections and differences](overlap.csv) · [Overlapping flags](flags.csv) · [Audit gaps](audit_gap.csv).

## 4. What an identification time could change

| Scope | Zero images | One | Two | At least one image | Existing explicit cue |
| --- | ---: | ---: | ---: | ---: | ---: |
| H20 | 55 | 377 | 145 | 522 | 0 |
| H15 | 46 | 328 | 126 | 454 | 0 |
| Prior replay after B and scene controls | 13 | 100 | 9 | 109 | 0 |
| D | 0 | 3 | 0 | 3 | 0 |

A sample time is a wording opportunity. It tells us nothing by itself about correct localization. The D nominations all collapse to one target and one time. The nominated picture was unscheduled at 5 Hz, so there were zero same-frame checks and no same-frame competitor decision. Both neighboring planned observations were valid for each nomination. Each strict exterior span had at least one confirmed gap. Local support and continuity over a larger interval answer different questions. All three identity checks remain pending. No annotation or picture was added.

A separate generation probe examined the 228 T3 reference rejections at a central **geometry** instant. Among 14 zero-image, 162 one-image and 52 two-image windows, the exact local name test passed for 1, 1 and 0 respectively. Both successes used one track. These are neither recovered QA rows nor tests of a visible time cue. Zero confirmed additions enter supply. For G1, preverify the intended target on a real input image and compare original and time-only wording on the same frozen pool with independent reviewers. A revised window belongs to G2 and requires a fresh directional check. [Cohorts](motion.csv) · [D timing details](anchors.csv) · [Full counters](results.json).

## 5. Supply and decision

The [last source accounting](../20261230-course-04-r11-01/REPORT.md#inputs-status-and-budget) leaves a gross ceiling of 75 files within reserved blocks. Eligible N is unknown. Zero clips have been released. The confirmed inventory lacks all 1,000 training questions. The eventual deficit is unknown. We do not extrapolate D, import the failed r11 outputs or count alternative wording as new evidence.

At a hypothetical N of 75, the requirement is 13.33 net rows per clip. At the historical time-only rate of 226/20 = 11.3, the illustrative total is 847.5. Rounding the 152.5 deficit upward gives 153 whole rows before further losses. This illustration assumes a constant historical rate and complete source clearance. At net yields of 8, 10, 12 and 15 per clip one would need at least 125, 100, 84 and 67 cleared clips. Each current T4 clip supplies at most one camera path. Task quotas and evidence diversity can increase the requirement. [Conditional budgets](supply.csv) · [Minimum clip counts](clips_needed.csv).

**Next decision.** Defer equal-size policy comparisons on D. Prioritize verifying parent walks, route intervals and licensing, securing independent development and training sources, and checking the actual training sampler. Separately diagnose the r11 tracking failure before any new perception. Then prioritize a small G1 study of unique instance references with and without a time cue. Adding a time cue does not change the G0 eligibility checks or create missing images. Its effect on human localization remains unmeasured. Compare S0/S1/S2 only once alternative choices exist across multiple independent groups. No follow-up was started.

## Report note

The generation audit located losses both before and after QA construction. In one remaining development clip, four of 33 tracked objects supplied usable references at some geometry instant. Motion consistency and ambiguous references removed 734 of 891 enumerated windows. The three surviving windows shared one sampled identification opportunity. All matched policies forced the same single camera-path item. The data establish a capacity and comparability problem in this subset. They cannot establish a superior policy, a correction rate, a causal mechanism or a training benefit.
