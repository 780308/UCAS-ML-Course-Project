# Course 04 r13 · Why 33 tracks yielded four usable references

**20261230-course-04-r13-01 · r13-1.0 · 30 December 2026 · One development clip · CPU**

**All 29 tracks missing from the usable set lacked a unique discovery-frame binding.** All four qualified tracks passed the literal name check at least once. The remaining obstacle at question time was substantial. Across the 296 geometry observations, 256 failed both tests. Relaxing either test alone added zero timed evidence units. Explicit instance binding with discriminative descriptions is the next hypothesis to test. The idealized ceilings below measure what would survive the other mechanical checks. No new label, visual judgment, training row or model result was produced.

[Registration](protocol.md) · [Descriptive supplement](supplement.md) · Execution record (local archive) · [All aggregate results](results.json) · Portable check (local archive) · Checksums (local archive)

Anonymized partition of 33 tracks and the 30-second timeline of recorded and usable tracks (local archive)

## 1. Where references were lost

We used the approved r12 residual D. Of 15 extension clips and 655 rows, B and the overlapping scene control left 10 clips and 216 rows. The additional exclusions removed no further clips. Nine formal exposures left one clip with 30 structural rows. No earlier grades, initial answer fields or visual results entered the selection. D already had automated exposure. It is unsuitable for estimating prevalence or independent training yield.

The [instructor selector](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/spatial_pipeline/src/spatial_pipeline/pipeline.py#L68-L147) obtained 12 parsed phrases at five discovery instants. One generic phrase was excluded. Eleven distinct normalized candidates remained. The first three selections came from a common frame. Round-robin filling produced eight prompts across the five frames and left three candidates unused. Only the five slots received discovery calls. Nothing here establishes whether unused candidates would have tracked successfully. [Discovery table](discovery.csv)

The [SAM wrapper](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/spatial_pipeline/src/spatial_pipeline/modules/sam31.py#L140-L239) assigns eligibility to a forward track when it is the sole nonempty forward hit at its own discovery frame. Forward and reverse native IDs are local to separately initialized tracking states within a reset session. The wrapper uses unique high-overlap matches of prompt masks to join reverse history. Reverse matches do not grant eligibility. The four unique anchors survived cross-prompt duplicate suppression. The suppressed masks and original prompt mask matrices are unavailable.

| Forward origin or unmatched reverse | Before suppression | Suppressed | Retained | Ever usable |
|---|---:|---:|---:|---:|
| Sole anchor hit | 4 | 0 | 4 | 4 |
| One of several anchor hits | 17 | 1 | 16 | 0 |
| Later forward appearance | 9 | 3 | 6 | 0 |
| Unmatched reverse | 7 | 0 | 7 | 0 |
| Total | 37 | 4 | 33 | 4 |

Four passes had a single hit. Three had 2, 11 and 4 hits respectively. One had zero hits and yielded three reverse-only tracks. One multi-hit pass alone contributed 11 retained tracks and 147 of 296 geometry observations, with no eligible reference. The other four passes with single hits contributed every G0 object-dependent row. [Pass details](passes.csv) count joint participation for each prompt, so a pair or triple appears under multiple prompts. The fields forward_without_anchor and unmatched_reverse_tracks use the pre-suppression population. Retained columns use the 33 final IDs.

All 33 tracks had a nonempty normalized instance phrase, a matching concept field and reliable geometry at least once. Eight distinct names survived normalization. All name collisions were within a single prompt pass. The [teacher checks](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/spatial_pipeline/src/spatial_pipeline/qa/generate.py#L29-L36) include the name and category of every visible ID, including unqualified competitors. An appearance-only field has lower priority than a nonempty instance phrase.

| Geometry observations | Unique string | Conflicting string | Total |
|---|---:|---:|---:|
| Qualified | 17 | 3 | 20 |
| Unqualified | 20 | 256 | 276 |
| Total | 37 | 259 | 296 |

Six unqualified tracks had a unique string at least once. None received a usable reference. At second 0 three tracks passed, and at second 1 four passed. Ten subsequent seconds had one usable reference each. The final 18 seconds had none. All nine timed static rows came from second 0. A distinct string is a syntactic property. The tracking log cannot identify missing competitors, duplicate physical entities or the reason a neural detector failed. [Per-second table](frames.csv)

## 2. What could change on the same masks

A timed unit retains the nearest proxy image and unordered pair for T1, the nearest image and ordered roles for T2, or the target and first/last in-window images for T3. T1 and T2 need an image within 0.5 s. T3 requires two in the closed window. T4 is unchanged at one path and is excluded from all three-task totals. Multiple units can share a scene or event.

| Checks on original candidates | T1 valid / timed units | T2 valid / timed units | T3 valid / timed units |
|---|---:|---:|---:|
| G0, both checks | 8 / 3 | 18 / 6 | 3 / 0 |
| Waive anchor eligibility only | 16 / 3 | 34 / 6 | 5 / 0 |
| U1, perfect names on original eligible tracks | 8 / 3 | 18 / 6 | 7 / 0 |
| U4, perfect references on every retained ID | 1,984 / 463 | 21,512 / 5,036 | 231 / 9 |

The [gate table](gates.csv) shows exactly where combination counts shrink. Waiving eligibility raised pre-geometry T2 combinations from 30 to 66. Of 66, only 34 passed the remaining checks. None of the gains passed timing. With all IDs idealized, 1,818 of 56,058 T2 permutations failed overlap and 32,728 failed the quadrant margin. The T1 count lost 25 pairs to overlap. The baseline used the same valid geometry. U4 counts repeated and potentially indistinguishable tracks and permits many targets per original prompt. This is an intentionally loose structural ceiling.

### Binding at most one track per prompt

All original qualified tracks stay fixed. In each other pass the solution can choose zero or one retained track. U2 requires an observed original forward anchor hit. U3 permits any retained track seen at a geometry instant. All selected targets receive hypothetical perfectly distinctive names. We exhaust every assignment, locking the choice for the clip. The optimizers use final timed units, so these are oracle calculations unsuitable as deployable selection rules.

| Constraint | Assignments | T1 optimum | T2 optimum | T3 optimum | Common assignment T1 / T2 / T3 | Common total |
|---|---:|---:|---:|---:|---:|---:|
| G0 | 1 | 3 | 6 | 0 | 3 / 6 / 0 | 9 |
| U1 | 1 | 3 | 6 | 0 | 3 / 6 / 0 | 9 |
| U2, original discovery frames | 144 | 13 | 20 | 2 | 13 / 20 / 2 | 35 |
| U3, alternative geometry anchors | 2,592 | 22 | 70 | 3 | 18 / 70 / 2 | 90 |

The U3 separate optima cannot all be attained together. The shared maximum is 90. U2 had one joint optimum and U3 had two. The secondary counts in [bounds.csv](bounds.csv) refer to each task's own optimum. [Joint solutions](joint.csv) and [common counts](common.csv) use the same assignment across tasks.

**Concentration changes the decision.** Under the selected U2 joint assignment, 20 timed T2 units span four unordered triples and two proxy instants. Under U3, 70 span 16 triples but all come from one instant, using six track IDs. Common T3 yield stays at two units on one target in both regimes. Improved original-frame grounding is a smaller first test with broader T2 time coverage here. The large U3 total provides no evidence of a training gain or actual success at a new anchor.

## 3. Why adding a time alone has limited scope

The original generator rejected ten tracks before enumeration. Of 891 windows, 506 failed consistency, 81 had coverage gaps, 65 failed displacement, eight failed direction margin, 228 failed references and three passed. The [motion table](motion.csv) includes all 231 after motion checks. Count windows and targets separately.

| Rejected window coverage | Windows | Eligibility only | Collision only | Both | Distinct targets | Target and pair keys |
|---|---:|---:|---:|---:|---:|---:|
| Zero | 14 | 0 | 1 | 13 | 12 | 14 |
| One | 162 | 2 | 3 | 157 | 19 | 34 |
| Two | 52 | 0 | 0 | 52 | 8 | 9 |
| Union | 228 | 2 | 4 | 222 | 20 | 55 |

Every one of 226 collisions involved a simultaneously recorded same-pass competitor. The 1 Hz grid and maximum 1.6 s observation gap force the target to be present at every intervening geometry sample in a passing motion window. This design cannot expose a purely disjoint-time conflict on D. It does not invalidate concerns about the [full-window union rule](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/spatial_pipeline/src/spatial_pipeline/qa/generate.py#L158-L204) under other grids. Two midpoint geometry checks passed on one target, neither in the two-image layer.

The 52 two-image windows used only two distinct image pairs. Their nine target-pair keys repeated up to ten times. Forty-nine spans had continuous records and three had gaps. At the preregistered nearest-to-midpoint proxy image, 25 windows had an exact target mask and 27 had no scheduled tracker sample. In the [descriptive follow-up](nominations.csv), all 25 exact occurrences, seven distinct target-time keys, had another recorded mask with the same normalized name. The other eight keys were unscheduled. Across all 228 failures only two exact nominations had no recorded namesake, both on a single key. Across both images in each of the 52 windows, 45 of 104 occurrences had an exact mask. These counts use different denominators. Neighbors never substitute for exact samples.

The three accepted motion questions shared one target and one proposed time with no exact tracking sample. A time-only edit after generation cannot alter G0 acceptance. Whether readers could use a time or an appearance cue remains open. A new target assignment would constitute a separate generation intervention.

## 4. Supply and next decision

The [administrative replay](sources.csv) verified 160 distinct inventory entries, 12,720 internal comparisons and 320 comparisons to earlier development sources plus two screen controls. We retained the 40 previous-source derivatives, 20 reserved-city clips, 20 earlier uses and five r11 reservations outside the candidate pool. The other 75 files comprise 73 later-related files and two prior-contact or linkage flags in five reserved blocks. No media archive was reopened for this check. The prior archive receipt, metadata and similarity screens cannot establish complete parent walks, route adjacency, independent sources or redistribution rights. The [teacher allows course use](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/readme.md#L41-L66). Maintain separate records for parent URL or creator, license scope, absolute source interval, route overlap, recodes and connected split assignment. Unknown components remain reserved. Seek course provenance first, then separately approved licensed sources if necessary.

Zero training clips have been released. Eligible N and eventual shortage remain unknown. The released inventory still lacks 1,000 distinct rows. Even 75 fully cleared files would require 13.33 net rows per clip on average. The hypothetical common assignments cannot be used toward that budget. [Loader verification](loader.md) separates the checked evaluation proxy from pending formal input verification.

**Recommended next experiment, subject to separate approval.** First establish whether selected existing masks correspond to physically distinct objects that a blinded reviewer can localize in the unmarked inputs. Include multi-hit discovery cases and single-hit controls. Lock localization, visible distinguishing features, competitors and abstentions before film and diagnostic checks. For confirmed targets compare original wording with a time-only edit separately from a new instance description or rebinding. Use balanced independent readers, avoid repeating a trajectory for one reader, preserve the original interval, axes and answer and use child IDs for changed text. Report correct localization, misidentification, abstention and distinct supported evidence, with separate AI and human records. Do not run new perception until the earlier r11 reverse failure has been diagnosed under separate authorization. Defer S0/S1/S2 comparisons until independent sources supply alternative choices.

This design borrows the upstream error tracing and blind review principles in [Yang et al., Appendix B.1](https://arxiv.org/pdf/2412.14171v2#page=13) and instance localization and temporal identity checks in [Wu et al., OpenBench annotation appendix](https://arxiv.org/html/2512.19683v2). No equivalent sensor registration, bidirectional point tracking or independent physical truth was obtained here.
