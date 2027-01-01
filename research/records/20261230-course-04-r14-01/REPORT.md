# Course 04 r14 · When eleven tracks identify one plausible pedestrian

One previously admitted 30-second development clip, eight discovery prompts, one fixed evaluation proxy, two independent AI key builders and four other AI readers. The study tests instance identification. No original answer changed. [Protocol](protocol.md) · Reproduction and review (local archive) · [Tables](results.json)

## Why P6 matters

Both key builders saw several human-shaped silhouettes on a wall before they saw segmentation. With the outlines and adjacent RGB frames, both found one foreground pedestrian whose stride, clothes and carried item changed relative to the scene. Ten other outlines stayed attached to the wall. A dress-like garment is visually compatible with the prompt, with some uncertainty over its precise cut. The remaining ten depictions do not supply ten real people for motion questions. This is an AI interpretation on one scene.

All **55 P6 pairs** had zero shared mask pixels at discovery. Each pair had observations at 43 to 78 common tracking instants. The ten tracks classified as depictions at discovery contributed **682 of the 757 tracking masks and 132 of the 147 geometry observations** associated with P6. These post hoc totals classify tracks by their anchors only. Subsequent masks can drift. Repeated measurements of the same wall are dependent. Neither low overlap, persistence, nor a valid depth calculation establishes that an instance belongs to the requested category. [P6 counts](p6.json) · [Pair audit](pairs.csv)

The other ten required pairs comprise one within P5, three within P8 and six between them. Both builders distinguished their underlying objects. All 65 pairs were disjoint at discovery. The nonreferent column is a reporting subdivision for 55 pairs involving at least one depiction. Both maps distinguish the 11 image regions. There are 45 depiction–depiction and ten pedestrian–depiction pairs. None supplies two physical pedestrians. No duplicate, part-only or merged anchor was identified. This result does not establish the absence of identity switches elsewhere.

## From discovery to five probes

| Stratum | Retained at anchor | Distinct intact | Compatible | Bound | Enhanced wording | Designated key |
|---|---:|---:|---:|---:|---:|---:|
| Four singleton controls | 4 | 4 | 3 | 3 | 3 | 3 |
| P5 | 2 | 2 | 2 | 1 | 0 | 0 |
| P6 | 11 | 1 | 1 | 1 | 1 | 1 |
| P8 | 3 | 3 | 2 | 1 | 1 | 1 |
| P7 | 0 | 0 | 0 | 0 | 0 | 0 |
| Total | 20 | 10 | 8 | 6 | 5 | 5 |

The instructor found 21 forward anchor hits. One suppressed multi-hit mask was unavailable. Six later forward tracks and seven reverse-only tracks account for the other 13 of 33 retained tracks. Their presence remains relevant for competition. The audit does not add these as newly bound candidates. One control failed because the visible garment did not substantiate the specific clothing term. One intact candidate in P8 also lacked the requested facade evidence. Independent maps agreed for all 20 anchor classifications and compatibility decisions.

P6 restored the only supported candidate among its retained hits. P5 and P8 designate a new target by the frozen tie break. Original intent is unknown. The selected small sign in P5 lacked reliable distinguishing attributes. Its stronger-looking competitor could not replace it. The selected sign was also absent at the designated earlier proxy. Five pairs of standalone probes retained the original noun phrase with the same identification time. B added two visual cues, such as a hair feature and bag for P6 or shape and glazing for P8. The narrow blue strip in one control is visible beside the building. Its ownership is uncertain, as the builders noted. Treat it as a contextual cue, with possible wording error. Neither a successful click nor apparent glazing verifies construction materials. No motion, location or answer cue was added. A is already time-cued. This study does not measure the effect of adding time alone.

Across 160 candidate-image cells the two maps jointly identified 57 regions, including depictions, with 100 absent and three uncertain. Separately, 20 cells had an exact mask, 40 had no observation at a scheduled instant and 100 were off the tracking grid. A visible depiction is still ineligible. The three keyed samples with exact masks had common interiors fully inside the corresponding nearest-neighbor resized masks. Two other keys relied on exact RGB plus temporal evidence. No neighboring mask filled a missing time. [Roster](roster.csv)

## Blind localization

Each arm had two fresh, separate AI contexts. Each read all five probes, in its own order, with the same eight unmarked proxy images. All first records were locked before four short native RGB windows were released. Readers had no other wording, reference map, tracking output, automated answer, scores or feedback. AI readers may share model biases. These are repeated decisions on five targets and four instants in one clip. No human contributed a rating.

| Group | Original with time A | Enhanced with time B | Interpretation |
|---|---:|---:|---|
| Controls | 6/6 | 5/6 | Two stable double successes and one strict regression |
| P6 | 2/2 | 2/2 | No gain in identification |
| P8 | 0/2 | 2/2 | Both A readers reported multiple plausible buildings |
| Scorable total | 8/10 | 9/10 | One improvement and one regression |
| Seven planned control or multi slots | 8/14 | 9/14 | Four unissued readings per arm retained in the denominator |

Both A readers recognized that the wall silhouettes were graphics. P6 isolates an upstream semantic matching failure. It gives no evidence that adding visual attributes helped readers here. P8 is the single positive result for wording. Declaring multiple plausible referents is a reasonable response to A. It does not count as a unique hit or a confirmed misidentification.

One B reader gave matching features but clicked a truck mirror outside the two precommitted interiors. A post hoc mask check includes the click and its immediate neighbors. This suggests a conservative-key loss. It remains **unresolved**. The confirmed wrong-object count is zero. The four follow-up windows corroborated 19 first interpretations, including one judgment of ambiguity. One A judgment on P8 remained uncertain. No film outcome changed a first score. The frozen advancement rule fails on the control regression, even with two stable controls, a novel double success at each discovery time and one improvement. The small apparent difference cannot establish a general gain or harm. [Reader counts](localization.csv)

## Capacity at the same geometry and timing rules

| Level | T1 units | T2 units | T3 units | Total units | Timed rows |
|---|---:|---:|---:|---:|---:|
| G0 original structure | 3 | 6 | 0 | 9 | 9 |
| r13 U2 best joint hypothetical assignment | 13 | 20 | 2 | 35 | 47 |
| r14 fixed assignment with ideal names | 10 | 4 | 2 | 16 | 28 |
| Dual physical identity support | 1 | 0 | 2 | 3 | 12 |
| Also two B hits at every required sample | 0 | 0 | 0 | 0 | 0 |

G0 reproduced 8, 18, 3 and 1 structural rows by task. T4 is a separate original path with one timed row and no identification experiment. The 23,728-row reference-free enumeration preserves teacher geometry checks. G0 and U2 are structural comparators. The fixed assignment keeps 121 T1–T3 rows before timing. Its 16 timed units share just one unit with G0. Eight G0 units drop with the failed P2 control, two distance units and six ordered direction units. Fifteen new hypothetical units rely on ideal names and track identity. Counts at these levels use different evidence requirements. A difference between levels cannot be read as the effect of the wording treatment.

The only jointly verified static pair used two original controls, including the one with the unresolved B click. All four ideal timed T2 role orders require the same triple at one instant without full identity links. Fourteen overlapping motion windows on the P6 pedestrian use only two distinct endpoint pairs. Eleven windows fit the common identity span of frames 246–405. The 256–320 pair accounts for four of four covered windows and the 320–384 pair for seven of ten. Only frame 320 was tested blind for this pedestrian. The other three extend past the shared span. An additional constructor check at every display frame of their union found a partial occlusion without a clear swap. It cannot extend the dual span. There was no independent direction verification.

All three physically supported units lack conclusive independent localization of every role or endpoint. They remain pending for answer support. Each target was probed blind at exactly one time. Neither endpoint pair could possibly have dual B localization at **both** times in this design. The final T3 zero is therefore a coverage limitation, even for a perfectly identified person. The final T1 zero also depends on strict scoring. No valid inference about direction, metric accuracy, answer labels, thousand-example supply, selection strategies or training follows. All unverified opportunities remain outside the conservative count. [Full counts and differences](capacity.csv) · [Previous joint bound](../20261230-course-04-r13-01/joint.csv)

## Decision

Retain the instructor baseline. Before any wider comparison, design a separate test of depicted versus physical referents, a union of independently validated visible target parts for scoring, and endpoint coverage. Freeze any new key rules prospectively. Use a separate question about the same object's continuity across both endpoints or separate readers per endpoint to avoid repeat exposure. Preserve direction, geometry and loader checks as separate gates. No automatic expansion, relabeling or training.
