# Course 04 · r16 continuation and r17 evidence audit

**Run 20261231-course-04-r16-02.** The original generator remains the working method. Neither verifier received an eligible real comparison. The [final training-side audit](#final-production-result-after-the-supplement) covered 41 of 845 questions. Four camera paths passed review. No formal example was released. See the [report note](#report-note), [registered comparison](protocol.md), [time amendment](extension.md), [initial results](aggregate.json), [combined results](supplement.json) and [checksums](SHA256SUMS).

## Method comparison

The instructor [source revision](https://github.com/mingrui-wu/UCAS-ML-Course-Project/tree/6d4537e3f816eb92e941a938a8d62a515fa4deb1) stayed unchanged. The starting research worktree was dirty at `ce61b5a482673605a683f1fd1a427b0791c1d993`. The input worktree, a snapshot of the tracked patch, the package inventory and per-phase code receipts are preserved privately. The [registration](protocol.md), [replay instructions](REPLAY.md) and the [earlier stop](../20261231-course-04-r16-01/REPORT.md) distinguish this execution from the time-limited attempt.

### Can either verifier add a usable example?

M0 is the instructor generator. M1 permits additive verification by the original 7B model. M2 changes only the verification backend to 8B. The three arms use one shared perception pass per available clip. Discovery remains on the original model. Pre-sampling order, unmodified canonical rows, seed 0 and the single 2,000-per-task research reservoir are fixed.

The 8B backend fits this lab device for the registered synthetic request. The [pinned checkpoint](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) passed local checks on four BF16 shards, 11 supporting files and 750 indexed tensors. The original 7B model and the 8B verifier passed an instruction check and a 3,584-input plus 512-output synthetic stress case with BF16 and SDPA. On the admitted attempts the sampled device peaks were 18,071 and 18,653 MiB. Timings were 22.322 and 27.947 seconds for the respective synthetic processes. Their visual token counts for the stress workload were 3,468 and 2,883. The first attempts are retained but excluded because generation defaults could reactivate sampling. The corrected wrapper checks the effective greedy configuration. These are deployment measurements, with different native visual tokenization, and give no evidence of accuracy. See [backend attempts](backend.csv).

Five of six registered method positions completed. The sixth failed inside the original forward tracking propagation with an empty conditioning dictionary. Its yield is unknown. There was no replacement or second perception pass. The five caches produced 285 valid M0 rows and retained all of them. The task counts were 67 T1, 14 T2, 199 T3 and 5 T4.

A reference-only relaxation exposed 811 shadow proposals in 333 groups. The frozen rule nominated one whole group in each of three eligible positions, covering 9, 1 and 1 proposed rows. Each contained a suppressed rival and an unverified rival class, and one also had an unresolved target class. None met the complete-competition condition. Both backends therefore received **zero real groups**, out of the shared ceiling of 12 requests. Two other completed positions had no qualifying opportunity. There was no second choice of group, no truncation of rivals, no addition and no displacement. See [opportunities](opportunities.csv).

All three selected lists were identical. M1 minus M0, M2 minus M0 and M2 minus M1 had observed and bounded changes of zero on the shared selected rows. This cancellation includes common uncertainty. A failed position has no such bound. Neither the six-position completion criterion nor the positive gains required globally and in at least two blocks were achieved. Keep M0. Backend superiority remains untested.

### What survives selection at equal budgets?

S0 admits valid questions. S1 also requires the original timing condition. S2 additionally excludes registered risk and unknown flags. Collapse repeated evidence separately inside each policy before matching by position and task. A matched cell contributes at most two examples per strategy. The [24-cell table](method-grid.csv) includes 4 unavailable cells, 3 observed zeros, 7 observed cells without a common draw and 10 matched cells. There is no matched T2 example.

| Policy | Raw rows | Capped units | Matched | K | C | X | U | P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 | 285 | 91 | 11 | 4 | 0 | 1 | 6 | 0 |
| S1 | 86 | 50 | 11 | 5 | 0 | 1 | 5 | 0 |
| S2 | 32 | 12 | 11 | 5 | 0 | 0 | 6 | 0 |

The three matched lists share five rows and have a union of 20. Two of five common controls overlap this union. All 23 required items were assessed, leaving 262 other shared rows pending. The 23 comprise six K, three X and 14 U. No C was established. Six supported items represent six evidence units, five connected groups and three source positions. The three X findings concern a single fixed target in one connected group spanning two units. Counts of questions cannot be interpreted as independent replications.

S1 minus S0 gained one observed K unit, with an uncertainty range of **−2 to +3**. S2 minus S1 gained zero, with a range of **−3 to +4**. These are worst-case changes on the fixed paired rows after preserving shared decisions. They are not confidence intervals. Neither contrast had a positive lower bound in any provisional block, and not all decisions were determinate. No policy won. The lower X count in S2 is descriptive and occurs alongside a reduction from 91 to 12 available evidence units.

The single observed gain from S0 to S1 comes from T3. The three motion selections changed completely, adding two supported items and losing one. From S1 to S2 the two supported motion items stayed fixed. An X gave way to a U. Both motion contrasts span zero to one additional unit. The five T4 selections stayed fixed, while T2 supplied no matched item. The largest source of uncertainty is T1, contributing ranges of −2 to +2 and −3 to +3. The registered calculation allows unresolved items to receive future evidence. The existing distance examples still lack the independent scale needed for that evidence. If that limitation persists, neither policy can add a supported distance example in this comparison. Under that descriptive restriction both differences narrow to zero through one, again with no positive lower bound. See the task-specific bounds in the [method results](aggregate.json).

Of 15 reviewed items passing the timing check, one was affirmatively inapplicable. Of eight reviewed items outside it, one motion question was supported with a single sample inside the window. The latter met the separate exterior endpoint checks. Across all three supported motion questions, 24 localizations were rechecked. Twelve had same-frame masks and twelve relied on an independently annotated visual interior. No neighboring mask was substituted. None of the 23 zero-coverage method rows received a visual review. The [timing](timing.csv) and [motion](motion.csv) tables retain the unreviewed denominators. A hard timing threshold can discard usable evidence and still pass a defect. This example-level result cannot estimate how frequently either event occurs.

### What each review could see

Fresh AI reader contexts received one anonymous packet each, in a network-isolated read-only view with an external submission path. Both readers first saw the unchanged English question, any original options, timing and the same unmarked eight-image proxy. The second stage became available only after the reader's complete first return was sealed. The first lock required an independent object or path judgment, without the instructor answer. A later film judgment cannot upgrade an uncertain first view. The same reader's two observations are paired. The second reader did not see the first reader's work.

T1 and T2 included native query images. T3 included the complete question interval and precise endpoints. T4 included the entire 450-frame path. To retain temporal coverage, chronological full-frame sheets used at least 448 by 252 pixels per tile for short target intervals and 320 by 180 for global travel. Native endpoint and additional detail views were available. A reduced image can hide identifying features. The course training loader was never run, and these observations condition on the evaluation proxy only.

After both sets of locks, a separate technical context had access to measurements, tracking, segmentation, reference geometry and the automatic answer. For a proposed T3 K or C, another context marked target and rival interiors independently, without the earlier clicks. The check used complete proxy pixel coverage and valid masks only on exactly scheduled frames. Device or track identifiers alone did not establish an answer. T1 lacked independently measured scale in this material, so numerical agreement could not produce a strict K or C.

K means joint support for the original legal answer. C records support for an alternative without changing the original. X requires affirmative evidence of inapplicability. U is an unresolved reviewed example. P remains unfinished. For K, both readers had to support the same legal answer at both stages. The motion localization check required the same four-way agreement for a final T3 C. For other alternatives, the registered rule allowed independent uncertainty when the primary pair and technical finding agreed and there was no contrary decisive observation. The X rule also required a compatible technical defect and rejected contrary decisive observations. The support table reports the stricter count with a corroborating defect from the other reader. All outcomes are AI judgments. No human submitted answers. Access logs and attestations support reconstruction of what was displayed but cannot prove attention or physical correctness.

### What the film added on the method sample

The [transition counts](transitions.csv) separate information available at the first lock from information supplied later. Two readers on 23 method questions give 46 paired observations. Twelve retained the same supported legal judgment. Eight became answerable after the film, six for T3 and two for T4. Twenty stayed uncertain, including all 18 observations of the nine T1 questions. Six involved a defect. No supported choice changed to another supported choice. In particular, seeing more frames increased the number of affirmative observations from 12 to 20, yet those eight additional observations could never become first-stage support. Reader pairs share questions and visual evidence.

This points to two different constraints on yield. For an ambiguous moving object the generator needs distinguishable evidence in the images available to the learner. A better verifier of the full clip cannot create a missing endpoint. For a distance question, a high-resolution image can help identify a surface while leaving the metric scale undetermined. Independently measured distances or scale anchors would be needed to resolve that uncertainty. These limitations apply under this audit protocol.

### Resource incident and containment

The sixth production slot failed during reverse tracking. The stock tracker raised an empty-conditioning exception. The pre-launch UUID probes and immediate check were clean. A separate monitor later detected another compute client in ten of twenty late samples. Free memory fell to 722 MiB at one observation. No out-of-memory exception was logged. The 23,370 MiB sampled peak belongs to the shared board. The available evidence cannot establish whether competition affected the tracker. The owned process exited with code 1 at 01:38:11 +08. Its 01:38:13 release record showed 24,076 MiB free, zero utilization and no compute process. Two more immediately following samples confirmed release.

The first retrospective checker stopped on later occupancy. Its subsequent bounded observation produced no stdout. The supplemental check used the original exit timing, empty-device evidence, the process lease and a fresh check for the owned worker. Independent review verified the failure, containment, absence of a usable cache and the new dispatch and release checks. The failed source stayed at its original position, with unknown yield. No retry, substitution or reuse of partial output occurred.

Later launches excluded the affected device and another intermittent device. A pinned observer required sustained idle time, a single pre-bound UUID, the original checks and full serial release. The first worker after the incident passed 38 sustained idle observations over about 185 seconds. All 157 samples in its additional monitor were free of competing and unclassified clients. A 2% utilization observation followed the clean release while no compute process was present. The last 11 samples were idle. These controls reduce contention risk but cannot guarantee exclusive use between observations.

## Production design and source accounting

The purpose was to assemble a development package with a strict audited subset and a larger, separately graded inventory. Only the unchanged M0 generator could supply production. The method comparison could not redirect the production list. The owner authorized earlier unexposed, screened material related to development footage on the training side only. A related route cannot also serve as an independent test.

The [intake table](intake.csv) records 160 distinct members of the 3,148,983,283-byte instructor archive. We verified 11 kit entries, every member digest and the receipts for 12,720 internal comparisons, 320 prior-source comparisons and two controls. The exclusive exclusions comprised 40 earlier sources, 20 reservations, 20 old development positions, five r11 positions and two possible overlaps. The original screening flags overlap those exclusions. No separate count of flags was subtracted. Among 73 related candidates, six positions were for the paired method comparison and five earlier pilot reservations remained closed. This left **62 frozen production positions**. Full parent, route and absolute interval evidence was available for zero members. The independent-source count is unresolved. The formal release count at intake was zero.

The laboratory window began at 22:48:41 and registration closed at 22:50:22 on 2026-12-31 in Asia/Shanghai. The local `spatial-course` environment used Python 3.12.16, torch 2.7.1+cu126, torchvision 0.22.1+cu126, xFormers 0.0.31, Transformers 4.57.6, PyAV 16.0.1, OpenCV 4.11.0 and NumPy 1.26.4. The package dependency check passed. We verified 18 original annotation model files against the controlled inventory. The existing stack uses Qwen2.5-VL-7B-Instruct for discovery, SAM 3.1 Multiplex for tracking, MoGe-2 for depth and Depth Anything 3 for camera poses, with direct fusion. The four-shard 8B inventory was checked separately. See the [prior weight receipt description](../20261231-course-04-r16-01/REPORT.md) for the earlier transfer status. The later installation and observed backend test in this run supersede that incomplete download.

The host reported eight RTX 4090 devices with 24,564 MiB each, driver 570.169 and a CUDA 12.6 PyTorch build. The initial storage snapshot reported 710 GiB free on the data volume and 459 GiB of available RAM. A per-user quota utility was unavailable. No scheduler command or environment restriction was identified in the lab shell. Owner permission applied only to idle devices under the recorded checks. A UUID lock coordinates cooperating workers and cannot exclude other lab users. The combined concurrency ceiling was two. A single application process could see only its own card. The [execution procedure](REPLAY.md#lab-procedure) gives the actual command forms and prerequisites. Non-inference jobs had no GPU visibility. The protected worker used one logical device at a time. Only the local annotation stack and synthetic model exercises ran. The formal course checkpoint, validation set, scoring service and training instances were outside this study.

### What enters the inventory

On the authenticated caches we regenerated all valid rows before the stock reservoir could remove them. The production rule keeps the first copy of an exact repeat and withholds ID or answer conflicts. No duplicate or conflict triggered those rules in this run. Mechanical grades and reviewer outcomes are separate. Grade A passes S2, B passes timing but has a risk or unknown flag, and C fails timing. A passing mechanical grade grants no release. The two general draws sample evidence units per task and batch. An additional draw targets remaining B or C units. A shortfall stays in its own cell. Every confirmed defect holds its connected group until cleared. Pending members of a held group do not become additional confirmed defects.

One first-batch film render stopped on SIGTERM before issue. We preserved the partial files, rechecked the original eight-image submission and verified the regenerated prefix against the retained bytes. The reissue had the same assignment and first-stage lock. No reader used the interrupted material. The review records include only sessions with access. No original response was replaced.

### Completed worker with a failed supplemental observation

The original worker at production position 11 completed ten stages and produced 36 candidates. The additional control correctly refused a normal release. One of 139 observations had no attributable process, 1.972 seconds after the last profiled child stage, 0.416 seconds before the child returned successfully and 0.620 seconds before the original idle release. The 250 ms samples showed a decrease from 18,459 to 17 MiB of device memory. Four subsequent samples showed 100 percent utilization at 17 MiB. A separate observation also saw 100 percent utilization with zero compute clients and 24,076 MiB free. Ten later observations in each external series were idle. The recorded device peak was 19,281 MiB. The peak in samples attributed to this worker was 19,256 MiB.

The observer read the process list, checked local process information and sampled device status in separate calls. The record does not distinguish process disappearance from a permission error. The timing is consistent with a process exiting during these reads. Identity, causation and continuous exclusivity remain unknown. The stock worker's technical success and eventual release were independently verified. The original supplemental check still fails, and the ordinary supplemental receipt remains absent. We kept 39 retrospective evidence entries and a separate 42-row observation prefix, with capture-time digests. Some auxiliary records, including the additional exit timestamp and after-probe, were first pinned retrospectively. This does not establish their prior immutability.

Two passive resource logs also ended early with status 143 during separate non-inference work. They held 305 and 45 readings. Neither authorized a launch. We preserved both, checked that their collectors were no longer active and required a fresh observation window. During the second production batch an independent reader recovered a display interruption by reloading the supplied pages before submission. The reader reported complete coverage and the transport record passed all page checks. Access records alone cannot establish the quality of a visual judgment.

After the historical review, an independent reviewer rejected the first proposed continuation controller. New occupancy after a snapshot could escape the check, and the wrapper could record an invalid parent process. No application ran through that version. The revised path rechecked the append-only device record at every approval read, verified the session and process ancestry, and required 122 consecutive idle samples over at least 600 seconds after the preceding worker. The original 38 readings were the exact suffix. A separate approval covered a single trial at position 12. Its 1,312 process observations and 104 supplemental device checks passed. A further review allowed only positions 13 through 15, in order. This change concerned device safety alone. No output criterion or source position changed.

The first precheck at position 15 failed the immediate device test after 122 idle samples spanning 605 seconds. The call stored no measurement for that instant. Two later passive samples recorded a compute client, so the reason for the exact failed check remains unknown. No stock worker had been staged or started. A separate reviewer reconstructed the refusal, the earlier exits and the approval chain. The original rejection remains in force. The reviewer allowed one new precheck on a different authorized card under the unchanged controller. Select the first fully eligible device in a fixed order from five alternatives. Both qualifying tails had to begin strictly after the externally recorded halt. Only a matching precheck could authorize the first and only stock attempt.

The alternate card passed. The operator checked both qualification snapshots and four live ledger reads against the later halt receipt and the single precommitted device. Each of the six checks spanned about 605 seconds. The only stock launch completed, producing 188 rows. Positions 12 to 15 had 5,058 session observations in total and 401 supplemental device observations. No competitor or ambiguous record appeared in these 401 samples. No additional GPU position was admitted.

### Source limitations and transfer controls

A separate read-only audit reconstructed the seven exclusive intake counts and all 20 controls. It matched the three original production admission orders and checked scheduled identities against the staged inputs. The 73 candidates share neither a registered video digest nor a recorded screening component with the 87 exclusions. All three allocations nevertheless span the same five provisional blocks. Forty clips have an approximate parent time, all outside the 73. No clip has an independently verified parent, route and absolute interval. The protected-digest comparison was limited to a frozen six-entry registry. A negative screen cannot rule out every scene overlap. The records designate internal coursework use. They do not establish redistribution rights.

A successful zero-yield clip remains in the source map with its cache. A failed clip has no eligible cache. Only clips with exported items need corresponding videos. The [inspection package procedure](REPLAY.md#development-package-and-future-handoff) describes this difference. A graded parent can be unreviewed. A strict parent requires separate corroboration and no active group hold. Repeated questions can share the same proxy evidence. The cumulative inventory and the one-per-unit pilot must therefore be counted separately.

The [arithmetic verifier](../../src/course_r17_arithmetic.py) checks consistency of the disclosed counts. The initial version accepted contradictory versions of eight table relationships on each of two development snapshots, even when the copied table checksums were recomputed. The revised version rejected all 16 alterations. An independent reviewer replayed nine classes of counterexample on both snapshots and both source editions. The 36 rejections were consistent with the original, unaltered snapshots. These tests concern reporting reliability, without establishing identity or geometric truth. The publication fixture now explains how to verify the teacher object and the encoder used for synthetic media.

### Checking delivery against both review stages

The original proxy and film checkers conflated a logged `page` event with a complete data transfer. The server keeps the union of chunks per asset across the session. Once that union is complete, fetching one more chunk can emit another event. Independent review caught this during the accepted two-batch readback. In the eight-image stage there were 52 required sheets, 93 events and 66 complete chunk sets. For the film stage there were 42 required native detail images with 54 events and 48 complete sets, 154 required sheets at tile width 448 with 218 events and 166 sets, and 72 sheets at tile width 320 with 72 events and 72 sets. These are asset instances within reader views. Every required asset had at least one full set. The [time table](visual.csv) already used distinct asset identifiers within each session. No rating, release or access decision depended on how often an asset was retrieved.

Keep the original logs and failed verification attempts. For the corrected count, reconstruct each stream by view and asset, check it against its issued bytes, clear the per-asset chunk set after each complete set and distinguish any remaining partial chunks. This measures transport. It cannot show that the reader inspected each pixel. An earlier reconstruction also used sheet-only numbers where the issuer counted native detail pages and sheets together. Using the recorded global ordering resolved the discrepancy without changing an issued view.

## Measured cost

The [worker table](workers.csv) counts all registered positions, including both failures. Device peaks are sampled board usage. The production peak of 23,370 MiB occurred on the contested failure. The maximum among completed nonempty production workers was 21,659 MiB. Peak RSS is per measured process. Allocated disk growth below sums each worker's displayed values for the measured paths. Summing raw production bytes first would give 4,691.58 MiB, a difference of 0.01 MiB from rounding. Empty entries in the [stage table](stages.csv) mean unavailable measurements.

| Cohort | Positions | Worker sum (s) | Worker time union (s) | Board peak (MiB) | RSS peak (MiB) | Worker disk growth (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Method | 6 | 1,427 | 945 | 21,657 | 16,321.00 | 1,782.72 |
| Production | 15 | 4,660 | 4,181 | 23,370 | 16,823.57 | 4,691.59 |

Across these workers the union was 5,126 seconds. Using only completed stages with `layer=worker` and excluding the similarly named driver entries, the method and production median tracking stages took 198.75 and 194.82 seconds. Median completed clip stages took 249.04 and 260.84 seconds. Tracking and other stages are nested inside the clip duration. Different steps of a failed clip can still have completed measurements.

| Median completed stage (s) | Method | Production |
| --- | ---: | ---: |
| Sampling | 12.32 | 11.97 |
| Object discovery | 13.62 | 15.11 |
| Tracking | 198.75 | 194.82 |
| Depth | 8.72 | 8.92 |
| Pose | 16.79 | 17.12 |

The first two rows each have six and fifteen measurements. The latter three each have five and fourteen. Full-attempt times, sample peaks, per-process allocator metrics and failed stages stay separate. Resource measurements do not include a formal model fit.

## Delivery window and interrupted reads

At 05:02:55 on 1 January 2027 the owner removed the six-hour rule, allowed further batches and retained a firm closing interval of 07:20–07:45, Asia/Shanghai. The [prospective amendment](extension.md) governs new work. The original roster and audit draws stood. Another five serial launches would have required about 67 minutes of worker time and minimum idle observations, then about 35 minutes of review at the previous batch's pace. There was too little margin to resolve another contention incident and independently check the delivery. We reserved the remaining 47 inputs and used CPU time to increase coverage on the completed sources. A third passive resource survey ended with status 143 after 81 readings. It authorized no launch.

In the third core batch two returns stopped progressing. One technical role had accessed 11 distinct pages. In a different packet, an independent reader had submitted the first stage on four questions and accessed 14 of the 29 film pages. Neither interrupted stage had submitted a return. The cause is unknown. The coordinator attempted to resume the same contexts. Before inspecting outcomes, the operator froze a one-time recovery rule, original contents and access histories. An independent reviewer checked those receipts and the conditions for intervention. Both sessions still had zero submissions for the interrupted stage and no recorded activity for over 900 seconds when checked again under exclusive locks at 05:27. Any new activity would have blocked retirement.

Each old access path was closed. The affected records moved intact to private archival storage. Checks covered individual file digests, inode identities, access logs and the exact original path mapping. Separate exclusive attempts exited successfully before any new path was shared. For the technical role, the original two visual pairs and technical evidence digests stayed fixed. For the other packet a new independent context started with the same four questions from the first stage. The old first-stage observations were retained separately. They cannot be paired with a different reader's film judgments or counted as a new replication.

The three archived sessions account for 11, 8 and 14 distinct pages in the technical, first-image and film views respectively. Their access intervals totaled 240.85 seconds, or 194.89 seconds after overlapping time was removed. These cover the first to last recorded event in each old session. They are excluded from the completed-pair timing and outcome tables. No unanswered stage was assigned a rating. The technical and independent replacements were issued separately. All other completed locks were preserved. The new independent reader's film invitation was acknowledged after resuming its own context, with no further reassignment. Both stages were sealed by 05:41:20. A separate synthetic two-message rehearsal verified receipt across consecutive stages while the same context remained active.

## Production capacity before decisions

Three batches used positions 1 through 15 of 62. Thirteen supplied candidates. One finished with no candidates and one failed. The failed position has unknown yield. Reopening the original inputs required the exact registry as well as the structural plan. An initial independent counting script compared the inner plan without the outer registry digest and stopped. The corrected script reconstructed the complete registered plan, including its source digest, for all three original admissions. No record was changed. The counts below precede any group hold.

| Production batch | Parents | Units | Connected groups | Timing pass | A | B | C grade | Core draw |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 116 | 36 | 17 | 35 | 3 | 32 | 81 | 11 |
| 2 | 344 | 70 | 24 | 99 | 50 | 49 | 245 | 11 |
| 3 | 385 | 99 | 34 | 124 | 27 | 97 | 261 | 11 |
| Total | 845 | 205 | 75 | 258 | 80 | 178 | 587 | 33 |

| Task | Parents | Units | Connected groups | Active sources | Timing pass | A | B | C grade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | 150 | 60 | 33 | 12 | 41 | 2 | 39 | 109 |
| T2 | 66 | 36 | 5 | 4 | 22 | 0 | 22 | 44 |
| T3 | 620 | 100 | 28 | 12 | 186 | 70 | 116 | 434 |
| T4 | 9 | 9 | 9 | 9 | 9 | 8 | 1 | 0 |

There were 61 units used once. The 27 units with at least ten uses supplied 336 parents, all in T3. The most reused unit supplied 17 parents. T2 also has substantial dependence. Thirty-six ordered observations reduce to five connected groups when the nearest image and role order are removed. A second observation can ask a different question while reusing the same underlying scene. The count of units describes the chosen representation of evidence. It cannot establish statistical independence.

The [concentration statistics](aggregate.json) measure how often two independent draws with replacement from the same table would use the same source or the same generated answer. The calculation sums squared category shares before visual review. In T3, the most common automatic label accounts for 524 of 620 rows (84.5%). Label concentration is 0.725536. The largest source contributes 195 of 620 rows, giving source concentration of 0.168798 across all twelve contributors. Even a choice that ignored the video could agree with 524 of these generated labels. This describes label imbalance in a dependent candidate pool. It says nothing about the true distribution of motion or the accuracy of any trained model.

The original draw contains 33 distinct units and 28 groups from all 13 contributing sources. Sixteen questions passed the timing condition. The five A, eleven B and seventeen C-grade draws stay in that audit regardless of later holds. These counts reflect a small registered set of general and targeted checks. The audit does not support extrapolation to population precision.

## Original audit result

The native workers and the authenticated full replay agreed on 845 valid rows. Here `stock_selected` in [workers.csv](workers.csv) refers to the unmodified generator under the study ceiling of 2,000 per task. This ceiling differs from the example configuration. The [CPU replay](replay.csv) established an input-specific sufficient cap after counting. Neither pass lost a valid row. There was no duplicate parent removal, ID conflict, conflicting answer or new wording child. The failed tracking position contributes no candidate row. Its potential yield remains unknown.

| Original production task | Reviewed | K | C | X | U | P in the full inventory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | 9 | 0 | 0 | 0 | 9 | 141 |
| T2 | 9 | 0 | 0 | 1 | 8 | 57 |
| T3 | 9 | 0 | 0 | 4 | 5 | 611 |
| T4 | 6 | 4 | 0 | 0 | 2 | 3 |
| Total | 33 | 4 | 0 | 5 | 24 | 812 |

Each of the [two general rounds](audit.csv) covered 12 units with 2 K, 1 X and 9 U. The targeted round covered nine further units with 3 X and 6 U. All three targeted shortfalls were in T4. No question qualified for the narrow wording-only repair test. We did not test the efficacy of adding a recognition time here.

Of 16 reviewed questions passing the [timing check](timing.csv), 4 were supported, 3 were inapplicable and 9 were unresolved. The 17 outside the check comprised 2 inapplicable and 15 unresolved. The 103 passing and 172 nonpassing units share 70 units, leaving 205 in the union. A different window on the same target can change coverage while using the same image pair. Counting those partitions as independent data would inflate supply.

### What prevented support

The two readers supplied 66 paired observations. Nine retained a supported judgment. Eighteen moved from uncertainty to a supported judgment after seeing the film. They comprised six T2 observations, ten T3 observations and two T4 observations. Another 29 remained uncertain and ten involved a defect. There was no change between two different supported legal choices. These [within-reader transitions](transitions.csv) do not measure correctness. The 18 later decisions were unavailable at the first lock.

All 18 T1 observations remained unresolved. The nine technical assessments also lacked independent scale. The T2 and T3 rows of the [support table](support.csv) are important for construction. The technical stage reached an affirmative answer on five T2 and two T3 items, yet neither task had a supported legal judgment on the first eight-image view of this audit. All four retained items came from the six reviewed T4 questions. Each had four supporting observations and technical confirmation. The second reader also corroborated the defect for each X. No provisional K or C for a production motion question reached the independent localization step in this core set.

The [original ledger](disposition.csv) quarantined five groups containing 69 parents. Five had established defects. The other 64 remained unreviewed. The remaining 776 parents comprised four individually supported parents and 772 graded-only parents, of which 24 were unresolved and 748 were pending. No unit crossed dispositions here. The original four strict units, 181 graded-only units and 20 withheld units account for all 205 units. The [original aggregate](aggregate.json) and its 17 CSV tables keep this denominator. A fresh support check of an individual question could still be affected by a new defect in its group.

The five reviewed grade A items all came from T4. The four strict findings therefore cannot identify a screening advantage for grade A over B or C. In particular, all 70 grade A motion questions were outside the original draw. They represent only thirteen motion units. The [grades](grades.csv) and [timing](timing.csv) tables preserve this distinction. An aggregate comparison without controlling for task would confound the mechanical rule with the mix of questions.

For T3, the [tracking summary](motion.csv) found a complete series of nonempty same-track observations across the chosen proxy pair for 36 of 47 zero-image windows, 242 of 387 one-image windows and 179 of 186 windows with at least two images. The remaining 163 rows included 106 interrupted series, ten questions without a pair and 47 boundary cases. A scheduled series can follow a different physical instance or the wrong part of a stationary object. These three sets count questions with repeated evidence. They do not estimate a rate of visual identification.

### Independent release readback

All three registered development cutoffs were independently accepted. The third check verified 15,366 original cache members, reproduced the five third-batch generator outputs on CPU, checked both stages of each review and matched each cumulative outcome, group hold and count. It re-examined the new confirmed travel paths against pose translations and the displayed evidence. A stationary object mistaken for motion and an ambiguous three-object reference affected four and six parents respectively in the third batch. Neither was silently relabeled. The separate original eight-image return from the interruption contained no contrary decisive observation on the retained judgments. No combination across different identities was used.

The cumulative original package passed an independent offline readback with 32 files, 13 inspection videos, 845 parents and four pilot rows on four videos. The original teacher exporter and preflight were invoked using the development registration only. Replaying the teacher evaluation function on the 13 inspection and four pilot video instances verified 5,850 and 1,800 decoded timestamps respectively. All 528 question-to-image references agreed with the corresponding proxy. These reference counts include two readers on 33 questions at eight times. There were 304 native RGB comparisons, 76 sheet instances and 22 optional native accesses across the reader sessions. The 117 sheet events contained 90 full sets of chunks. Repeated delivery did not add observations.

A second reconstruction checked the film stage on the 13 inspection copies. The 66 reader-question pairings required 6,624 frame references, corresponding to 3,148 different delivered RGB frames. We verified the chronological order and the displayed bytes against the delivery. Repeated requests and reused sources do not create new evidence.

| Stage and medium | Required assets or observed optional assets | Logged page events | Complete sets of chunks |
| --- | ---: | ---: | ---: |
| Eight-image proxy sheets | 76 | 117 | 90 |
| Optional native proxy images | 22 | 22 | 22 |
| Required film details | 64 | 76 | 70 |
| Film sheets, 448-pixel tiles | 232 | 331 | 251 |
| Film sheets, 320-pixel tiles | 108 | 108 | 108 |
| Optional native film images | 26 | 26 | 26 |

All required assets had a complete set. Although every required frame was represented in a delivered view, native resolution was not required for every displayed frame. Of 96 endpoint references, 72 required a native detail view. Eighty-six had a logged complete native transfer. The four pilot items all concern a camera path, whose endpoints can be reviewed on the sheets. Ten of the sixteen corresponding endpoint references also had a native transfer. No training-loader or attention claim follows. The original three-batch proxy and film replays took 109.46 and 190.67 seconds respectively and ran concurrently.

The [access table](visual.csv) includes 58 completed sessions across 36 contexts for the method and original production audits, with 1,145 distinct page instances within sessions. The elapsed intervals sum to 22,264.80 seconds. Removing overlap gives 10,629.21 seconds. The corresponding production figures alone are 8,508.86 seconds summed and 4,446.14 seconds in the union. A session starts at the information request and ends at submission, so these measurements can include transfer and recovery delays. They do not measure human labor.

## Final production result after the supplement

The [window amendment](extension.md) allowed the next sealed packet only after complete readback of the preceding one. The controller admitted the first non-core batch 1 packet at 05:53:41. The readers sealed their film returns at 06:02:49 and 06:10:07. Technical review closed at 06:13:09. At the precommitted 06:15 intake cutoff, independent localization remained open. It closed at 06:15:39 and the packet passed readback at 06:16:03. Neither of the other two packets was opened. We reconstructed the cumulative record at 06:17:32. A second pass compared the full result byte for byte under canonical serialization at 06:19:04. Times are local on 1 January.

The [supplement](supplement.json) includes **eight more questions** on eight units in eight groups from two sources. They added eight units and five groups to the original set of reviewed evidence. One was an A-grade camera path. The other seven were B-grade. The fixed priority and limited opportunity produced a different mix from the general audit. The supplement tests individual cases and cannot estimate the prevalence of a failure. The original 33 decisions and the original grading rules are unchanged.

| Task | All parents | Reviewed in total | K | C | X | U | P | Units outside held groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | 150 | 12 | 0 | 0 | 0 | 12 | 138 | 60 |
| T2 | 66 | 10 | 0 | 0 | 1 | 9 | 56 | 30 |
| T3 | 620 | 12 | 0 | 0 | 5 | 7 | 608 | 86 |
| T4 | 9 | 7 | 4 | 0 | 0 | 3 | 2 | 9 |
| Total | 845 | 41 | 4 | 0 | 6 | 31 | 804 | 185 |

The supplement added one X for an apparently stationary object assigned a motion direction and seven U. The X falls inside an already held group. It added no strict example and withdrew none. The 41 reviewed questions cover 41 units and 33 groups. Five affected groups still hold 69 questions, including six X and 63 unreviewed relatives. The grade-only pool consists of 31 U and 741 P. The [original disposition table](disposition.csv) describes the earlier cutoff only. These are the final, disjoint private inventory partitions.

| Partition | Parents | Permitted interpretation |
| --- | ---: | --- |
| Strict pilot | 4 | Four individual T4 judgments on different clips, development use only |
| Grade A only | 76 | Retained for inspection after S2 |
| Grade B only | 153 | Timing pass with risk or unknown evidence |
| Grade C only | 543 | Outside the time rule |
| Withheld | 69 | Connected to a confirmed defect |
| Total | 845 | Original canonical parents counted exactly once |

A unit is counted as available if at least one of its parents lies outside the held groups. The 185 available units include the four strict ones and evidence that is unresolved or unreviewed. The private inspection index also provides overlapping lists for all 31 unresolved and all 804 pending items. These are views of the same records. In particular, the 63 pending relatives under hold are already included in the overall pending count. No child version was eligible, no answer changed and no sample entered formal training.

### Why the extra motion candidate stayed unresolved

One additional T3 question met the preliminary answer check. Both independent readers gave the same direction on both views and the technical judgment supported that direction. An independent localizer marked target interiors and rivals without seeing either reader's clicks. Five of eight clicks were in the accepted interior and the exact-frame mask. One was in an accepted visual interior on a frame without scheduled tracking. Two missed the marked target interiors. The registered [confirmation check](../../src/course_r17_confirmation.py) requires all eight to qualify. The final status is U. An interior can be a conservative subset of the visible object. Missing it does not demonstrate that a reader selected a different instance or that the direction was wrong. It shows that agreeing on the direction could still leave the evidence for the intended object incomplete.

### Independent reconstruction

A separate reviewer checked the original three cutoffs, the packet priority and opening time, both reader assignments, all 41 paired reviews, technical findings and the supplementary motion reference. The reviewer reconstructed 15,366 cache members, 6,300 frame times from 14 completed production positions and 3,638 distinct stage images from the original sources. The reviewer compared the strict identities, export order and five held groups with the earlier decision, then independently approved the cumulative development package at 06:27:58. The approval grants no formal training eligibility.

The reviewer saw no evidence that either missed localization hit a rival. The additional X was consistent with apparent motion of the visible surface of a stationary target in a group of 19 parents already withheld. Both observations concern the registered individual cases. They cannot establish the frequency of incorrect tracking or measure the relative quality of the two Qwen models. Source logs cannot exclude undocumented prior exposure or reconstruct a suppressed competitor whose mask was never saved.

### What changed across the two views

The [combined calculation](REPLAY.md#combined-reader-and-timing-counts) counts 82 reader-question pairs from the 41 production reviews. The supplement added 16 such pairs. Two retained a supported choice, two gained one only on film, ten remained uncertain and two involved a defect. The extra gains occurred in T3. No supported choice switched to a different supported choice or became uncertain.

| Task | Pairs | Same supported | Supported only after film | Uncertain throughout | Involved a defect |
| --- | ---: | ---: | ---: | ---: | ---: |
| T1 | 24 | 0 | 0 | 24 | 0 |
| T2 | 20 | 0 | 6 | 12 | 2 |
| T3 | 24 | 2 | 12 | 0 | 10 |
| T4 | 14 | 9 | 2 | 3 | 0 |
| Total | 82 | 11 | 20 | 39 | 12 |

In T3 the number of affirmative reader observations rose from 2 on the proxy to 14 on film. Both initial affirmations concern the same item whose localization remained uncertain. Additional viewing can resolve an observation without providing the learner that information. No T3 item from this production audit passed all checks. The paired method audit had three supported T3 items on different material. The two samples serve different purposes.

All eight added cases met the timing condition. Of the 258 production timing passes, the current outcomes are 4 K, 4 X, 16 U and 234 P. Of the other 587 they are 2 X, 15 U and 570 P. Both sets have zero C. The additions do not enlarge the grade A motion sample. None of the 70 A-grade motion questions has received an individual verdict. These figures cannot rank mechanical grades.

### Final package and visual readback

The cumulative CPU build and separate full readback completed at 06:31:00 and 06:33:20. Their command logs span about 167 and 140 seconds respectively, including the authentication and reconstruction steps. These durations use filesystem birth and last-write times rounded to seconds. The new manifest covers 32 files. The release has 13 inspection videos, 845 canonical parents, a complete index without a training registration, the strict list, and four ordered pilot records with four matching videos. The private disjoint and overlapping ID indexes are outside that sealed package. Both are pinned to this exact manifest.

A separate reviewer verified the actual package and both indexes, decoded the 7,650 inspection and pilot frames, and checked the canonical identities, order and ShareGPT content against the earlier pilot. All four retained entries matched byte for byte. The independent time calculation reproduced the supplementary and production intervals. The earlier published method summary permits a comparison only at its displayed precision.

The post-release pixel replay took 73.43 seconds with peak RSS of 184,076 KiB. All 5,850 inspection frame times matched. The two supplemental sources accounted for 900 of these frames. The four pilot copies were byte-for-byte identical to their inspection videos. We repeated the teacher sampling on the supplemental sources. Both readers saw the same eight-image proxy for the relevant source. The verification checked 32 proxy tile instances and 32 corresponding stored image instances. All eight required proxy sheets had complete transfers.

The 16 film observations referenced 1,574 frames, comprising 6 T1, 2 T2, 666 T3 and 900 T4 references. These used 556 distinct RGB frames across the two sources. The verifier checked 1,112 stored native files, 72 chronological sheets and their pixel correspondence. All 24 endpoint references appeared in the delivered views. Twenty-two also had complete native transfers, including every T1, T2 and T3 endpoint. A full transfer and independent pixel replay verify availability and fidelity without measuring a reader's attention.

The supplement accounted for four new contexts, six sessions and 130 distinct page instances within sessions. Its summed and overlap-adjusted access times were 1,286.08 and 1,018.83 seconds. Across both the method study and the production work there were 40 contexts, 64 completed sessions and 1,275 such page instances. Their summed intervals were 23,550.88 seconds and the time union was 11,648.05 seconds. Computing the union before rounding accounts for a 0.01-second difference from adding displayed subtotals. No session time was added to worker wall time to estimate total duration.

## Supply and the next construction decision

The course target is 1,000 distinct supervised examples, each used once in a formal fit. The project additionally asks for breadth of evidence. With one exemplar per unit, even accepting every current parent could supply at most 205 units before group holds and quality checks. That leaves 795 units to find. The remaining 47 registered files would have to contribute an average of **795/47 ≈ 16.915 new units per file** under that optimistic condition. If no new item qualified from the current backlog, the requirement would be higher. The 47 are files under related-source reservations. Their independent, formally eligible yield is unknown. Repeating a different wording of a question on the same observations cannot fix a shortage of distinct evidence.

There is also an audit constraint independent of the visual verdicts. At the registered cap, the twelve full batches can each supply at most twelve core inspections. The final two-file batch has at most two T4 paths and at most eleven core inspections. The design ceiling was **155 core inspections** across 62 files. The three completed batches yielded 33 core inspections instead of the maximum 36, lowering the attainable plan ceiling to 152. After the first three batches, the remaining nine full batches and one partial batch can supply at most 119. Even if all 119 were new and strictly supported, the four original units would still require at least 877 other supported units, or a minimum of 110 additional packets of at most eight, counting work past the core cutoff. This calculation keeps the core findings fixed. It does not assume 110 packets are available or that every new inspection will succeed. See the [workload calculation](REPLAY.md#review-workload-for-a-possible-production-continuation).

The [sensitivity calculation](REPLAY.md#supply-sensitivity-at-the-final-cutoff) uses the latest group holds. Its first two rows grant every counted unit a future supported example, even when there is no evidence yet that such an example is possible. A missing temporal endpoint, for instance, cannot pass the present motion rule. The ten T3 questions without a pair cannot simply be subtracted as ten different available units. In contrast, an image at the tracking boundary can still be visually inspected.

| Existing evidence credited | Existing units credited | Additional units required | Required mean per unstarted file |
| --- | ---: | ---: | ---: |
| All units outside held groups | 185 | 815 | 17.340 |
| Same, without T1 in the absence of a measured scale | 125 | 875 | 18.617 |
| Only the final strict pilot | 4 | 996 | 21.191 |

In the last scenario, even perfect conversion of the 119 possible future core inspections would leave 877 supported units to find in the unstarted files through at least 110 **further** packets. If future T1 items also lack independent scale, the design ceiling loses three T1 slots in each of ten future batches. The upper bound on core gains falls to 89. At least 907 more units would then require 114 packets. Both minima assume every additional inspection succeeds on a different unit. The one completed supplemental packet contributed no strict unit. Earlier inspections cannot be counted again.

The practical shortfall to the 1,000-example target is **996** when giving credit for the four development examples. Formal clearance is separate. With source authorization, native-loader behavior and course eligibility still open for these items, the released formal count is **zero** and the formal gap is **1,000**.

### Recommended next step

Keep M0 and the two separate inventories. For the next authorized **construction** cycle, measure new, independently supported units per reviewed hour and per source, with losses itemized for missing endpoints, wrong identity, missing scale and uncertain geometry. The existing grades prioritize inspection only. The production audit must not be used to tune their thresholds. Before a larger launch, reserve the formal budget and verify the eight input frames and supervised-token coverage in the actual loader with the existing probe. Check source rights and isolation in parallel. Retain the registration and inspector time for each new batch.

The next useful intervention can operate before a question is written. On separately frozen training-side material, require a complete candidate and rival inventory at the actual images, keep the original object and measurement, and check that the intended instance can be identified at every required endpoint. Measure the change in supported units and the number lost at that gate at equal source and review budgets. Preserve a blind sample of rejected cases. A low-coverage example already passed both endpoint checks in the method trial. Eliminating all such questions would lose it. A more capable annotation model is worth testing once real, complete competing instances can reach both backends under a shared budget.

An identity cue can be studied separately only if the physical instance, time window and original legal answer have independent support. A cue cannot calibrate a distance or make a stationary object translate. Require an independently measured scale for T1 or carry it as unresolved. Additional labor for dual review and rights-cleared sources with diverse evidence is necessary to scale. Keep the base evaluation and first conforming fit protected. The current pilot is unsuitable for either a formal run or an estimate of training gain.

## Verification and limitations

The laboratory test suite covers the instructor code, private operators, the earlier selection policy, and the r12 through r17 research checks. The isolated publication tree runs the same instructor tests and the portable r15 through r17 checks. An optional test imports the historical r12 module only where it exists. The publication tree instead includes the portable capacity implementation. See [portable checks](REPLAY.md#portable-checks) and [machine-independent arithmetic](REPLAY.md#machine-independent-arithmetic).

In the post-supplement runs, the lab passed 112 instructor tests in 1.67 seconds and 826 research and private tests in 74.02 seconds. The isolated branch passed 112 instructor tests in 1.79 seconds and 418 portable tests in 26.59 seconds. The one portable skip concerns the optional historical policy comparison covered on the lab host. Each research run reported three warnings about a package interface, a CPU run disabling CUDA autocast and a deprecated import. No test failure remained. The two trees also agreed on the original arithmetic, combined findings, inspection counts, workload bounds and paired transitions. The [replay file](REPLAY.md) supplies independent commands for those calculations.

The first prepublication check stopped before any transfer. Two entries in the draft checksum file were also digests of internal receipts' source documents. The independent release review found only the prospective protocol and nonidentifying aggregate fields suitable for public use in those two documents. The separate [publication note](extension.md#publication-note-added-after-review-on-1-january-2027) follows the unchanged protocol text. The public supplement orders object keys consistently. A recursive comparison preserved all fields, types, values and array positions. Formatting alone cannot remove sensitive content. The original controlled documents and initial drafts remain private. No membership or privacy check was relaxed. The existing scan then passed across 58 intended paths.

Git's whitespace check found a terminal blank line in one backend test file. The laboratory file is bound to two run receipts, so only the separate public edition drops the final line feed. Its parsed Python syntax tree is identical. Both laboratory receipts were rechecked. The branch suite repeated after this formatting change, with 112 instructor tests passing in 1.76 seconds and 418 portable tests passing in 26.80 seconds. The same optional check was skipped.

The additional serial review controller passed 34 current cases and 46 compatibility cases. The original delivery replay included 21 image and timing tests. The private index tests checked disjoint membership and rejected eleven malformed or inconsistent cases. The counts tests covered confirmed, uncertain, conflicting, missing, duplicate and altered assignments and the different confirmation requirements for motion and other alternatives. These test runs overlap in coverage and should not be added to estimate the number of independent checks.

The extended export checks used synthetic records before any live use. The audited version of the visual verifier passed 13 CPU tests. The parent rerun took 17.08 seconds and reached 430,708 KiB of peak RSS. The independent reviewer also reconstructed a synthetic three-packet case with 1,350 decoded frames and rejected chronology and transfer errors. For each live use the controller verified the manifest against an external receipt, inspected the exact two module directories, ownership and permissions, and restricted imports to the reviewed files.

A reviewer identified an overly strict arithmetic condition before the additional findings were examined. The first reporting script required four affirmative visual judgments for every alternative C. The registered non-motion rule allows an independent abstention if the primary pair and technical finding support the same alternative and the independent reader supplied no conflicting decision. The corrected calculation retained all four affirmations for K and for a final T3 C, including motion localization as applicable. The original adjudication code, stored ratings and release requirements stayed fixed. The reviewer exercised 12,492 synthetic combinations and verified the checks for withdrawals, unsupported strict additions and inaccurate motion totals. Only K can enter the strict pilot. Each actual C or X holds the affected group, including a pre-confirmation defect whose final result became uncertain.

### Data cutoff and elapsed time

The data cutoff was 06:38:37 on 1 January 2027 in Asia/Shanghai. Wall time from the recorded start was 28,195.64 seconds, approximately 7 hours 50 minutes. Two conservative interruption exclusions totalled 1,880.35 seconds. The remaining 26,315.29 seconds include supervision, execution, review and handoff intervals. They are neither GPU hours nor a measurement of continuous attention. The private run directory occupied 25.104 GiB of allocated space at that snapshot, including packages, retained attempts and the isolated publication worktree. The separate final publication review, repository synchronization and owner handoff follow the data cutoff. The delivery window is 07:20 to 07:45 local time on 1 January.

## Responsible use and reproducibility

The [course repository](https://github.com/mingrui-wu/UCAS-ML-Course-Project/tree/6d4537e3f816eb92e941a938a8d62a515fa4deb1) advertised the same main revision when checked again at 06:37 on 1 January. The instructor implementation remained unchanged. This project used only local annotation weights and course training-side clips. Nothing was uploaded for training or evaluation. No fine-tuning, formal model inference, validation feedback, graded test or human response entered this audit. The eight frames describe the instructor's evaluation processor input. The native training loader remains to be measured on the approved course image.

The owner provided the delivery priorities, scope and timing. Codex coordinated the stages and recorded the experiments. The configured `course_architect` and `core_reviewer` roles use GPT-6.3 Astra at xhigh reasoning. The architect examined the design, continuation options and resource decisions. Separate reviewers checked the design, implementation, blind transport, incident dispositions, quantitative evidence and release gates. The `source_reader` and `practice_tutor` roles use GPT-6.2 Sol at high and xhigh reasoning respectively. Their work included source tracing and engineering, synthetic tests, checks of resource handling and private image review. Fresh visual, technical and localization assignments used separate contexts. A two-stage reader was retained across both views. Agreement between AI contexts with shared model families, instructions and images does not provide an independent human reference. These names describe the project configuration, separate from the two Qwen backends measured on the lab host.

The publication branch `research/evidence-based-data-construction` continues the same experiment as the earlier r16 stop at `0cea5e228687e8defdb6b336383a7b37dd3893ae`. The isolated publication tree is based on that commit. It preserves the separate working copy used during execution, including unrelated edits. The portable selection module includes its capacity dependency. The lab used its historical implementation. The private operator scripts, access traces, raw questions and answers, media, source names, mappings and receipts remain outside the public tree. [Replay instructions](REPLAY.md) describe what a separate checkout can verify.

## Report note

The original generator produced 845 candidates from 15 new positions. Repeated observations reduced this to 205 evidence units. The supplement brought the review to 41 units with four strictly supported examples, all camera paths, six affirmative defects and 31 unresolved cases. Only one item per unit was inspected. The remaining 804 questions have no individual verdict. Our selection rule and source dependence preclude a population precision estimate.

The method comparison isolated two actionable problems. A complete set of rival instances was unavailable for every nominated verification group, so a larger annotation model never received a real comparison. Separately, the eight-image timing rule both admitted an inapplicable question and excluded a motion example supported on both views. In production, joint directional agreement once failed the independent localization requirement. Construction should preserve the observations needed to identify a target and its rivals before considering a change of backend. No experiment here measured fine-tuning benefit.
