# How we selected 1,000 spatial video questions

**Course 04 · 31 December 2026 to 2 January 2027 · Asia/Shanghai**

The [r19 handoff](20270101-course-04-r19-01/REPORT.md) contains **1,000 distinct questions on 41 original 30-second clips**. All answers come from the instructor pipeline (M0). The questions share 331 units of visual evidence. Only 18 carry an additional review designation. The team kept the original 7B annotator and left the experimental geometry and short clips out of the training package.

This page traces those decisions through r15–r19. The studies measured annotation and data supply. They contain no fine-tuning or validation scores for the course 3B model.

## Why keep the 7B annotator?

In [r15](20261231-course-04-r15-01/REPORT.md) the proposed verifier endorsed all 20 candidates on one development clip. The [first r16 attempt](20261231-course-04-r16-01/REPORT.md) stopped during checkpoint transfer. On [resumption](20261231-course-04-r16-02/REPORT.md), all three nominated groups lacked complete evidence about competing objects. Neither verifier received a real group. The identical 285-question lists therefore tell us nothing about relative recognition ability.

[r18](20270101-course-04-r18-01/model-report.md) gave both configurations the same 40 real cases directly. Independent AI readers agreed on the reference for 38 before seeing model outputs.

![Correct out of 38. Strict scoring gave 7B nine and 8B twenty-four. Removing a single outer code fence gave 7B eighteen and 8B twenty-five.](20270102-course-04-annotators.svg)

Under the registered parser, 14 of the 15 wins for 8B involved an invalid 7B response. The [secondary analysis](20270101-course-04-r18-01/model-sensitivity.md) removed one enclosing Markdown code fence from saved outputs without rerunning inference. The paired result changed from 15 wins and zero losses to nine wins and two losses for 8B. **Both scoring rules found new serious instance errors with 8B**, which blocked replacement. Each checkpoint also used its own processor and chat template. [Paired counts and device measurements](20270101-course-04-r18-01/model-aggregate.json)

## What helped with false motion?

The pipeline estimates object position from the surface visible in each mask. A moving camera can reveal a different part of a stationary object and shift its estimated center. The [geometry study](20270101-course-04-r18-01/geometry-report.md) replayed the same 199 automatic motion questions under each rule.

| Rule | False-motion windows rejected out of 3 | Supported windows kept out of 3 | Original labels retained out of 199 |
| --- | ---: | ---: | ---: |
| Instructor baseline | 0 | 3 | 199 |
| Raise minimum displacement from 0.8 to 2.0 estimated metres | 0 | 3 | 177 |
| Raise path coherence from 0.65 to 0.90 | 3 | 2 | 128 |
| Use a 10% trimmed mean for position | 3 | 3 | 166 |

Trimming preserved all three positive controls. The three false-motion windows came from **one stationary track**. Retention across the 199 rows measures agreement with the original label. It cannot establish correctness. A separate depth perturbation changed estimated distances by a median absolute 2.519 metres across 67 pairs. No measured scale was available to tell which estimate was closer. All five caches lacked the native DA3 camera intrinsics required for a real shared-scale comparison.

The [short-view experiment](20270101-course-04-r19-01/generation.md) aligned eight sampled images with geometry in each 211-frame view under the evaluation proxy. It generated ten new distance questions, six relative-direction questions and zero motion questions. The two localizable distance pairs came from one source, below the two-source threshold for expansion.

## How the baseline reached 1,000

On the [r16–17 development set](20261231-course-04-r16-02/REPORT.md), the original, timing-only and timing-plus-risk policies yielded four, five and five supported questions per 11 matched selections. Both paired uncertainty ranges included zero. These development questions stayed separate from production.

By r18, [91 of 160 course clips](20270101-course-04-r18-01/assets.md) had entered perception at least once, including earlier development work. The [production ledger](20270101-course-04-r18-01/REPORT.md) covers the original 15 r17 positions plus 47 new r18 positions. It records 3,370 questions, including 712 under resource quarantine. The remaining [2,658 questions](20270101-course-04-r18-01/main-pool.json) cover 702 evidence units. The strict screening route left 154 questions for inspection.

The [production review](20270101-course-04-r18-01/review-report.md) expanded from 41 questions in r17 to 73 across both rounds. Strict support rose from four to ten cases. Within the previously unreviewed A-grade motion stratum, the 12 checks found three supported cases, two defects and seven unresolved cases. The targeted draws cannot estimate the pass rate of the whole pool.

For the [course budget](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/readme.md#L41-L74), r19 selected a separate weak-supervision baseline from the 2,658 rows. An [integer program](20270101-course-04-r19-01/optimizer.md) enforced overlap constraints when greedy selection of long motion windows blocked later choices. Each version froze its membership before the audit.

| Complete selection | Evidence units | Rows passing the time rule | Reason for disposition |
| --- | ---: | ---: | --- |
| [First](20270101-course-04-r19-01/first-freeze.json) | 352 | 268 | Withheld. Two positive distances rounded to zero in the training text. One motion question had no valid direction. |
| [Second](20270101-course-04-r19-01/second-freeze.json) | 342 | 270 | Withheld. Independent review confirmed three more inapplicable motion questions. |
| [Final v04](20270101-course-04-r19-01/final.json) | 331 | 275 | Private baseline handoff. Reviewers checked the revised membership, media and export. |

The [repairs](20270101-course-04-r19-01/production.md) excluded related groups and preserved original answers. After additional holds, ordinary capacity fell to 963. After [supplemental review](20270101-course-04-r19-01/supplement-result.md), the solver could fit at most 1,007 questions under the conflict rules. The minimum 37 additions were four distance, four relative-direction and 29 motion questions. They count once inside the 1,000.

## What a reader can verify

| Final task | Questions | Evidence units | Time rule passed | Gold | Silver | Automatic only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 · Distance | 366 | 157 | 101 | 0 | 0 | 366 |
| T2 · Relative direction | 99 | 54 | 19 | 0 | 0 | 99 |
| T3 · Object motion | 517 | 102 | 137 | 2 | 0 | 515 |
| T4 · Camera motion | 18 | 18 | 18 | 5 | 11 | 2 |
| **Total** | **1,000** | **331** | **275** | **7** | **11** | **982** |

An evidence unit groups questions by clip, task and visual references. T1 uses the nearest sampled frame and an unordered pair of objects. T2 keeps the frame and the three ordered roles. T4 counts one path per clip. For T3, several time windows can share a target and image pair. The time rule uses eight images sampled as a proxy for the training input. It requires an image within 0.5 seconds for T1/T2 and at least two images inside the T3 interval. T4 has no extra timing condition. Gold records strict AI support. Silver here covers only the [camera-path pilot](20270101-course-04-r19-01/pilot.md).

In the [final audit](20270101-course-04-r19-01/audit.json), the random 60 yielded 29 matching categorical answers, 14 localizable distance pairs and 17 unresolved cases. The targeted 20 were all distance questions, with nine localizable and 11 unresolved. Neither panel included T4. Thirty-two of the 80 had appeared in earlier audits. Finding both objects cannot validate their separation in metres. The panels provide no unbiased accuracy estimate for the full set.

**Reproduction.** The [r16–17 replay](20261231-course-04-r16-02/REPLAY.md), [r18 replay](20270101-course-04-r18-01/REPLAY.md) and [r19 replay](20270101-course-04-r19-01/REPLAY.md) document executable versions and checks. From the repository root, verify the public records with GNU coreutils.

```bash
for run in research/records/{20261231-course-04-r{15-01,16-01,16-02},20270101-course-04-r{18-01,19-01}}; do
  (cd "$run" && sha256sum --strict --quiet -c SHA256SUMS) || exit 1
done
```

The [independent delivery review](20270101-course-04-r19-01/review.md) used controlled material. The public checks cover the aggregate records. Private media, per-question mappings and model outputs remain outside Git. Codex compiled this retrospective from the published records at `adc32b4`. No new judgments or experiments were added.
