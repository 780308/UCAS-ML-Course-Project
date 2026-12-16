# A/B/C preparation and CPU rehearsal

**20261216-answer-correction-prep-01 / r01** · 16 December 2026 · Asia/Shanghai · lab CPU · follow-up to [PC M12 and the locked development audit](20261215-viewer-audit-01-r02.md#pc-m12-report-note).

## Scope and decision

The development audit stopped at its first route under the [original rule](20261215-viewer-audit-01.md#pc-m12-report-note--r01). The new study asks whether changing only answers affects held-out accuracy after matched fine-tuning. This stage checks the [proposed protocol](../ANSWER_CORRECTION.md), software contracts and arithmetic. No new blind review, real source acquisition, model inference, training, Gemini session or private transfer occurred. No real training examples or held-out sources were assigned.

The instructor's public main remained at `ec26c02abfe30bec18208610210369c81e43fae5` on 16 December. The local pipeline and Gemini trees matched, respectively `53ccd4628c73463012c990ac17b09b05dceb9a72` and `76812d7825b22776813f2f804086cdf0094d0085`. The [release notice](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/ec26c02abfe30bec18208610210369c81e43fae5/readme.md#L67-L75) leaves formal model, training budgets and evaluation unresolved. The [configuration](../configs/answer_correction.json) records these gaps and separates project evidence from instructor requirements.

Run checkout and publication parent were `948d30bc1716b2b7336d081efe3d1d7d4b73b714`. The uncommitted additions were the preparation code, configuration and tests below. The new branch `research/viewer-answer-correction` isolates a training-effect comparison and its data contracts from the earlier perception and feasibility work on `research/venice-4090-pilot`. No upstream files changed.

## What the rehearsal checks

The acceptance targets were an exact answer-only difference, common exclusions, intact exported media and the expected net count on fabricated predictions. Eight generated two-frame H.264 clips supplied independent file identities for software checks. These are toy inputs with no real-route evidence. Four mock training decisions covered one retained, one changed, one excluded and one unresolved item. Both packages contained exactly the same two eligible rows and differed in one assistant answer. Each passed the instructor preflight and a separate full decode and hash check. No A training package was created.

The [synthetic arithmetic table](20261216-answer-correction-prep-01.csv) uses four fabricated holdout predictions per arm. Two improvements, one regression, one joint miss and no joint success give 100 × (2 − 1) / 4 = +25 percentage points by construction. A and B each had one invalid output counted as wrong. This fixture checks signed paired arithmetic only. There is **no measured model accuracy or training effect**. The table's overall and route rows refer to the same four questions.

## Reproduction and measurements

The final validation ran from 14:12:55 to 14:13:07 on the lab host. Python 3.12.16, PyAV 16.0.1, pytest 8.4.2 and the editable course package were used in the [existing environment](../env/20261212-spatial-course.txt). Dependency checks passed. The GPU was hidden. No CUDA allocation, training checkpoint, effective course sample limit or formal seed was used. The rehearsal's one mock step, seed field and simulated trace exercise equality checks only.

From the project root, use a private scratch directory. The commands below reproduce the checks. The two outputs must agree within the same environment. Codec and library versions can affect encoded bytes on other systems.

```bash
conda activate spatial-course
umask 077
export CUDA_VISIBLE_DEVICES=''
export TMPDIR="$(mktemp -d)"
python -B -m pip check
python -B -m pytest -p no:cacheprovider -q research/tests
python -B -m pytest -p no:cacheprovider -q gemini_demo/tests/test_package.py
(cd spatial_pipeline && python -B -m pytest -p no:cacheprovider -q tests/test_course.py tests/test_spatial_qa.py)
python -B research/src/answer_correction.py status
/usr/bin/time -f '%e %M %x' python -B research/src/answer_correction.py rehearse > "$TMPDIR/final1.json"
python -B research/src/answer_correction.py rehearse > "$TMPDIR/final2.json"
cmp "$TMPDIR/final1.json" "$TMPDIR/final2.json"
sha256sum "$TMPDIR/final1.json"
sha256sum research/configs/answer_correction.json research/src/{answer_correction,correction_contract,paired_score}.py research/tests/{test_correction_contract,test_paired_score}.py | sha256sum
```

| Evidence | Result |
| --- | --- |
| [Contract tests](../tests/test_correction_contract.py) and [paired tests](../tests/test_paired_score.py) | 122 passed in 1.61 s |
| Course and spatial QA regression tests | 31 passed in 1.37 s |
| Gemini package tests | 2 passed in 0.05 s |
| First final rehearsal | Exit 0, 0.72 s wall time, 54,148 KiB peak RSS from the process timer |
| Repeat | Two identical 2,419-byte stdout reports. CLI fixture directories removed on exit. Peak disk usage unmeasured. |
| Ordered input SHA-256 | `f8ed4ed5499a89306bacb97a8b6d5b78ed21bee12668246ca26212d849b5c493` |
| Stdout SHA-256 | `5413f43f7d0883f29ec916ddd8f5b56b6d856113bb2b01895e8f4404e39bc73c` |
| Six-file checksum list SHA-256 | `d03cdc1e2c3d3c434a57aa6a63f9cd1c9579700e278aa319749c8e289e48a14e` |

## Review and limitations

Codex integrated the design, code, test evidence and reporting. GPT-6.3-Astra advised on the design. GPT-6.2-Sol traced the course contracts and implemented the paired scorer and its tests in separate assignments. An independent GPT-6.3-Astra reviewer identified a missing supervision check, route spelling and development identity gaps, and duplicate questions under different IDs. A second check found that changing only hidden time metadata could still evade deduplication. The revised tests reject these cases, including C consuming B's cached labels. The common prompt now explicitly requests one uppercase letter. The reviewer independently reproduced the fixture arithmetic and the output digest in memory.

The checks rely on supplied identity and trace data. No actual trainer produced these traces. No receipt authenticity, reviewer independence, semantic coverage on the real loader, route independence or model outcome is established here. Keep the CLI restricted to generated inputs. Pending steps include real source approval, provenance and visual duplicate review, frozen adjudications, actual input rendering, independent holdout references and review of execution traces under the announced settings.

## Report note

**Training setup and evaluation plan.** We prepared a paired comparison of an unmodified base model, a model trained on initial answers and a model trained on adjudicated answers. A CPU rehearsal verified that training packages could share ordered video and question inputs while differing only in selected answers. We tested paired accuracy accounting with synthetic predictions. Formal training and evaluation remain pending.

**Decision for the next report update.** Preserve the original proposal and keep all pilot sources separate. Once the course releases the formal settings, check whether the budget supports two matched fits and three evaluations. Check the real loader before freezing the two variants. If no eligible answer changes remain, the correction effect cannot be estimated. Report a common fine-tune versus baseline only if the approved scope permits it.
