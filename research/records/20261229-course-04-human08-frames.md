# One-reader motion review, first issue

**Course 04 · 20261229-course-04-human08-01 · frames r01 · 29 December 2026 · Asia/Shanghai**

**Status at PC verification.** One new eight-image questionnaire reached the intended reader's local private directory. Nine questions, no returns yet. The alternate-order full films remain encrypted on the lab host. No responses, judgments, changes or accuracy results were inferred. This development study contributes no training rows.

## Decision before selection

The sole reader completed the fictional calibration, reported no known additional contact in the private self-check and authorized the first issue. Personal history is self-reported. The prior r08 design was frozen before selection. A separate registration at 18:13:46 preserved the original method, recorded the new decision and bound the current controls and dependency digests. Earlier registrations retain their original scope. Only existing exclusions and documented links apply. Similarity or independence of all possible scenes cannot be established from this screen.

We ask how this reader's answers change when full films follow eight fixed images. Require at least one low-coverage question with sufficient evidence for the same unique direction twice before recommending broader inspection. Keep every selected question, explicit missing media and uncertainty. The order is fixed. Practice and recall can affect agreement.

## Data and selection

The lab used local uncommitted research sources on `research/viewer-answer-correction` at `ce61b5a`. PC notes remain on `pc/venice-01-review` at `35a647a`. The PC checked the public instructor main at `6d4537e` and personal research branch at `ce61b5a`. The lab upstream network query timed out. Its pinned instructor evaluation blob and both spatial pipeline tree IDs matched. Only the approved 02A extension at original positions 6–20 entered the population. No fresh footage, perception, label changes, Istanbul, held-out data, model, training, validation, GPU allocation or publication.

The instructor function was replayed on all 15 inputs through the processor call. Every input had 450 zero-origin frames at 15 Hz. All 6,750 presentation times and 120 resized 684 × 384 RGB images matched. The indices were 0, 64, 128, 192, 256, 320, 384 and 449 for all questions on a clip. No substitutions. The fresh pool contained 500 T3 windows in 30 connected same-clip, same-track closed-interval groups. The B and scene exclusions overlapped and removed five clips, 378 questions and 11 groups. No additional removal applied. No previous roster, old judgment or initial label informed selection.

| Images inside question | Original | Eligible | Eligible groups | Selected | Earlier and later images |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 46 | 13 | 10 | 3 | 3 |
| 1 | 328 | 100 | 19 | 3 | 3 |
| 2 or more | 126 | 9 | 3 | 3 | 1 |

Eligible groups overlap across rows. There were 122 eligible questions from 19 groups on 10 clips. The fresh solution filled all nine places on nine clips and nine groups. Independent graph reconstruction and enumeration of 40 allocations and 897,264 lists confirmed the optimum and exact tie-break. The new aggregate CSV has SHA-256 `[digest retained locally]`. It matched the preview aggregate byte for byte. Only after freezing the new selection were the nine English user prompts projected and checked. Independent 128-bit shuffle seeds, disjoint aliases, code version, source hashes, membership, private mapping and registered assignment remain on the lab host.

## Reproduction and checks

Working from the lab repository with `spatial-course`, Python 3.12.16, PyAV 16.0.1, Pillow 11.3.0 and NumPy 1.26.4. Dependency check passed. System Python handled authenticated storage. The lab had about 1.2 TiB available on the private volume. Quota tooling was unavailable. No weights or tensor processing were needed. The human clock wrapper uses the pinned module's `roster`, `final_attempt` and `clip` for each input and saves a new private receipt. Its original CLI only accepts preview run names. The exact wrapper is retained privately. The following commands document the sequence with private locations and pins represented by shell variables. The edition is single-use. Do not issue again.

```bash
umask 077
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export PYTHONPATH="$PWD/research/src:$PWD/spatial_pipeline/src:$PWD/research/tests"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR="$R/tmp"
# Run the archived clock wrapper with R and P for the new issue and 02A.
python -B research/src/course_human08_inventory.py
python -B research/tests/r08_recount.py --inventory "$R/private/inventory" --receipt-pin "$INVENTORY_PIN"
python -B -m pytest -q -p no:cacheprovider --basetemp "$R/tmp/review-tests" research/tests/test_human08_gate.py research/tests/test_course_r08_*.py
ruff check --no-cache research/src/course_human08_*.py research/tests/test_human08_gate.py
python -B "$R/private/work/course_human08_packages.py" check
python -B research/src/course_human08_packages.py seal
python -B research/src/course_human08_packages.py verify --registry-pin "$REGISTRY_PIN"
python -B research/src/course_human08_packages.py frames --registry-pin "$REGISTRY_PIN"
```

| Stage | Seconds | Peak KiB | Result |
| --- | ---: | ---: | --- |
| Clock and RGB replay | 52.06 | 181720 | All 15 inputs matched |
| Structural freeze and verification | 1.67 | 74856 | Checked 500 rows |
| Independent recount | 0.51 | 18432 | Same optimum |
| In-memory check | 5.93 | 740388 | Both forms isolated |
| Final targeted tests | 2.75 | 124456 | 104 passed, lint clean |
| Seal | 9.04 | 1128228 | Two separate authenticated archives |
| Fresh reconstruction | 6.32 | 739260 | Registry, archive and ciphertext digests matched |
| First issue | 7.25 | 740436 | Only eight-image archive released |

The first inventory invocation stopped at the CPU-only environment check before any selection. The transfer shell lacked an explicit empty CUDA visibility variable. It was set on retry. Lint fixes normalized imports, timestamp parsing and one test literal. The browser fixture remained byte-identical. The lab run directory occupied 245,856,912 apparent bytes immediately after issue at 18:21:27, including the 27,740,651-byte first archive. No second issue occurred. A concurrent status query timed out and succeeded on retry. The original private transfer succeeded.

The PC verified the issued archive digest, registration and event receipt references, exact formal renderer, all public clocks, three questions per layer, positive member allowlist, image type, size and metadata and re-read every extracted byte by 18:23:03. The reader directory has just one HTML file and 72 PNGs. The second archive was reconstructed and its storage checked without opening the sealed film for delivery. No B, r07 or r08 preview was opened or promoted.

## Review and next transaction

The project architect checked the issue design. Codex developed the dedicated human form, gate and issuance module. An independent practice tutor tested Chrome 159 offline on the four registered fictional cases. Seven groups of checks covered blank defaults, citation changes, abstention without evidence, malformed drafts, close and resume, case-sensitive code, lock and fresh-profile readback with identical re-exported bytes. No page errors, failed requests or attempted external requests were recorded in that test. Python also verified the Chrome export. An independent core reviewer checked the source, timing windows and synthetic workflow and identified no first-issue blocker. No agent viewed or answered the real questions. Compatibility with other browsers is unverified.

Retain both the raw bytes and independent receipt chain. On return check the assigned code exactly, outside exposure, time, registration, digest, all nine rows and citation paths. Preserve the original on any discrepancy and pause. Only a clean verified first return permits a separately controlled film round. The first-issue command has no film delivery operation. Both originals must be checked again before pairing. A code and digest cannot prove a person's identity. No single-reader result can establish physical correctness.

*Public snapshot. Full local fingerprints and private paths are omitted.*
