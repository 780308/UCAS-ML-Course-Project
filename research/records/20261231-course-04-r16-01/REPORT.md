# Course 04 r16 · Paired reference verification

**The experiment stopped before footage was opened.** The 8B checkpoint did not finish downloading in the registered window. The original 7B verifier ran on a lab RTX 4090. No real clip entered perception, generation or review. The difference between the two verifiers is unmeasured.

[Registration](protocol.md) · [Run and reproduction](REPLAY.md) · [Outcome](outcome.json) · [Real flow](flow.csv) · [Synthetic controls](controls.csv) · [Checksums](SHA256SUMS)

## Decision

Keep the original generator as the comparator. There is no paired result on which to recommend a model replacement, adopt the additive method or estimate training-set yield. The deployment blocker was transfer time. Whether the full 8B model fits the registered input on an idle 4090 remains open. There was no 8B out-of-memory event because no 8B weights were loaded for inference.

| Registered item | Scope | Actual state |
| --- | --- | --- |
| Training-side positions | 6 positions, 5 provisional related blocks | 0 staged, 6 unstarted |
| r16-M0 | Stock instructor generation | Unmeasured |
| r16-M1 | Append proposals from the original 7B verifier | Unmeasured |
| r16-M2 | Same candidate groups and policy, 8B verifier | Unmeasured |
| Verifier requests on course material | Up to 1 group per position per verifier | 0 of at most 12 |
| Independent review on course material | Anonymous union, eight images before film | 0 items, 0 minutes |
| Paired differences | M1−M0, M2−M0 and M2−M1 | All bounds unavailable |

[Flow](flow.csv) contains one row per slot, arm and task. Its 72 empty sets of measures represent unavailable outcomes. There were no emitted rows to classify as K, C, X, U or P. A true zero would require a successfully verified build. Neither an arm tie nor a zero yield follows from an unopened source. No training, evaluation, answer edits or source expansion took place.

## Checkpoint and runtime

The frozen [8B snapshot](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) requires **17,534,339,512 bytes** across four weight files. The small-file checks matched 11 Git blob IDs. The headers described 750 BF16 tensors and 8,767,123,696 parameters. All names and shapes matched a Transformers model built on the PyTorch meta device. That test allocated no model storage. It cannot validate tensor contents, generation, memory headroom or accuracy.

The transfer ended at 19:35:42 Asia/Shanghai. At shutdown the resumable mirror held an estimated **6.74 of 16.33 GiB** (41.3%). Shard 4 was the only fully verified shard. At 19:25:18 the operator independently matched its 2,716,270,024 bytes to the official SHA-256 and checked all 362 tensor entries with safetensors. Shards 1–3 remained partial. About 9.59 GiB remained to acquire.

The retained total counts complete files and the transfer client's saved blocks once. Disk allocation across the four mirror files was 6.74 GiB. Overlapping direct prefixes and supporting files are separate. The client retained its resume state. No download process was left running.

| Synthetic device check | Original 7B | Replacement 8B |
| --- | ---: | ---: |
| Native stress input tokens | 3,584 | 3,584 |
| Visual tokens in that input | 3,468 | 2,883 |
| GPU stress output tokens | 512 | Unmeasured |
| Sampled peak device usage | 18,071 MiB | Unmeasured |
| Peak PyTorch allocation | 16.26 GiB | Unmeasured |
| Peak PyTorch reservation | 17.17 GiB | Unmeasured |
| Host peak resident memory | 4.81 GiB | Unmeasured |
| Model load and transfer | 4.377 s | Unmeasured |
| Instruction and stress generation | 0.962 s and 14.153 s | Unmeasured |
| In-process wall time | 22.086 s | Unmeasured |
| Free after release | 24,076 MiB | Unmeasured |

GNU time measured 27.50 seconds for the 7B command. The surrounding shell timestamps span 27.718 seconds. Both exclude the initial idle probes. The short instruction passed the synthetic color check. The 7B stress return recorded `finish=length` by design. Its forced 512-token output checks memory use only. Each native stress input was padded separately to test the same token boundary. The matched processor cases below used identical material across both models.

## Engineering evidence

- Both native processors retained a complete synthetic group at 461 and 329 input tokens. A second group needed 4,147 and 3,379 tokens. The first backend exceeded the 3,584-token limit. Both excluded the complete group. The final rendered assembly fixture took 1,440 and 1,161 tokens. The locked interface rejected a merge with missing model replies.
- The stock projection kept all baseline rows in order before sampling. Synthetic tests exercised a recoverable instance beside a depiction, ambiguous duplicates, reversed and late rivals, attribution to the exact discovery pass, two endpoint localizations, dropped views, conflicting additions, displacement at a small global cap and coupled uncertainty on shared evidence. These controls use constructed outputs and cannot establish recognition ability.
- A fresh AI context examined a generated motion sequence under two separate read-only mounts. Its first record marked the interval uncertain given one image inside the question window. The full 61-frame sequence supported a judgment after the first response was sealed. The two receipts matched the stored returns. This was one procedural test with no course footage and no human answer.
- The private access check stopped at the missing complete 8B inventory. No access receipt was issued. The broader CPU suite passed 361 tests. The separate portable checkout passed 133 tests and skipped one optional comparison that passed locally. The results overlap.

## Conditions for a future comparison

Complete the resumable transfer outside the short experiment window, compare every shard with the pinned SHA-256 values and run the 8B synthetic 3,584 + 512 device check. Preserve the six positions until fresh source, device and both-model checks pass. Use a new time-stamped run with the same design. Process the first slot separately and verify the outer receipt before allowing any further worker. Never reassign an opportunity if a group is too large or ambiguous.

A positive result requires a positive conservative net gain, gains in at least two provisional blocks, complete paired accounting, independent scrutiny of every new binding and zero false bindings. Replacing the 7B verifier additionally requires a positive M2−M1 lower bound. Even a successful development comparison would still require a separate training-utility experiment.

## Report note

The test isolated deployment readiness from reference quality. The lab ran the original verifier at the planned stress budget and demonstrated matched input admission with both processors. The missing replacement checkpoint prevented the paired field test. The six reserved sources remain available for a new comparison. This run supports a change in scheduling, with model acquisition completed before the short GPU window. It provides no estimate of additional supported questions, no evidence for a larger verifier and no claim about formal training performance.

The run clock started at 18:51:23 on 31 December 2026. Acquisition and the closing inventory took 44 min 22 s through 19:35:45 Asia/Shanghai. The 30-minute target was missed. The operator reserved the remaining time for independent verification and delivery.
