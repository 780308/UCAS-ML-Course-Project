# Course 04 r15 B supply and allocation

On 31 December 2026, the registered CPU inventory verified 160 course archive members and found 73 related candidates across five provisional city blocks. It froze six method inputs across all five blocks, then five disjoint pilot inputs, one per block. The other 62 candidates remain unallocated. The method inputs are reserved for a separate decision. The pilot reservation is conditional on C acceptance. [Protocol](protocol.md) · [Aggregate ledger](supply.json)

## Integrity and source boundaries

- The private handoff receipt and the r11 source registration agreed on the archive and inventory digests. This run streamed 3,148,983,283 ZIP bytes and all 160 member streams, matched the member names, sizes and SHA-256 values, and checked ten other kit files. Media access was limited to integrity checks.
- Replayed the original `random.Random(42)` shuffle over sorted members and sorted blocks, interleaved the lists, and verified the frozen first 20 against 02A. Reserved all five registered r11 positions regardless of completion. The authenticated screen covers all 12,720 archive pairs and 320 comparisons to two available development originals, with two additional comparisons for a separate control. Pair-level flags reconciled with the geometric match indexes. Their graph reproduced 121 historical screen components including the two earlier originals and the isolated control. The graph treats the isolated scene hits conservatively. The original screen could miss changes in viewpoint or time. [Initial screen and limits](../20261228-course-01.md#leakage-and-scene-review) · [Current source rule](protocol.md)
- Forty clips have historical image-alignment estimates of the parent and interval and remain excluded with their earlier development originals. Twenty from another reserved block lack an available comparison original. Twenty prior inputs and all five r11 positions stay protected. Two further clips have isolated screen flags, one within the archive and one against a prior original. One additional archive-side flag falls inside the protected first 20 and is counted there. The declared six known development digests intersected zero archive members. The Istanbul name check found zero matches. The weak historical hit remains excluded under conservative screening. [Source decisions](supply.json)
- Exposure clearance is scoped to the authenticated project prefixes. They cover the older 20 and all five r11 positions. Archival intake similarity screening covered all 160. Missing all-project or outside exposure attestations limit claims about first contact. Official WTours Istanbul, Val100, private test and other reserved routes remain excluded by policy. Missing route and fingerprint evidence leaves overlap beyond the existing controls unresolved. [Historical source screen](../20261228-course-01.md#leakage-and-scene-review) · [Course validation rules](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/readme.md#L78-L95)
- The pinned teacher instructions allow use of the course archive for the project. Redistribution and per-clip parent license terms remain unverified. Parent, route and absolute source interval remain unverified for every allocated clip. [Course training permissions](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/readme.md#L41-L66) · [Previous source attribution](../20261212-venice-01.md#setup)

## Allocation and interpretation

The authenticated record yielded zero proven independent groups, so the schedule used the registered related training-side fallback. It continued the seeded order across the five blocks after accounting for historical contact and reservations. The earliest six eligible clips covered all five blocks. The pilot starts after the final method position and takes the first eligible clip encountered per available block. Allocation used source identities and exclusions only. The private output contains the full ledger, digests and ordering. The public table reports anonymous group counts.

Different file hashes establish byte-level distinction. Route overlap can survive re-encoding and can carry scene cues across clips. Whole related blocks stay on the training side to avoid using those cues as evidence of generalization. The 73 candidates describe local supply under the owner's related-use policy. The formal release is zero, the eligible formal clip count is unknown, and the freeze measures no QA yield or training effect.

## Reproduction

The following command requires the private source registry and controlled adapters. The aggregate [inventory](supply.json) and [pilot ledger](pilot.csv) support public accounting checks.

Python 3.12.16 in `spatial-course` ran with explicit CPU-only visibility and private permissions. The checkout HEAD was `ce61b5a482673605a683f1fd1a427b0791c1d993` and the new adapter was recorded separately in the private source receipt before launch. The source receipt was timestamped at 15:26:34 and the inventory closed at 15:26:41, Asia/Shanghai. CPU verification exited 0 in 6.90 s with 30,720 KiB peak RSS. A fresh invocation ended at 15:28:00 and reproduced both output files byte for byte. No GPU was allocated or used.

```bash
umask 077
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/research/src"
python -B research/src/course_r15_supply.py \
  --runs "$RUNS" --kit "$KIT" \
  --protected "$PWD/research/configs/answer_correction.json" \
  --source-lock "$SUPPLY_SOURCE_LOCK" \
  --output "$FRESH_PRIVATE_SELECTION" --public "$FRESH_AGGREGATE"
python -m pytest -q -p no:cacheprovider --basetemp "$FRESH_PRIVATE_TEST_DIR" \
  research/tests/test_course_r15_supply.py research/tests/test_course_r13_supply.py
```

The combined suite passed 12 tests in 0.50 s. The first pass exposed one incorrect expected synthetic shuffle position. Correcting the fixture yielded the reported result without changing the frozen adapter. Tests cover archive identity and membership, seeded order, exact exclusion precedence, connected components, duplicate rejection, group spread and chronological method and pilot disjointness. Earlier r13 census tests cover receipt alteration and pair completeness. The primary assigned implementation and execution to the supply practice tutor. Independent review reproduced the allocation. A separate release gate subsequently blocked all pilot inputs after the V01 control failed.
