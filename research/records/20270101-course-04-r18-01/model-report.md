# Real paired capability diagnostic

The paired configurations were [Qwen/Qwen2.5-VL-7B-Instruct at cc594898](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) and [Qwen/Qwen3-VL-8B-Instruct at 0c351dd0](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b). The former retained the [approved local installation](../20261231-course-04-r15-01/REPLAY.md) and local digest continuity. That check does not independently authenticate all files against upstream. The latter passed the [pinned offline checks](../../src/course_r16_weights.py), including the four weight shards. The comparison includes each checkpoint's own processor and chat template.

Keep the original discovery model for production. Both configurations completed their two real pilot cases and the same remaining 38 cases. The 8B configuration produced more scorable answers and more correct responses. It also introduced new serious instance errors under both scoring rules, failing the predeclared safety condition for pipeline substitution.

The [protocol](model-protocol.md) and [sensitivity rule](model-sensitivity.md) define the two columns of this [aggregate](model-aggregate.json). Each capability has eight separate development cases. Two independent readers agreed on 38 references before the outputs were revealed. The category and cross-time tests each lost one case. Their disagreements remain unevaluable. The rows for combined binding and the wall-art subset overlap the five task rows.

| Capability | Evaluable | Strict 7B | Strict 8B | Outer fence removed 7B | Outer fence removed 8B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Category | 7 | 0 | 6 | 4 | 7 |
| Physical object vs depiction | 8 | 4 | 8 | 5 | 8 |
| Within-frame instance | 8 | 5 | 6 | 5 | 6 |
| Cross-frame identity | 7 | 0 | 3 | 2 | 3 |
| Unique appearance | 8 | 0 | 1 | 2 | 1 |
| All | 38 | 9 | 24 | 18 | 25 |
| Binding combined | 15 | 5 | 9 | 7 | 9 |
| Historical wall-art subset | 4 | 4 | 4 | 4 | 4 |

Strict accuracy was 23.7% and 63.2%. There were 15 wins for 8B, zero losses and 23 ties. Fourteen wins occurred on invalid 7B output. Invalid returns were 27/40 and 1/40, explicit abstentions 0/40 and 5/40, and false claims 4/13 and 8/32 of determinate claims. The latter include appearance errors. Serious errors totaled 4 and 5. Three arose only on the 8B side and one picked a different wrong instance. Gains were positive in all six sources, ranging from one to six. The descriptive exact paired sign probability was 0.000061.

After seeing the high formatting failure rate, we registered the secondary parser and rescored the same immutable outputs without inference. Removing one outer Markdown fence gave 47.4% and 65.8%, 9 wins, 2 losses and 27 ties. Invalid responses were 1/40 and 0/40, abstentions 1/40 and 5/40, and false claims 19/37 and 8/33. Serious errors fell from 10 to 5 overall, with one 8B-only error and one different wrong instance. Source net changes sorted ascending were −1, 1, 1, 1, 2 and 3. Deleting any one source leaves a gain of 4–8. The descriptive paired sign probability was 0.0654. The 30 determinate closed cases went from 9 vs 23 to 16 vs 24. A fresh blind appearance grader reproduced the previous eight 8B judgments. Two newly parsed 7B descriptions established uniqueness. This sensitivity analysis cannot replace the primary endpoint. Evidence is clustered, and a large pairing gain cannot establish out-of-source performance.

Both local native pipelines used BF16, SDPA, greedy decoding, identical image files, user messages, no explicit system message and the same token budgets. Device measurements for the 7B and 8B configurations were 17,089 and 17,845 MiB peak board usage, 16,068 and 16,968 MiB allocated. In-script time summed to 40.807 and 39.299 seconds across pilot and remainder, with 51.827 and 50.049 seconds from startup to exit. Median generation times were 0.592 and 0.526 seconds per case. These are separate boards and short requests.

The native 7B template inserts its default assistant context, while 8B omits it. Visual tokens spanned 417–810 and 342–672 respectively. Both models saw identical renderings, including crops rescaled to at most 480 pixels on the longer side and at most 3x magnification, a departure from native-size cropping. These are configuration comparisons. Model capacity alone cannot explain differences. Reference notes were narrative, without systematic frame numbers or three-way status per attribute. The references are AI judgments on anonymized development images. Independent review recalculated the raw responses, blind presentation mapping, per-case scores, costs, critical errors and aggregate arithmetic. Access logs support the lock sequence but cannot rule out access outside the viewer. Review did not independently establish physical ground truth.
