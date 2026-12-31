# Course 04 r15 C · Training-input probe

## Outcome

The lab verified the synthetic fixture and ran the instructor's unchanged `prepare_video` function twice per attempt with the locally installed Transformers Qwen2-VL video processor class and its default settings. The formal training-loader gate remains **pending**. The authorized CPU environment lacks LLaMA-Factory and `datasets`, no matching local Docker image was listed, and no Gemini processor mount was visible. The latest `formal` preflight exited 1 at the missing LLaMA-Factory check and created no run directory. No course instance was started.

| Locally measured boundary | Result |
| --- | --- |
| Fixture | 450 uniquely marked 1280 × 720 H.264 frames at 15 Hz, 30 s stream duration |
| Presentation clock | Time base 1/15360. First and last PTS 0 and 459776. All 450 frame IDs and relative timestamps matched decode order within 1 µs |
| Instructor processor input | Frames 0, 64, 128, 192, 256, 320, 384 and 449 in order. All 8 RGB hashes matched an independent PyAV/Pillow calculation at 684 × 384 |
| Local Qwen processor output | Grid `[4, 28, 48]`, two-frame temporal patches, tensor `[5376, 1176]`, FP32 SHA-256 `9966fb18e71f0d0d502d7d3b320d8779f7466eb3e20c3692401edfee5ba9beae` |
| Instructor `prepare_video` return | 7.5 seconds per temporal grid and BF16 SHA-256 `cda333ce3960af3327a9316c2d10886e92a73b4301e4fc17b9cdc486769fab66`. Both calls returned identical tensors and boundary receipts |

The evaluator source was read from the authenticated course kit. The probe compiles the original `prepare_video` function directly from pinned `eval.py` and supplies the dependencies that function uses. This makes the CPU check possible without PEFT or model loading. The outer processor adapter carries the actual stock video processor used for the check. The course checkpoint's mounted configuration and train-side processor remain unmeasured. The course's published code enables no processor resampling on the eval path and computes elapsed time per grid from clip duration and temporal patch size. [Instructor evaluator at `6d4537e`](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/eval/eval.py#L28-L66).

## Reproduction and provenance

Run on 31 December 2026 under the [frozen r15 registration](protocol.md), CPU only, with `umask 077` and fresh private output directories. The candidate sources were pinned before execution in `freeze-01.sha256`, `freeze-02.sha256` and `freeze-03.sha256`. Revision 03 was frozen at 16:55:10 Asia/Shanghai. The final probe SHA-256 is `7f8061572c38eb4410623d77ce2ba46355f33a94b7e7ccebf3af54213555cce5`. The final test source SHA-256 is `bd704f1046c262e4a8f4248edf8b1931afb16333e11c28b28da97b33f4cff6fb`. The registered protocol hash is `21ce170e0a3f1b299ebb4ad9714b043f6927903768cd9b3d2176cd412c77ad0e`. The first revision remains in the private freeze and log history. The revision 02 source, tests and note are preserved verbatim in `source-revision-02` in the private loader scratch tree.

Independent review found that revision 02 could require dataset-side pixels even when native preprocessing expands video tokens from stream metadata. It could also accept a one-token visual span, an output with four temporal frame slots, or a missing comparison row. Revision 03 checks the three expected dataset rows, three single-row batches and three comparison receipts in order in every attempt. For a dataset metadata-only stage, require the actual stream header, the native video-token grid and agreement with the actual collator grid and feature token span. Dataset paths with observed pixel processing and all collator paths require runtime RGB and temporal slot evidence. Compute the visual placeholder count as `T × H × W / merge_size²` and require one contiguous attended span. For example, `[4, 28, 48]` and merge size 2 require 1,344 video tokens. For each fixture row, only a complete answer followed by a single Qwen turn-end token and optional newline may be supervised. The summary clears a row only with all critical collator boundaries observed and matched. The source reader verified the metadata path at public LLaMA-Factory revision `193bad5132223572365b02d89ebe49af98fcde89`. The installed Gemini behavior still requires measurement. [Native metadata helpers](https://github.com/hiyouga/LLaMA-Factory/blob/193bad5132223572365b02d89ebe49af98fcde89/src/llamafactory/data/mm_plugin.py#L2485-L2518) · [Native SFT video-token expansion](https://github.com/hiyouga/LLaMA-Factory/blob/193bad5132223572365b02d89ebe49af98fcde89/src/llamafactory/data/mm_plugin.py#L2554-L2602).

The teacher README, `train/train.sh`, `train/train.yaml`, `eval/eval.py` and `eval/score.py` matched `git show 6d4537e:<path>` in the kit. The probe independently pins YAML SHA-256 `1735d13931a688f82a432c6ad82799bf11cd5cf93af8c7279a579946383b4404` and evaluator SHA-256 `7e30b1959f36321c1b3c16411d9ca6ae0c7897437285554ecc9d551bbb536e10`.

The local interpreter was Python 3.12.16, with Torch 2.7.1+cu126, Torchvision 0.22.1+cu126, Transformers 4.57.6, Pillow 11.3.0, NumPy 1.26.4, PyAV 16.0.1 and libavcodec 62.11.100. PyTorch reported zero visible GPU devices. The revision 03 resource recheck showed 410 GiB of available RAM and 739 GiB free on the authorized output volume. No dependencies were installed. The generated video was 272 KiB and used deterministic frame markers. Its SHA-256 was `02fbe0dfc8492996a4f72f8a5634d1486dd14e6d71aa39f42c410a7b28274faa` in all three attempts. The course seed and data seed for a future SFT probe are both 42. The 17.87 s, 18.09 s and 18.54 s local fixture checks produced identical clock and teacher evaluation receipts. The revision 03 suite passed 12 tests in 1.84 s. It used constructed summary receipts to verify the gate, including the three prior failure cases, a metadata grid mismatch and missing collator pixels. The local Transformers release emitted a deprecation warning for the `TRANSFORMERS_CACHE` environment variable, which is also set for compatibility with older images.

The private loader scratch tree contains fixture hashes, full 450-entry RGB and clock receipts, separate evaluation receipts, logs and the failed preflight. To reproduce locally, set `SCRATCH` to a new or approved private scratch directory and `TEACHER_KIT` to the verified local instructor tree.

```bash
umask 077
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
PY="$HOME/miniconda3/envs/spatial-course/bin/python"
PYTHONPATH="$PWD/research/src" "$PY" -m pytest -q -p no:cacheprovider \
  --basetemp "$SCRATCH/pytest" research/tests/test_course_r15_loader.py
"$PY" research/src/course_r15_loader.py self-test --out "$SCRATCH/self-test" \
  --eval "$TEACHER_KIT/eval/eval.py"
```

## First course instance, before training

Use [the probe](../../src/course_r15_loader.py) inside the already authorized course image with the genuine local mount for Qwen2.5-VL-3B-Instruct. Provide the recorded image tag and append its immutable identity if available. Set `MODEL_DIR` to the folder containing the mounted model's `config.json`. Use a fresh `SCRATCH` output parent. The probe creates the only dataset it uses.

```bash
umask 077
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python course_r15_loader.py formal \
  --out "$SCRATCH/formal-loader" --eval "$TEACHER_KIT/eval/eval.py" \
  --config "$TEACHER_KIT/train/train.yaml" --model-dir "$MODEL_DIR" \
  --image-id 'ml-course-llamafactory:20261104194308'
```

The probe uses the installed argument parser, `load_tokenizer`, `get_template_and_fix_tokenizer`, `get_dataset` with `stage="sft"`, the native SFT example encoder and `SFTDataCollatorWith4DAttentionMask`. It keeps the teacher cutoff, native video sampling settings, per-device batch size, configured preprocessing and collator workers, prompt masking and seeds. The parser uses `use_cpu: true` and `bf16: false` for CPU validation. Collation uses the course's BF16 compute dtype and SFT padding multiple of eight. The fixture uses sequential batches, with an additional mixed-length batch for checking padding. It has two different short prompts on the same video and one long prompt with a tail sentinel to establish truncation. [Instructor training YAML](https://github.com/mingrui-wu/UCAS-ML-Course-Project/blob/6d4537e3f816eb92e941a938a8d62a515fa4deb1/train/train.yaml#L1-L48).

Four subprocesses use fresh offline caches, two with observations and two with bare training-input calls. The probe records per-worker decode and preprocessing traces, processor inputs and outputs, collated tensor values as receipts, attention and ignored label positions, and native grid and time metadata. It compares the tensor before and after BF16 alignment with the instructor evaluation path using the same mounted processor files. The summary checks repeatability, identifies the first open collator boundary and exits 2 when a comparison diverges or required evidence is missing. A runtime error preserves the affected attempt's log and leaves the gate open. The exact CLI and installed source interfaces require a real course-image run.

This model-free scope leaves RoPE and model-conditioned position IDs, Trainer batch preparation, the final authorized inventory and exact checkpoint weight identity open. The useful scope of a successful future run is the fixture and the observed runtime through the collator. The probe performs no forward, loss, optimization, remote access, dataset transfer or course-data access.
