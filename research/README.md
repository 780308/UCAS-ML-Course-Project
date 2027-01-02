# Evidence-based construction of spatial QA training data

[**Results in context**](records/20270102-course-04-findings.md) · Why we kept the 7B annotator, what changed the motion labels and how two failed audits shaped the 1,000-question baseline.

[Course 04 r19](records/20270101-course-04-r19-01/REPORT.md) · [r18 results](records/20270101-course-04-r18-01/REPORT.md) · [Earlier public snapshots](records/COURSE_HISTORY.md) · [r15 method handoff](records/20261231-course-04-r15-01/next.md)

[Course 04 r16 and r17](records/20261231-course-04-r16-02/REPORT.md) · [Registered comparison](records/20261231-course-04-r16-02/protocol.md) · [Reproduction](records/20261231-course-04-r16-02/REPLAY.md) · [Aggregate checker](src/course_r17_arithmetic.py)

The [evidence-based data construction plan](DATA_CONSTRUCTION.md) records the approved 30 December 2026 change of direction, the generation and selection comparisons and the conditions for an answer-only experiment. The earlier study below remains part of the development history.

Follow the [delivery gate](../AGENTS.md#start-here) before launching new research. The [r15 method and engineering run](records/20261231-course-04-r15-01/REPORT.md) prepared the paired comparison. Preserve one complete formal training and evaluation cycle.

Use the [validation and feedback plan](DATA_CONSTRUCTION.md#validation-and-feedback) to distinguish development audits, the E0/E1 course comparison, a conditional E2 data comparison and an optional exploratory E3. Record prior exposure and the decision rule in the [run template](records/RUN_TEMPLATE.md#model-comparisons-and-feedback). Carry the paired evidence and limitations into the [report note](records/REPORT_NOTE_TEMPLATE.md).

# Viewer-relative answer correction

The [A/B/C preparation protocol](ANSWER_CORRECTION.md) follows the [closed human audit](records/20261215-viewer-audit-01-r02.md). The [CPU rehearsal](records/20261216-answer-correction-prep-01.md) exercises matching, export checks and paired scoring on synthetic data. Formal training remains pending. This work lives on `research/viewer-answer-correction`.

## Earlier single-GPU spatial Video-QA pilot

On 12 December 2026, two disjoint 30-second windows from the same Venice video were processed separately on one RTX 4090 with the instructor settings. The second window produced 57 distance and direction questions. All 18 direction questions reuse the same three tracks. A stationary dome generated 35 apparent motion labels. **Both exports remain diagnostic.** No human review, fine-tuning or held-out evaluation has been completed for these rows.

| Run and source interval | T1 distance | T2 direction | T3 object motion | T4 ego-motion | Exported | Stage data |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Venice 01](records/20261212-venice-01.md) · 60–90 s | 0 | 0 | 1 | 1 | 2 | [CSV](records/20261212-venice-01-stages.csv) |
| [Venice 02](records/20261212-venice-02.md) · 0–30 s | 39 | 18 | 83 | 0 | 140 | [CSV](records/20261212-venice-02-stages.csv) |

The [Venice 01 replay](records/2026-12-12-venice-01-replay-r01.md) found no frame with three usable references. The [frame comparison](records/20261212-venice-02-timeline.svg) and [figure data](records/20261212-venice-02-timeline.csv) show how reference coverage changed. T2 uses a hypothetical viewpoint. The proposal studies answer corrections for viewer-relative position questions.

[Environment inventory](env/20261212-spatial-course.txt) · [Project status](../PROJECT_STATUS.md) · [Experiment publication procedure](../AGENTS.md#publish-experiment-results)

## What changed

The pilot branch added a project workspace and a profiler around the [instructor baseline at ec26c02](https://github.com/mingrui-wu/UCAS-ML-Course-Project/commit/ec26c02abfe30bec18208610210369c81e43fae5). The source trees in [spatial_pipeline](../spatial_pipeline/README.md) and [gemini_demo](../gemini_demo/README.md) are unchanged. The commands below switch to the historical pilot branch. Stay on the current branch for A/B/C preparation.

```bash
git fetch origin research/venice-4090-pilot
git switch research/venice-4090-pilot
git diff --stat ec26c02abfe30bec18208610210369c81e43fae5 HEAD
git diff --exit-code ec26c02abfe30bec18208610210369c81e43fae5 HEAD -- spatial_pipeline gemini_demo
```

| File | Purpose |
| --- | --- |
| [Project instructions](../AGENTS.md) and [Codex settings](../.codex/config.toml) | Set the research scope, resource rules, review process and project defaults. |
| [Four agent roles](../.codex/agents/) | Separate research design, source investigation, implementation and independent review. The pipeline also runs without Codex. |
| [Profiler](src/profile_course.py) | Invoke the original course entry point and record elapsed time, PyTorch peaks and output growth as JSON Lines. |
| [Workspace check](records/2026-12-12-workspace.md) | Preserve the initial host inventory and the role verification results before environment setup. |
| [Run template](records/RUN_TEMPLATE.md) | Record provenance, failures, timing, quality checks and AI assistance for future runs. |
| [Ignore rules](../.gitignore) | Exclude local settings, new media, checkpoints and generated work areas. Review staged files before sharing. |

Generated inputs, model files, raw logs, private manifests and the pilot training package stay on the lab host. The historical run record mentions private helpers used there. The steps below use the files in this branch and the public course entry points.

## Venice 01 resource measurements

| Stage | Seconds | Peak whole-device GiB | Net output MiB |
| --- | ---: | ---: | ---: |
| Sample RGB frames | 32.03 | 0.02 | 148.82 |
| Discover objects with Qwen2.5-VL | 16.50 | 17.24 | 0.00 |
| Track instances with SAM 3.1 | 177.12 | 19.08 | 0.84 |
| Estimate depth with MoGe-2 | 11.37 | 8.60 | 237.42 |
| Estimate poses with Depth Anything 3 | 18.99 | 18.26 | 237.42 |
| Generate QA and stage video | 14.48 | 18.26 | 54.00 |
| **Complete course call** | **273.00** | **19.08** | **732.68** |

The separate 30-second cut and full decode took 61.47 seconds. The profiled process ran for 275.41 seconds including startup and shutdown, with peak host RSS of 16.11 GiB. The table highlights the largest stages. Parent intervals in the CSV include their children, so adding every row double counts work.

The profiler synchronizes CUDA at stage boundaries and captures allocator peaks before SAM resets its own counters. In the CSV, `allocated_mib` measures live tensor memory and `reserved_mib` includes the PyTorch caching allocator. The independent 250 ms `nvidia-smi` samples in `card_peak_mib` include other device memory and can miss short spikes. Retained memory explains the high reading during QA. A blank device peak means the interval had no sample. Disk deltas measure net allocated file blocks under the course output directory. Downloads, caches and removed temporary files fall outside that measure.

### Why two questions survived

The 29.996633 s clip yielded 150 tracking frames, 30 geometry frames, 13 tracks and only three usable object references. The default limit of 100 questions per task did not constrain selection.

| Task | Selected | Interpretation |
| --- | ---: | --- |
| T1 · Absolute distance | 0 | 30 candidates had ambiguous references. Six more had overlapping masks. |
| T2 · Relative direction | 0 | All 102 rejected candidates had ambiguous references. |
| T3 · Object motion | 1 | The angle cleared the ambiguity margin by only 0.526°. Prioritize this item for human review. |
| T4 · Ego-motion | 1 | The classifier uses travel headings and intervening translations. Camera panning alone cannot establish the label. |

The first pilot verified execution and package structure. The [second window](records/20261212-venice-02.md#results-and-interpretation) supplied a static control. Actual training-frame coverage and independent human review remain open.

## Reproducing a single-clip run

Use a dedicated Bash shell on Linux from the repository root with Conda initialized. Keep the same shell for the following sections. Select an approved private storage location with room for about 26.23 GiB of weights, the 4.91 GB original, clips, outputs and temporary files. The measured environment occupied about 8.9 GiB under home, plus installation caches. Check actual free space, quota and access rights first. The lab's GPU selection rule is local to that host.

### 1. Prepare the workspace and allocation

```bash
set -e
umask 077
export DATA="/data/$USER/UCAS-ML-Course-Project"
df -h "$HOME" "$(dirname "$DATA")"
free -h
nvidia-smi
git rev-parse HEAD
```

Set `DATA` to a different approved absolute path if needed. Preserve a scheduler's device restrictions. On an unscheduled host, after confirming the allocation and checking current processes, set `CUDA_VISIBLE_DEVICES` to the allocated GPU UUID. The profiler requires one selector and the course uses logical `cuda:0`. Recheck availability after long downloads.

```bash
: "${CUDA_VISIBLE_DEVICES:?Select one allocated device before proceeding}"
if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    echo "This pilot requires a single-device allocation." >&2
    exit 1
fi
mkdir -p "$DATA"/{models,cache,raw,runs}
RUN="$(mktemp -d "$DATA/runs/venice-XXXXXXXX")"
export RUN
mkdir "$RUN"/{input,tmp,tools}
export TMPDIR="$RUN/tmp" HF_HOME="$DATA/cache/huggingface" TORCH_HOME="$DATA/cache/torch"
export SDL_AUDIODRIVER=dummy SDL_VIDEODRIVER=dummy
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
```

### 2. Build or reuse the isolated environment

For a fresh installation, follow the [course setup script](../spatial_pipeline/scripts/setup_course_env.sh). The pinned DA3 code imports `addict`, which was missing after dependency resolution on the pilot host. The environment inventory records installed distributions. It omits the binary indexes and Git origins needed for installation.

```bash
# Skip creation when reusing an existing, verified spatial-course environment.
conda create -n spatial-course --override-channels -c conda-forge python=3.12 pip git curl ffmpeg -y
conda activate spatial-course
cd spatial_pipeline
python -m pip install 'addict==2.4.0'
bash scripts/setup_course_env.sh --active-env
python -m pip check
```

The pilot used torch 2.7.1+cu126, torchvision 0.22.1+cu126 and xFormers 0.0.31. Verify that all four model entry points import and the script recognizes the selected GPU. FFmpeg 9.1 rejected the course cutter's `-vsync 0` option. To use the course-pinned `imageio-ffmpeg` executable for this shell without changing installed Conda files, run the following from `spatial_pipeline/`.

```bash
ln -s "$(python -c 'from imageio_ffmpeg import get_ffmpeg_exe; print(get_ffmpeg_exe())')" "$RUN/tools/ffmpeg"
export PATH="$RUN/tools:$PATH"
ffmpeg -hide_banner -loglevel error -f lavfi -i color=c=black:s=32x32:d=0.04 -vsync 0 -c:v libx264 -frames:v 1 -f null -
python -m pytest -q tests/test_course.py tests/test_spatial_qa.py
```

### 3. Prepare the input and tests

Review the [model notices](../spatial_pipeline/THIRD_PARTY_NOTICES.md), the [pinned revisions](../spatial_pipeline/scripts/prepare_models.py) and the [Dora WalkingTours license and source](https://doi.org/10.21942/uva.25189275.v1). Skip the model download when reusing verified weights. The example helper makes a five-minute clip starting at second 0 and a 30-second clip starting at second 60. The command below invokes the downloader only for a new source directory. Keep any incomplete or mismatched directory intact and use a fresh source ID for a new download.

```bash
python scripts/prepare_models.py --model-dir "$DATA/models" --sam31-source modelscope
RAW="$DATA/raw/venice"
if [[ ! -e "$RAW" ]]; then
    mkdir "$RAW"
    python scripts/download_example_data.py --output-dir "$RAW"
fi
test -s "$RAW/source.json"
test -s "$RAW/wtours_venice_5min.mp4"
(cd "$RAW" && printf '%s\n' '861625e1af3236e97dfe10f4bd4f849c  wtours_venice.mp4' | md5sum -c -)
ffmpeg -v error -nostdin -xerror -threads 4 -i "$RAW/wtours_venice_30s.mp4" -map 0:v:0 -f null -
cp "$RAW/wtours_venice_30s.mp4" "$RUN/input/"
export SPATIAL_PIPELINE_TEST_VIDEO="$RUN/input/wtours_venice_30s.mp4"
export SPATIAL_PIPELINE_TEST_DEPTH_CHECKPOINT="$DATA/models/moge-2-vitl/model.pt"
export SPATIAL_PIPELINE_TEST_DEVICE=cuda:0
sha256sum "$SPATIAL_PIPELINE_TEST_VIDEO"
python -m pytest -q -rs
```

All 155 tests passed on the pilot host with those real inputs. Check the source metadata and verify the short clip against the saved SHA-256 before reusing it. The [original pilot hashes](records/20261212-venice-01.md#source-preparation-and-integration) apply to this specific encode. Encoder differences may change the short clip's hash. Record differences before comparing runs.

### 4. Run the profiler

Keep the default sampling rates, prompt count, enabled tasks and seed. The YAML loader resolves relative paths from the config directory. Write explicit absolute paths into a new private copy.

```bash
python - <<'PY'
import os
from pathlib import Path
import yaml

run = Path(os.environ["RUN"]).resolve()
data = Path(os.environ["DATA"]).resolve()
config = yaml.safe_load(Path("configs/course.yaml").read_text())
config.update(input_dir=str(run / "input"), output_dir=str(run / "course-output"),
              model_root=str(data / "models"))
with (run / "course.yaml").open("x") as f:
    yaml.safe_dump(config, f, sort_keys=False)
PY
```

Use `MONITOR_GPU` for the physical UUID of the same allocated card. Verify its mapping first, especially when a scheduler remaps GPU numbers. The subshell stops its own sampler on exit. The profiler creates a new metrics file and refuses to replace an existing one.

```bash
(
    set -eu
    : "${MONITOR_GPU:?Set the physical UUID of the allocated GPU}"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    stdbuf -oL nvidia-smi -i "$MONITOR_GPU" --query-gpu=timestamp,memory.used,utilization.gpu \
        --format=csv,noheader,nounits -lms 250 > "$RUN/gpu.csv" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
    sleep 1
    kill -0 "$sampler"
    test -s "$RUN/gpu.csv"
    /usr/bin/time -v -o "$RUN/time.txt" python -u ../research/src/profile_course.py \
        --config "$RUN/course.yaml" --metrics "$RUN/stages.jsonl" > "$RUN/console.log" 2>&1
)
```

### 5. Inspect outputs

Check the exit status first. Review `console.log`, `course-output/run.log`, `course-output/resolved_config.yaml` and `course-output/run_summary.json` together. The following checks expect a fresh, successful, nonempty one-clip run. Investigate empty or partial outputs before any transfer.

```bash
export OUT="$RUN/course-output"
python - <<'PY'
from pathlib import Path
import json, os

out = Path(os.environ["OUT"])
summary = json.loads((out / "run_summary.json").read_text())
assert summary["status"] == "completed"
assert not summary["failed_inputs"] and not summary["duplicate_inputs"]
clip, = summary["clips"]
assert clip["status"] == "completed" and not clip["resumed"]
ds = out / "dataset"
qa, train, manifest = [json.loads((ds / name).read_text())
                       for name in ("qa_pairs.json", "train.json", "manifest.json")]
assert len(qa) == len(train) == manifest["samples"] == summary["dataset"]["samples"] > 0
assert len({row["id"] for row in qa}) == len(qa)
print(manifest["task_distribution"])
PY
python ../gemini_demo/scripts/preflight.py --data "$OUT/dataset" --dataset spatial_qa
```

Preflight checks registration, message structure and file presence. Verify hashes, full decoding, source provenance, mask quality and temporal coverage separately. The [QA documentation](../spatial_pipeline/docs/spatial-qa.md) explains the evidence behind each task. Keep the unfiltered canonical QA and each selection list. The [pilot report](records/20261212-venice-01.md) records the additional checks and their limits.

For another run, use a fresh directory and compare the effective configuration, source hashes, model revisions and resource measurements. Keep all derivatives of a source in the same split. Review the latest instructor requirements before choosing a training budget or evaluating a model.
