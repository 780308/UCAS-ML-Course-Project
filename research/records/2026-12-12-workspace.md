# Workspace check — 2026-12-12

Scope limited to repository inspection, environment inventory, project configuration and CPU-only checks. No model installation, weight download, inference, batch annotation, training or Gemini session. Times use Asia/Shanghai.

## Baseline and environment

Public GitHub `main`, `git ls-remote` for both repositories and local HEAD agreed on `ec26c02abfe30bec18208610210369c81e43fae5`. Local branch `main` tracked `origin/main` and started clean. The project had no Codex layer or nested instructions. This setup did not edit global settings, editor files or Git remotes.

| Item | Observed on the lab host |
| --- | --- |
| OS and CPU | Ubuntu 22.04.5 LTS, Linux 6.8.0-65-generic x86_64, two AMD EPYC 7642 processors, 96 physical cores and 192 logical CPUs |
| Memory and storage | 503 GiB RAM, 2 GiB swap, 7.0 TiB ext4 root including home, 17 TiB ext4 volume at `/data` |
| GPU | Eight NVIDIA GeForce RTX 4090 cards with 24,564 MiB each, driver 570.169 |
| CUDA | Driver reports 12.8. Toolkit compiler `/usr/local/cuda/bin/nvcc` 12.8.61 is outside the current PATH. System `libcudart.so.12.8.57` is present. PyTorch runtime compatibility is untested. |
| User tools | Git 2.34.1, Conda 25.11.1, only base listed, Python 3.13.11 in base and 3.10.12 in `/usr/bin`. No FFmpeg or ffprobe on PATH. No torch, torchvision, xFormers, PyYAML or pytest in base. System Python has PyYAML. |
| Access | Home, checkout and `/data/$USER` are writable. The user data directory has mode 2755. Use a private child directory after checking capacity. No matching checkpoints found in the inspected user cache locations, project or `/data/models`. No Slurm, PBS or LSF commands found on PATH. Local allocation rules and quota remain unknown. |

**Volatile snapshot at 08:43** — 481 GiB available RAM. Root had 249 GiB available (97% used), `/data` had 99 GiB available (100% displayed after rounding). GPUs 0–7 reported 0% utilization, 16–18 MiB used and 24,074–24,076 MiB free each. No reservation was made. Repeat resource checks immediately before use.

## Evidence for the next pilot

- `spatial_pipeline/README.md` lines 18–74 and `scripts/setup_course_env.sh` lines 23–74 under that directory recommend a dedicated Python 3.12 environment and `--active-env`. The script installs PyTorch 2.7.1, Torchvision 0.22.1 and xFormers 0.0.31 from cu126, then checks dependencies and CUDA. The package metadata minimum Python version alone is insufficient to select the environment.
- `spatial_pipeline/pyproject.toml` pins model code revisions. `spatial_pipeline/scripts/prepare_models.py` lines 19–29 and 56–117 pin model sources. The script defaults to gated Hugging Face for SAM 3.1. The README's ModelScope option selects the same SHA-256 check. Preserve `source.json` and verify reused files. The Venice example downloader starts with a roughly 4.91 GB source.
- `spatial_pipeline/src/spatial_pipeline/` contains the course implementation. See `course_config.py` lines 38–66 for paths and models, `pipeline.py` lines 52–105 for dependencies, `modules/fuser.py` lines 15–29 and 151–192 for estimated geometry, `qa/generate.py` lines 46–268 for candidate filtering and sampling, and `qa/geometry.py` lines 13–116 for labels. `course.py` lines 39–239 handles caching, summaries and export. Its cache checks do not hash every mask, depth map or checkpoint. `spatial_pipeline/run_pipeline.py` lines 53–67 distinguish course exit behavior from the single-clip record.
- `gemini_demo/scripts/preflight.py` lines 7–31, `train.sh` lines 17–36 and `resolve_config.py` lines 11–60 define the demo interface. A mounted directory with `config.json` still needs a checkpoint identity check. Two files under `gemini_demo/configs/generated/` are already tracked. Avoid overwriting them. The 8G smoke preset additionally caps training at six examples. `benchmark.py` reports training progress. It does not measure spatial accuracy.

## Checks and AI assistance

- The primary Codex session read the task and course sources, verified the Git revisions, inspected the host, wrote the English project files and coordinated independent checks. Separate explicitly selected model sessions investigated sources and the demo with GPT-6.2 Sol and designed the workspace with GPT-6.3 Astra. These preliminary calls preceded custom role discovery.
- `python -B gemini_demo/scripts/preflight.py` passed for 27 training examples across nine videos and nine evaluation examples across three videos. Direct calls to both `gemini_demo/tests/test_package.py` functions passed under `/usr/bin/python3 -B`. Both shell entry scripts passed `bash -n`. An in-memory synthetic record passed the ShareGPT writer and preflight contract check. No video decoding, spatial pytest suite or end-to-end course export was performed.
- Demo training and evaluation file hashes were disjoint. In a temporary directory, the real ShareGPT writer and `preflight.check` accepted both an empty `spatial_qa` dataset and a single row whose MP4 contained 1,001 zero bytes. Removing that file triggered an assertion as expected. The first import in base failed because PyYAML was missing. The check succeeded with system Python and no package changes. Keep nonempty and decode checks separate from preflight.
- Codex CLI 0.177.1 recognized both selected models and efforts via `codex debug models`. Python `tomllib` parsed all five TOMLs. `codex --strict-config app-server --print-startup-config` passed. App server `config/read` with layers returned project origins for model, effort and agent settings at the root and in `spatial_pipeline/`. The effective project effort remained `xhigh` on both checks.
- `codex debug prompt-input` included the full root instructions and each custom role description. A separate ephemeral `codex app-server --strict-config --stdio` process with a read-only thread, no model overrides and no command network access reported `AGENTS.md` under `instructionSources` and GPT-6.3 Astra at `xhigh`. The client reported `explicitRequestOnly`. Project instructions explicitly request delegation for qualifying tasks. No enforcement of every future routing decision was tested.
- The first independent thread ran three named roles. The `subAgentActivity` start events identified `course_architect` (GPT-6.3 Astra, `xhigh`), `source_reader` (GPT-6.2 Sol, `high`) and `practice_tutor` (GPT-6.2 Sol, `xhigh`). All three completed. They reported the source-group split rule, the default QA seed at `course.yaml` line 16 and the 36-example demo check respectively. Ephemeral execution logged parent transcript lookup warnings. The observed task results were returned successfully.
- A second fresh read-only thread used the project's review rule. `thread/read` identified `agentRole=core_reviewer`, GPT-6.3 Astra, `xhigh` and depth 1. Its static configuration review passed. A separate GPT-6.3 Astra independent review against the original assignment identified gaps in checkpoint verification, clip-level deduplication and export guidance. The project instructions and run template now distinguish source and clip duplicates, preserve all parents, describe the scope of hash checks, retain canonical QA separately and protect tracked YAML files during configuration previews.
- After corrections, a third read-only session assigned task names different from role names. The app server returned the following child metadata via `thread/read`, cross-checked against activity and completion events. The review row comes from the second session. These checks cover role selection, configuration and task completion on this CLI. They do not establish enforcement under every IDE override or a hard sandbox for an individual role.

| Task | Actual agent role | Model | Effort | Depth | Returned evidence |
| --- | --- | --- | --- | --- | --- |
| `split_check` | `course_architect` | `gpt-6.3-astra` | `xhigh` | 1 | Preserve every parent interval for a repeated clip hash |
| `hash_check` | `source_reader` | `gpt-6.2-sol` | `high` | 1 | SAM 3.1 has a pinned expected hash |
| `export_check` | `practice_tutor` | `gpt-6.2-sol` | `xhigh` | 1 | Use `--dest` for a direct configuration preview |
| `independent_review` | `core_reviewer` | `gpt-6.3-astra` | `xhigh` | 1 | Static role agreement and delegation limits checked |

Independent re-review confirmed all three findings were addressed. Final checks matched each child role to its model, effort and completed turn. The full updated instructions and role descriptions appeared in both root and nested `spatial_pipeline/` prompts. The teacher code, tutorial and demo data stayed unchanged. This initial check preceded the [GPU pilot](20261212-venice-01.md) and subsequent branch publication.

For a fresh check, start in the trusted repository root and run `codex exec --strict-config --ephemeral --sandbox read-only "Use the custom source_reader agent to verify the QA seed and wait for its answer. No edits or GPU use."` This consumes model calls. Check the actual child event and output. User or client overrides can change the primary settings.
