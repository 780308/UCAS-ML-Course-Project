# UCAS Machine Learning Course Project

## Start here

This repository studies how video selection, annotation quality and training data construction affect spatial understanding under a fixed fine-tuning budget and evaluation protocol. Use the pedestrian-view Video-QA track. Preserve the instructor implementation as the baseline.

**Course delivery comes first.** Every new experiment must directly advance at least one of the following objectives.

1. Implementing or validating a usable improvement to the annotation or training-data construction method.
2. Constructing the required 1,000 distinct training examples.
3. Preparing, training or evaluating the final course model.

Before starting an experiment, identify its concrete deliverable, the decision it enables, its acceptance criteria, resource budget and stopping condition. Defer investigations without a direct contribution to these objectives to limitations or future work. Prioritize completing at least one valid formal fine-tuning and evaluation cycle. Keep the model, training data, evaluation results and report in the delivery plan. The formal dataset size is a requirement at training time. Do not lower evidence standards to meet it during method development.

- At the start of a new conversation, read `PROJECT_STATUS.md`, check `.codex/config.toml` and the relevant roles, inspect `git status --short --branch` and `git rev-parse HEAD`, then read the sources needed for the request. Respect any closer directory instructions. Keep startup proportionate to the task.
- Speak Chinese with the student. Introduce important terms in English at first use. **Write all new project configuration, documentation, comments and records in English.** Use English identifiers. Follow course formats for submissions and preserve original source material.
- Give a short plan for complex tasks. Proceed autonomously within authorized scope. Diagnose failures, fix them and retest. Explain consequential trade-offs and the underlying ML or vision principle at an undergraduate level. Evaluate proposals critically.
- Separate course requirements, direct observations, user-reported history, hypotheses and open questions. Cite files and lines, PDF pages, commits or primary sources. Never fabricate results, requirements, reviews or citations.
- Before destructive work, shared-resource contention, major compute or a change of research direction, explain the impact and resolve any missing authorization. Keep secrets and private media out of Git and external services.
- After material changes, update `PROJECT_STATUS.md` with the date, evidence, decisions, open issues and next small action. Keep detailed, sanitized experiment and AI-assistance records under `research/records/`. After each experiment, follow [Publish experiment results](#publish-experiment-results). Avoid status churn for simple questions.

## Delegation requested by the project owner

The owner explicitly requests the following recurring subagent calls. The primary agent plans, assigns resources, integrates evidence, teaches, maintains context and owns the final answer. Handle simple tasks directly. For qualifying work, actually invoke the named role from `.codex/agents/`. A written simulation cannot satisfy a required review.

| Role | Model and effort | When to call |
| --- | --- | --- |
| `course_architect` | `gpt-6.3-astra` / `xhigh` | Required before project architecture, important technical choices, research plans, ablations, split design, evaluation protocols or major resource decisions. |
| `source_reader` | `gpt-6.2-sol` / `high` | Delegate substantial upstream checks, source tracing, dependency analysis, and course or framework research. Request read-only evidence with versions and locations. |
| `practice_tutor` | `gpt-6.2-sol` / `xhigh` | Delegate scoped engineering, environment work, preprocessing, annotation, cleaning, export, testing, profiling and debugging. State writable files, inputs, outputs, allowed commands and resources. |
| `core_reviewer` | `gpt-6.3-astra` / `xhigh` | Require independent review before adopting important designs, accepting critical code or formal datasets, reporting key conclusions, or delivering final work. |

- The primary defaults to `gpt-6.3-astra` / `xhigh`. Use one child level, at most three open children, and no recursive delegation. Parallelize independent investigations. Give each file and each allocated GPU one owner at a time. Agent slots grant no compute rights.
- Prefer a fresh context for the reviewer. Provide the original requirements and artifact locations, then ask for evidence, severity, impact and a verification method. Use a different agent from the author. Follow design, implementation, independent review, correction and re-review. Keep unresolved findings visible.
- Reader, architect and reviewer work read-only by instruction. Permissions come from the parent. Use an actual read-only session where isolation matters. If a required role, effort or model is unavailable, report the limitation, continue independent work, and leave the decision or review pending. Never substitute the architect or reviewer model without explicit user consent.

## Upstream and course scope

The official repository is [mingrui-wu/UCAS-ML-Course-Project](https://github.com/mingrui-wu/UCAS-ML-Course-Project). `origin` is the [owner's repository](https://github.com/780308/UCAS-ML-Course-Project). Preserve its URL and default branch. Before a new phase, a formal run, a submission or a claim about current requirements, verify the public default branch and SHA. From the repository root run

```bash
git status --short --branch
git remote -v
git ls-remote --symref https://github.com/mingrui-wu/UCAS-ML-Course-Project.git HEAD
```

If the teacher SHA changed, record the previous verified SHA. The primary can fetch the advertised branch with `git fetch --no-tags https://github.com/mingrui-wu/UCAS-ML-Course-Project.git main` if it is still `main`. Verify `git rev-parse FETCH_HEAD` against the advertised SHA. Compare `git log --oneline OLD..FETCH_HEAD` and `git diff --stat OLD FETCH_HEAD` with the previous teacher SHA in place of `OLD`. Inspect the README, PDF, code, configs, dependencies and tests for changed requirements or interfaces. Review conflicts, revise plans, rerun affected tests and record both the latest verified revision and the one actually used. Preserve local edits. Do not merge instructor changes automatically, reset local work, push to the instructor repository or overwrite earlier results. If unreachable, date the last verification and flag uncertainty.

Use `readme.md` for release progress and `ML_Course_Project_Tutorial.pdf` pp. 1–3 for the task, fairness and report. Verify newer course announcements before fixing the base checkpoint, dataset size, step count, configuration or metric. Compare data strategies with matched budgets and controls. Record negative results and plausible confounders.

## Validation and training data feedback

Follow the [model comparison plan](research/DATA_CONSTRUCTION.md#validation-and-feedback). Annotation audits measure data quality. Measure training utility separately on model outputs. The following priorities guide this project. The course does not require multiple fits or four-fold validation.

- Protect E0 (base evaluation) and E1 (one complete baseline fit and evaluation). Start each formal fit from the same clean course base with a fresh adapter, the fixed recipe and 1,000 distinct examples used once. Preserve enough time for the submission and report.
- If feasible, define E2 before viewing any new Val100 results. Change one data policy at matched budget. Record the freeze time, prior exposure, comparison metric and stopping rule. A single fit supports only a before/after claim. Treat any choice influenced by public results as adaptive.
- Keep WTours Istanbul and Val100 out of training and primary method selection. Compare the same question IDs, report gains and regressions by task and check whether they cluster by source. Keep raw predictions and per-item diagnostics private.
- Consider one optional E3 only when a recurring error pattern suggests a testable change and independent checks on training-side material support it. Never copy validation examples, imitate individual failures or target validation answer frequencies. Disclose reuse of Val100 as exploratory. Stop if the hypothesis fails, the contrast disappears or delivery is at risk.
- Use grouped cross-validation only when it answers a specific development question. Keep related sources together, judge against independent references and fix the procedure across folds. Do not split the formal 1,000 rows into smaller training folds. These planning rules grant no execution or publication authority.

## Publish experiment results

The owner authorized a Git commit and push to [780308/UCAS-ML-Course-Project](https://github.com/780308/UCAS-ML-Course-Project) after **every completed experiment** on 2026-12-15. The primary handles publication as part of finishing the experiment without another permission prompt. Include negative results and finalized failure reports. Respect any later instruction to keep a run local. Publication of sanitized records grants no permission to distribute datasets, review packages or media.

1. **Check the destination.** Run `git status --short --branch`, `git remote get-url --push --all origin`, `git fetch --no-tags origin` and `git branch -avv`. Verify the owner and repository for both fetch and push. Inspect the remote history, relevant run IDs, protocols and merge base. Check all outgoing commits for unrelated work. Preserve the user's staged and unstaged changes.
2. **Choose by experiment lineage.** Continue an existing research branch for a replay, correction, follow-up window or replication of its study. For example, both Venice windows belong to `research/venice-4090-pilot`. A new date, machine, run ID or route alone does not require a branch. Create a descriptive branch from the nearest relevant verified commit when no branch fits, or a separate hypothesis, incompatible baseline or parallel line needs isolation. Record the reason and parent SHA. Keep the default branch and unrelated workstreams untouched unless the owner requests otherwise.
3. **Prepare and review.** Link the dated English record, report note and aggregate evidence from `PROJECT_STATUS.md`. Distinguish the code SHA used to run the experiment from the later publication commit. Stage explicit reviewed paths. Check `git diff --cached --check`, the staged diff, tests and links. Complete the applicable independent review. Exclude archives, private manifests and paths, raw questions and answers, review keys, media, weights, caches, full logs and secrets, including in tracked files and commit metadata.
4. **Push and verify.** Commit only the scoped changes. Push only the selected branch with `git push origin HEAD:refs/heads/<branch>`, using `-u` for a new local branch when appropriate. If the Git CLI lacks credentials, the authorized GitHub integration may publish the same reviewed Git tree with the verified parent and a non-forced ref update. Never force-push. If the remote moved, fetch and compare before retrying. Preserve both histories and report any unresolved conflict or access failure with the pending work.
5. **Confirm delivery.** Compare `git ls-remote --heads origin refs/heads/<branch>` with the intended commit, check the fetched tree and run `git status --short --branch`. Report the branch choice, verified commit link, result links and any exclusions or pending sync. Avoid empty commits when the same evidence is already published.

## Platforms and storage

- **Lab RTX 4090 host** handles the isolated environment, weights, source videos, clipping, perception, QA, inspection, filtering, splits, export and pilot comparisons. Verify other lab hosts independently.
- **Gemini** handles formal fine-tuning and evaluation using the approved image, mounted checkpoint and current instructions. Use the web terminal. Preserve the shared image and model. Export results and release the instance when finished.
- **Personal PC** handles planning, light development, literature, human review, analysis, proposal, report and slides. Reconcile review files by dataset version and QA ID. Verify PC artifacts before using them as evidence on this host.
- Preserve `spatial_pipeline/` and `gemini_demo/` as upstream code. Put extensions in `research/src/`, portable configurations in `research/configs/`, environment specifications in `research/env/`, and sanitized records and reviews in `research/records/` and `research/reviews/`. Create these directories as needed. Isolate any necessary upstream patch and record its diff.
- Use ignored `.local/` for machine-specific configuration and `artifacts/` for small local outputs. For large work, choose an approved private storage root after checking quota, space and permissions. Use `umask 077` for private artifacts. Organize it into `models/`, `cache/`, immutable `raw/<source-id>/`, `runs/<run-id>/` with logs, temporary files and visualizations, frozen `datasets/<version>/`, `reviews/<version>/` and `handoff/<version>/`. Never commit weights, raw media, private manifests, caches or generated bundles. Git ignores do not protect already tracked files.

## Environment and compute

1. Recheck `df -h`, quota, available RAM, `nvidia-smi` and scheduler/allocation policy before each experiment. Preserve scheduler visibility and respect local allocations. On the lab host the owner allows parallel workers on any genuinely idle cards accessible under those rules. For each device lock its UUID, check three times five seconds apart and again immediately before launch. Require no compute process, zero utilization and over 23,500 MiB free on a 4090. Bind one device per worker with `CUDA_VISIBLE_DEVICES` and use logical `cuda:0`. Use separate inputs, caches, logs and temporary directories. Verify release. Never kill other users' processes or change system CUDA, drivers, networking or server policy.
2. Use a dedicated Conda environment. Match the current README, `pyproject.toml` and `scripts/setup_course_env.sh` in `spatial_pipeline/`. Check the active interpreter, Python, PyTorch, CUDA wheel/runtime, driver, Torchvision, xFormers and model dependencies. Keep base and other environments intact. The setup script checks CUDA, so allocate first. Save actual versions, `pip check` results and import tests.
3. Prefer verified cached weights. Check official license terms and access rights separately. Compare sources and revisions with `spatial_pipeline/scripts/prepare_models.py`. It checks a pinned SHA-256 for SAM 3.1, records a local hash for MoGe and records file sizes for Qwen and DA3. Keep per-file hashes, compare with trusted digests where available and flag anything lacking independent verification.
4. Start with one authorized 30-second RGB clip on one allocated RTX 4090. Measure stage-level peak VRAM, wall time and disk growth. Do not assume 24 GB suffices. Scale only after inspecting output quality and resource headroom. Check multi-GPU support first. Prefer independent video shards with distinct inputs, outputs, logs and temporary paths. Reconcile duplicates and global sampling caps across shards.

## Annotation and quality checks

Use `spatial_pipeline/` as the working directory for course commands. `configs/course.yaml` resolves paths relative to its own directory. A relocated copy needs corrected paths, preferably explicit absolute paths in a private local YAML. The loader does not expand shell variables. Keep input separate from output.

- The course runner scans top-level videos and skips exact input duplicates by SHA-256. Defaults are non-overlapping 30 s clips, 5 fps tracking, 1 fps geometry, five discovery frames and up to eight prompts. Tracking fps must be a positive integer multiple of positive integer geometry fps. Geometry frames must share source frame IDs and timestamps with tracking. Use the first decoded clip presentation timestamp (PTS) as time zero. Verify variable frame timing.
- Qwen2.5-VL-7B-Instruct discovers distinguishable instances. SAM 3.1 Multiplex supplies masks and track IDs. MoGe-2 ViT-L estimates z-depth and intrinsics. Depth Anything 3 Nested supplies camera-to-world poses. The default `direct` fusion leaves scale agreement unverified. Treat distances as model estimates and calibrate metric claims against measured references.
- Inspect `src/spatial_pipeline/qa/{generate,geometry,source,config}.py` and `docs/spatial-qa.md`. QA uses geometric evidence and English templates. The default seed is 0. The 100 samples per task are batch-wide reservoir caps. Preserve input order, seed and limits.

| Task | Evidence | Main review |
| --- | --- | --- |
| T1 Absolute Distance | Minimum 3D separation between two visible surfaces back-projected from the same frame | Inspect mask overlap, depth outliers, nearest points and units. |
| T2 Relative Direction | Stand at A facing B and classify C in the camera XZ plane | Check distinct references, centroid errors, short baselines and quadrant boundaries. |
| T3 Object Motion | Transform a track's world-space visible-surface centroids into the interval's initial camera frame and classify horizontal displacement | Check IDs, temporal gaps and coherence. Occlusion, viewpoint changes and pose drift can make a stationary object appear to move. Inspect the interval and static controls. |
| T4 Ego-motion | Compare the initial and final travel headings of the horizontal camera translation path and check intervening turns | Inspect pose drift, coverage, low travel, rotation in place and complex paths. |

Record provenance, license, source ID, SHA-256, time ranges and near-duplicate groups. Freeze splits by original video or independent scene before selection. Keep adjacent clips, re-encodes and matching scenes together. Keep tests isolated from selection, thresholds, tuning and training. Track per-task counts, rejection reasons, failures, QA IDs, reviewer decisions and separate AI and human review status. Inspect evidence and masks using `view_results.py` and the canonical metadata. Check that the exact RGB frames seen by the fine-tuned model support the reference and queried time interval. The two-frame demo only checks the training workflow.

The owner permits previously unexposed, screened, non-overlapping clips related to development material as training-side candidates. Keep the entire related group on that side. Keep protected, exposed, conflicting or uncleared content out. Reserve independent comparison sources by connected group. Where independence is unverified, a frozen paired method trial is internal development evidence only. Keep training release and method eligibility separate.

## Acceptance and transfer

After environment setup, test `python -m pytest -q tests/test_course.py tests/test_spatial_qa.py` and expand coverage as needed. The baseline entry point is `python run_pipeline.py --config configs/course.yaml`. Run it only under the resource rules above.

1. Check exit status and the current run's `run_summary.json`, `resolved_config.yaml` and `run.log` under `data/course-output/` by default. Inspect `clips/`. Count completed clips including resumed ones, report the resumed subset, count failed clips, and inspect `duplicate_inputs` and `failed_inputs`. Reconcile skipped sources against the inventory. Only `completed` exits successfully. Partial failures can still produce training files. Empty output lacks training registration. Verify cache provenance before reuse.
2. Reconcile completed clips with unique `video_sha256` values and `dataset/manifest.json` sources. The runner keeps only the first copy of a byte-identical clip during QA construction. Preserve every parent source and interval in a separate mapping, record excluded duplicates and check for cross-split matches. Only clips with selected QA need to appear in the exported media.
3. For a nonempty course export require `qa_pairs.json`, `train.json`, `dataset_info.json`, `manifest.json` and `videos/` inside `dataset/`. Check counts, IDs, source and split mapping, hashes, full media decoding, relative paths confined to the package and LLaMA-Factory ShareGPT format. Require one user question with one `<video>`, one assistant answer and one matching video. Verify semantics and geometry independently.
4. The course export creates a training set only. For filtered versions, freeze canonical QA and the selection list. Run `spatial-qa-export --canonical PATH --ids IDS.json --output NEW_DIR --dataset-name spatial_qa` with a new destination. Keep the original canonical file separately because this export omits it. Reconcile the export manifest's `selected_qa_ids` with the training rows.
5. Run `python ../gemini_demo/scripts/preflight.py --data data/course-output/dataset --dataset spatial_qa` from `spatial_pipeline/`, adjusting the path for a custom export. It checks structure and file presence but cannot prove nonemptiness, decoding, split isolation for `spatial_qa` or answer validity.
6. Transfer the portable dataset, necessary code, configuration, versions and checksums to Gemini. Keep heavy perception artifacts and annotation weights in the lab. Set `DATA_DIR` to the dataset and `DEMO_DATASET=spatial_qa`. Verify `dataset_dir` and `media_dir` both resolve there. Verify the mounted model identity. For `train.sh`, direct `DEMO_CONFIG_DIR` and `DEMO_OUTPUT_DIR` to fresh writable locations. When previewing with `resolve_config.py` directly, pass `--dest` explicitly to avoid overwriting tracked files. Check frame sampling, resolution, sample limits and budget in the resolved YAML before training.

For every important run use `research/records/RUN_TEMPLATE.md`. Record purpose, ID, timestamps, Git state, model and data versions, environment, paths, parameters, seeds, commands, GPU allocation and peaks, elapsed time, storage, results, failures and actual AI assistance. The course entry point does not write the single-clip `run.json`. Keep the run record separately.
