"""Offline consistency checks for the course-04 r16 continuation.

This standard-library tool checks anonymous aggregate arithmetic only. No
per-item data, lab paths, networks, model libraries or credentials are needed.
"""

import csv
import json
import re
import sys
from collections import Counter
from hashlib import sha256
from math import isclose
from pathlib import Path

TASKS = ("T1", "T2", "T3", "T4")
CODES = ("K", "C", "X", "U", "P")
STEPS = ("raw", "capped", "matched")
POLICIES = ("S0", "S1", "S2")
BOTH = ("method", "production")
GRADES = ("A", "B", "C_grade")
ARM_COUNTS = (
    "rows",
    "distinct_units",
    "timing_pass_rows",
    "timing_pass_units",
    "missing_side_rows",
    "missing_side_units",
    "K_units",
    "possible_K_units",
)
SIGNED_BOUNDS = ("observed_K_delta", "lower", "upper")
BOUND_COUNTS = (
    "confirmed_gains",
    "confirmed_losses",
    "possible_gains",
    "possible_losses",
    "shared_rows",
    "gained_rows",
    "lost_rows",
)

# The r15 archive receipt and exclusive allocation are frozen for this continuation.
INITIAL_CONTROLS = {
    "selection_seed": 42,
    "archive_bytes_verified": 3148983283,
    "archive_member_digests_verified": 160,
    "kit_entries_verified": 11,
    "screen_internal_pairs": 12720,
    "screen_prior_source_pairs": 320,
    "screen_control_pairs": 2,
    "screen_unique_members_flagged": 43,
    "screen_components_including_external_nodes": 121,
    "match_to_known_protected_digests": 0,
    "verified_independent_groups": 0,
    "approximate_parent_interval": 40,
    "verified_parent_route_and_absolute_interval": 0,
    "training_side_related_candidates": 73,
    "method_reserved": 6,
    "pilot_reserved": 5,
    "method_provisional_blocks": 5,
    "pilot_provisional_blocks": 5,
    "unallocated_related_candidates": 62,
    "formal_training_release": 0,
}
EXCLUSIVE_DECISIONS = {
    "possible_internal_scene_overlap": 1,
    "possible_prior_source_overlap": 1,
    "previous_20_source_register": 20,
    "prior_source": 40,
    "r11_five_position_register": 5,
    "related_candidate": 73,
    "reserved": 20,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hashes(root):
    """Check relative file hashes. A trusted copy of SHA256SUMS must come separately."""
    seal = root / "SHA256SUMS"
    require(seal.is_file() and not seal.is_symlink(), "No direct checksum file")
    seen = set()
    for line in seal.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(
            r"([0-9a-f]{64})  ([A-Za-z0-9_-]+[.](?:csv|json|md))", line
        )
        require(match, "Unexpected checksum format or path")
        digest, name = match.groups()
        path = root / name
        require(
            name not in seen
            and path.is_file()
            and not path.is_symlink()
            and sha256(path.read_bytes()).hexdigest() == digest,
            "File mismatch " + name,
        )
        seen.add(name)
    require(
        seen and seen == {p.name for p in root.iterdir() if p != seal},
        "Manifest does not cover the record",
    )


def records(root, file):
    with (root / file).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(
            reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
            "Duplicate or missing columns",
        )
        rows = list(reader)
    require(
        rows and all(None not in row and None not in row.values() for row in rows),
        "Missing or malformed table",
    )
    return rows


def integer(value):
    require(
        type(value) is int
        or (isinstance(value, str) and re.fullmatch(r"[0-9]+", value)),
        "Nonintegral or missing count",
    )
    require(int(value) >= 0, "Negative count")
    return int(value)


def total(rows, key):
    return sum(integer(r[key]) for r in rows)


def partition(row):
    n = integer(row["rows"])
    require(n == sum(integer(row[k]) for k in CODES), "Outcome partition")
    covered = integer(row.get("reviewed", row.get("covered")))
    require(covered == n - integer(row["P"]), "Reviewed count")
    require(
        0 <= integer(row["units"]) <= n and 0 <= integer(row["groups"]) <= n,
        "Group or unit count",
    )


def agreement(rows, summary, keys):
    require(
        all(total(rows, k) == integer(summary[k]) for k in keys),
        "Additive totals differ",
    )


def contrast(group, field, bound):
    arms = group[field]
    for name, arm in arms.items():
        rows = integer(arm["rows"])
        ratings = arm["ratings"]
        require(
            set(ratings) == set(CODES)
            and sum(integer(ratings[k]) for k in CODES) == rows,
            "Outcome count for " + name,
        )
        counts = {k: integer(arm[k]) for k in ARM_COUNTS}
        units = counts["distinct_units"]
        certain = counts["K_units"]
        possible = counts["possible_K_units"]
        require(
            ratings["K"] - (rows - units) <= certain <= ratings["K"]
            and (certain > 0) == (ratings["K"] > 0)
            and possible <= ratings["U"] + ratings["P"]
            and certain + possible <= units <= rows
            and (units > 0) == (rows > 0),
            "Unit support count",
        )
        for prefix in ("timing_pass", "missing_side"):
            subset = counts[prefix + "_rows"]
            subset_units = counts[prefix + "_units"]
            require(
                subset - (rows - units) <= subset_units <= min(subset, units)
                and (subset_units > 0) == (subset > 0)
                and subset <= rows,
                "Row subset unit count",
            )
    for pair, estimate in group[bound].items():
        require(
            all(type(estimate[k]) is int for k in SIGNED_BOUNDS), "Nonintegral bound"
        )
        counts = {k: integer(estimate[k]) for k in BOUND_COUNTS}
        right, left = pair.split("-")
        a, b = arms[left], arms[right]
        require(
            counts["gained_rows"] + counts["shared_rows"] == b["rows"]
            and counts["lost_rows"] + counts["shared_rows"] == a["rows"],
            "Paired row movement",
        )
        require(
            estimate["lower"] <= estimate["observed_K_delta"] <= estimate["upper"]
            and estimate["observed_K_delta"] == b["K_units"] - a["K_units"],
            "Support bound",
        )
        for side, arm, changed in (("gains", b, "gained"), ("losses", a, "lost")):
            confirmed = counts["confirmed_" + side]
            possible = counts["possible_" + side]
            require(
                confirmed <= arm["K_units"]
                and confirmed + possible <= min(
                    counts[changed + "_rows"], arm["K_units"] + arm["possible_K_units"]
                ),
                "Uncertainty exceeds changed evidence",
            )
        net = counts["confirmed_gains"] - counts["confirmed_losses"]
        require(
            estimate["lower"] == net - counts["possible_losses"]
            and estimate["upper"] == net + counts["possible_gains"],
            "Uncertainty components",
        )
        require(
            estimate["observed_K_delta"] - a["possible_K_units"] <= estimate["lower"]
            and estimate["upper"]
            <= estimate["observed_K_delta"] + b["possible_K_units"],
            "Uncertainty exceeds possible support",
        )


def method_grid(cells, capacity):
    keys = {(r["position"], r["task"]) for r in cells}
    require(
        len(cells) == 24
        and keys == {(f"M{i:02d}", t) for i in range(1, 7) for t in TASKS},
        "Incorrect registration",
    )
    observed = []
    for cell in cells:
        if cell["status"] == "unavailable":
            require(
                all(
                    cell[k] == ""
                    for k in cell
                    if k not in {"position", "task", "status"}
                ),
                "A missing source must stay unknown",
            )
            continue
        require(
            cell["status"] in {"true_zero", "sampled_out", "observed"}, "Worker status"
        )
        selected = integer(cell["selected"])
        valid = integer(cell["valid"])
        require(
            selected <= valid
            and selected == integer(cell["raw_S0"])
            and cell["status"]
            == ("observed" if selected else "sampled_out" if valid else "true_zero"),
            "Selection loss or true zero",
        )
        raw = [integer(cell["raw_" + s]) for s in POLICIES]
        capped = [integer(cell["capped_" + s]) for s in POLICIES]
        require(
            raw == sorted(raw, reverse=True)
            and capped == sorted(capped, reverse=True)
            and all(a >= b for a, b in zip(raw, capped, strict=True)),
            "Policy capacity",
        )
        require(
            all(integer(cell["matched_" + s]) == min(2, *capped) for s in POLICIES),
            "Matching across unavailable strata",
        )
        observed.append(cell)
    for t in (*TASKS, "all"):
        scoped = [r for r in observed if t in (r["task"], "all")]
        strata = capacity[t]["registered_strata"]
        require(
            integer(strata["total"]) == (24 if t == "all" else 6)
            and strata["total"] == len(scoped) + strata["unavailable"]
            and strata["matched"] == sum(integer(r["matched_S0"]) > 0 for r in scoped),
            "Stratum count",
        )
        for step in STEPS:
            result = capacity[t][step]
            sizes = {s: total(scoped, step + "_" + s) for s in POLICIES}
            for s, n in sizes.items():
                require(n == integer(result["strategies"][s]["n"]), "Policy count")
            for key, p in result["pairs"].items():
                a, b = key.split("_")
                require(
                    p["left_only"] + p["intersection"] == sizes[a]
                    and p["right_only"] + p["intersection"] == sizes[b]
                    and p["union"] == sizes[a] + sizes[b] - p["intersection"],
                    "Pair overlap",
                )
            require(
                len(result["pairs"]) == 3
                and result["union"]
                == sum(sizes.values())
                - sum(r["intersection"] for r in result["pairs"].values())
                + result["triple"],
                "Three-way overlap",
            )
    return len(observed)


def supply_check(intake, opportunities, backend, supply, method):
    by_reason = {(v["stage"], v["condition"]): integer(v["count"]) for v in intake}
    expected = {
        (stage, condition): count
        for stage, counts in (
            ("initial_controls", INITIAL_CONTROLS),
            ("exclusive_decision", EXCLUSIVE_DECISIONS),
        )
        for condition, count in counts.items()
    }
    require(
        len(intake) == len(expected)
        and by_reason == expected
        and sum(EXCLUSIVE_DECISIONS.values()) == supply["archive"]
        and EXCLUSIVE_DECISIONS["related_candidate"] == supply["associated"]
        and INITIAL_CONTROLS["method_reserved"] == supply["method"]
        and INITIAL_CONTROLS["pilot_reserved"] == supply["reserved"]
        and INITIAL_CONTROLS["unallocated_related_candidates"] == supply["candidates"]
        and supply["formal_clearance"] == "pending",
        "Initial allocations",
    )
    require(
        len(backend) == 4
        and {(v["backend"], integer(v["attempt"])) for v in backend}
        == {(b, a) for b in ("V7", "V8") for a in (1, 2)},
        "Verifier attempts",
    )
    for v in backend:
        require(
            integer(v["admitted"]) == int(integer(v["attempt"]) == 2)
            and integer(v["stress_input"]) == 3584
            and integer(v["stress_output"]) == 512
            and integer(v["sampled_device_MiB"]) < 24564,
            "Verifier budget",
        )
    require(
        len(opportunities) == 6
        and len({r["position"] for r in opportunities}) == 6
        and total(opportunities, "real_calls") == 0,
        "Observed requests",
    )
    emitted = [r for r in opportunities if r["status"] != "unavailable"]
    for r in opportunities:
        require(
            r["status"] in {"unavailable", "no_opportunity", "blocked"},
            "Unknown opportunity status",
        )
        if r["status"] == "unavailable":
            require(
                all(
                    value == ""
                    for key, value in r.items()
                    if key not in {"position", "status", "real_calls"}
                ),
                "Unknown yield",
            )
        else:
            require(
                integer(r["shadow_rows"]) >= integer(r["nominated_rows"])
                and integer(r["groups"]) <= integer(r["shadow_rows"])
                and (r["status"] == "no_opportunity") == (integer(r["groups"]) == 0),
                "Opportunity counts",
            )
    require(
        len(emitted) + method["paired"]["positions_without_source"] == 6
        and total(emitted, "valid") == method["screen"]["rows"]
        and total(emitted, "selected_additions") == total(emitted, "displaced") == 0,
        "Baseline movement",
    )
    require(
        all(
            c["lower"] == c["upper"] == 0
            and c["shared_rows"] == total(emitted, "valid")
            for c in method["paired"]["contrasts"].values()
        ),
        "Shared-arm cancellation",
    )


def source_receipts(workers, replay, method, production, registered):
    """Reconcile each registered position with the resource and replay tables."""
    expected = {f"P{i:02d}" for i in range(1, integer(registered) + 1)}
    method_names = {f"M{i:02d}" for i in range(1, 7)}
    phases = {v["position"]: v for v in replay}
    by_worker = {v["position"]: v for v in workers}
    require(
        len(phases) == len(replay) and set(phases) == expected, "Replay order scope"
    )
    excluded = {k for k, v in phases.items() if v["status"] == "excluded"}
    require(
        len(by_worker) == len(workers)
        and set(by_worker) == (expected - excluded) | method_names,
        "Wrong batch, missing or repeated resource measurement",
    )
    for mode, positions, cells in (
        ("method", method_names, method),
        ("production", expected, production),
    ):
        require(
            {(r["position"], r["task"]) for r in cells}
            == {(k, t) for k in positions for t in TASKS}
            and len(cells) == len(positions) * len(TASKS),
            "Source and task grid",
        )
        for k in positions:
            group = [v for v in cells if v["position"] == k]
            if mode == "production":
                phase = phases[k]
                phase_status = phase["status"]
                require(
                    phase_status in {"completed", "zero", "failed", "excluded"}
                    and all(v["status"] == phase_status for v in group)
                    and total(group, "rows") == integer(phase["candidates"]),
                    "Production replay and grid differ",
                )
                if phase_status in {"failed", "excluded"}:
                    require(
                        phase["retained"]
                        == phase["replay_cap"]
                        == phase["native_total"]
                        == ""
                        and integer(phase["candidates"]) == 0,
                        "Unknown production yield must remain blank",
                    )
                else:
                    require(
                        total(group, "valid") == integer(phase["native_total"]),
                        "Source replay mass",
                    )
                if k in excluded:
                    continue
            worker = by_worker[k]
            status = worker["status"]
            require(
                worker["scope"] == mode
                and status in {"completed", "true_zero", "failed"},
                "Unknown worker scope or state",
            )
            if mode == "production":
                require(
                    phase_status == ("zero" if status == "true_zero" else status),
                    "Mismatched production worker",
                )
            if status == "failed":
                require(
                    worker["stock_selected"] == worker["valid"] == ""
                    and all(worker[t] == "" for t in TASKS)
                    and all(v["valid"] == "" for v in group),
                    "A failed worker has a numeric yield",
                )
            else:
                require(
                    all(
                        integer(worker[v["task"]]) == integer(v["valid"]) for v in group
                    )
                    and integer(worker["stock_selected"])
                    == sum(min(2000, integer(worker[t])) for t in TASKS),
                    "Worker and generator counts differ",
                )


def chronology(workers, stages):
    """Check this run's observed stock paths, including empty and failed clips."""
    finished = [
        "sample_frames",
        "discover_objects",
        "track_video",
        "write_tracking_metadata",
        "estimate_depth",
        "estimate_pose",
        "align_geometry",
        "locate_objects",
        "export_object_metadata",
        "clip",
    ]
    require(
        {v["position"] for v in stages} == {v["position"] for v in workers},
        "Unrepresented stage or worker",
    )
    for worker in workers:
        state = worker["status"]
        run = [s for s in stages if s["position"] == worker["position"]]
        child = finished if state != "failed" else [*finished[:3], "clip"]
        driver = ["video_duration", "clip"]
        if state != "failed":
            driver.append("qa_generate")
            if state == "completed":
                driver.append("training_export")
            driver.append("dataset_build")
        driver.append("course_run")
        require(
            [(r["layer"], r["stage"]) for r in run]
            == [("worker", k) for k in child] + [("driver", k) for k in driver],
            "Missing or unexpected stage",
        )
        for s in run:
            failed = (
                state == "failed"
                and s["stage"] in ("track_video", "clip", "course_run")
            ) or (state == "true_zero" and s["stage"] == "course_run")
            require(
                s["status"] == ("failed" if failed else "completed")
                and s["scope"] == worker["scope"]
                and 0 <= float(s["seconds"]) <= float(worker["worker_seconds"]) + 2,
                "Wrong stage context, time or outcome",
            )
        require(
            isclose(
                float(run[2]["seconds"]), float(worker["tracking_s"]), abs_tol=0.002
            )
            and isclose(
                float(run[-1]["seconds"]), float(worker["profile_s"]), abs_tol=0.002
            ),
            "Inconsistent stage duration",
        )


def union_summary(parts, result):
    require(
        total(parts, "sessions") == integer(result["sessions"])
        and total(parts, "distinct_pages_within_sessions")
        == integer(result["distinct_pages_within_sessions"])
        and isclose(
            sum(float(x["session_sum_s"]) for x in parts),
            float(result["session_sum_s"]),
            abs_tol=0.04,
        )
        and max(float(x["observed_union_s"]) for x in parts) - 0.01
        <= float(result["observed_union_s"])
        <= sum(float(x["observed_union_s"]) for x in parts) + 0.04,
        "Viewing time or page count",
    )


def session_grid(visual):
    phases = ("eight", "film", "technical", "regions", "all")
    table = {(r["scope"], r["stage"]): r for r in visual}
    require(
        set(table) == {(s, t) for s in (*BOTH, "all") for t in phases}
        and len(visual) == len(table),
        "Session coverage",
    )
    for scope in (*BOTH, "all"):
        parts = [table[scope, k] for k in phases[:-1]]
        overall = table[scope, "all"]
        union_summary(parts, overall)
        require(
            all(
                integer(v["contexts"])
                == integer(v["sessions"])
                <= integer(v["distinct_pages_within_sessions"])
                for v in parts
            )
            and integer(overall["contexts"])
            == integer(overall["sessions"]) - integer(parts[0]["sessions"]),
            "Reader role or stage count",
        )
    for phase in phases:
        parts = [table[s, phase] for s in BOTH]
        union_summary(parts, table["all", phase])
        require(
            total(parts, "contexts") == integer(table["all", phase]["contexts"]),
            "Reader context count across scopes",
        )


def resource_check(root, data):
    workers = records(root, "workers.csv")
    stages = records(root, "stages.csv")
    visual = records(root, "visual.csv")
    replay = records(root, "replay.csv")
    source_receipts(
        workers,
        replay,
        records(root, "method-grid.csv"),
        records(root, "production-grid.csv"),
        data["supply"]["registered"],
    )
    chronology(workers, stages)
    allocator(workers, stages, data["resources"]["allocator_stage_counts"])
    session_grid(visual)
    require(len({v["position"] for v in workers}) == len(workers), "Duplicate worker")
    require(
        Counter(
            v["position"]
            for v in stages
            if v["stage"] == "course_run" and v["layer"] == "driver"
        )
        == Counter(v["position"] for v in workers),
        "Worker timing coverage",
    )
    for v in workers:
        if v["status"] == "failed":
            require(
                v["valid"] == "" and all(v[t] == "" for t in TASKS),
                "Failure counted as zero",
            )
        else:
            require(
                integer(v["valid"]) == sum(integer(v[t]) for t in TASKS)
                and (integer(v["valid"]) == 0) == (v["status"] == "true_zero"),
                "Worker yield",
            )
    for scope in BOTH:
        w = [v for v in workers if v["scope"] == scope]
        checked = [v for v in w if v["status"] != "failed"]
        summary = data["resources"][scope]
        require(
            Counter(v["status"] for v in w) == summary["states"]
            and total(checked, "valid") == summary["generated"]
            and summary["device_peak_MiB"]
            == max(integer(v["sampled_device_MiB"]) for v in w)
            and isclose(
                summary["runtime_sum_s"],
                sum(float(v["worker_seconds"]) for v in w),
                abs_tol=0.02,
            )
            and 0 < summary["observed_union_s"] <= summary["runtime_sum_s"] + 0.02,
            "Resource totals",
        )
    require(
        len({v["position"] for v in replay})
        == len(replay)
        == data["supply"]["registered"]
        and total(replay, "candidates") == data["production"]["parent_counts"]["rows"],
        "Source replay",
    )
    for v in replay:
        if v["status"] in ("completed", "zero"):
            require(
                integer(v["retained"]) == integer(v["native_total"])
                and integer(v["replay_cap"]) == max(1, integer(v["native_total"])),
                "CPU replay loss",
            )
    require(
        len(visual) == 15 and len({(v["scope"], v["stage"]) for v in visual}) == 15,
        "View coverage",
    )
    for row in visual:
        require(
            0 <= float(row["observed_union_s"]) <= float(row["session_sum_s"]) + 0.01,
            "Parallel time counted twice",
        )
    for scope in (*BOTH, "all"):
        parts = {r["stage"]: r for r in visual if r["scope"] == scope}
        require(
            parts["eight"]["sessions"] == parts["film"]["sessions"]
            and integer(parts["eight"]["sessions"])
            == 2 * integer(parts["technical"]["sessions"])
            and total([r for k, r in parts.items() if k != "all"], "sessions")
            == integer(parts["all"]["sessions"]),
            "Incomplete viewing sessions",
        )


def transition(row):
    n = integer(row["items"])
    for stage in ("eight", "film"):
        require(
            sum(integer(row[stage + "_" + k]) for k in "AXUP") == n,
            "State partition",
        )
    changes = (
        "same_supported",
        "different_supported",
        "new_from_uncertain",
        "lost_to_uncertain",
        "both_uncertain",
        "involves_defect",
        "incomplete",
    )
    require(sum(integer(row[k]) for k in changes) == n, "Transition partition")
    x = {k: integer(row[k]) for k in changes}
    firm = x["same_supported"] + x["different_supported"]
    require(
        firm + x["lost_to_uncertain"] <= integer(row["eight_A"])
        and firm + x["new_from_uncertain"] <= integer(row["film_A"])
        and x["new_from_uncertain"] + x["both_uncertain"] <= integer(row["eight_U"])
        and x["lost_to_uncertain"] + x["both_uncertain"] <= integer(row["film_U"])
        and x["involves_defect"] <= integer(row["eight_X"]) + integer(row["film_X"])
        and max(integer(row["eight_X"]), integer(row["film_X"]))
        <= x["involves_defect"] + x["incomplete"]
        and max(integer(row["eight_P"]), integer(row["film_P"]))
        <= x["incomplete"]
        <= integer(row["eight_P"]) + integer(row["film_P"]),
        "Transition incompatible with original states",
    )


def support_checks(root, method, prod):
    transitions = records(root, "transitions.csv")
    support = records(root, "support.csv")
    disposition = records(root, "disposition.csv")
    pairs = ("primary", "independent")
    strata = {
        "method": ("control", "matched_only"),
        "production": ("round_1", "round_2", "risk"),
    }
    grid = {(s, k, t) for s in BOTH for k in strata[s] for t in TASKS}
    reads = {(v["scope"], v["stratum"], v["task"], v["reader"]): v for v in transitions}
    require(
        len(grid) == len(support)
        and grid == {(r["scope"], r["stratum"], r["task"]) for r in support}
        and len(reads) == len(transitions)
        and set(reads) == {(*x, role) for x in grid for role in pairs},
        "Missing review stratum",
    )
    for row in support:
        n = integer(row["items"])
        x = {
            k: integer(v)
            for k, v in row.items()
            if k not in {"scope", "stratum", "task"}
        }
        for role in pairs:
            view = reads[row["scope"], row["stratum"], row["task"], role]
            transition(view)
            require(
                integer(view["items"]) == n
                and x[role + "_same"] == integer(view["same_supported"]),
                "Unpaired reader coverage",
            )
        require(
            n == sum(x[k] for k in CODES) == x["tech_A"] + x["tech_X"] + x["tech_U"]
            and x["K"] <= x["both_K"] <= x["first_K"] <= x["primary_same"] <= n
            and x["both_K"] <= x["tech_A"]
            and x["both_K"]
            <= x["same_all_four"]
            <= min(x["primary_same"], x["independent_same"])
            and x["X_other_same_defect"] <= x["X"] <= x["tech_X"]
            and x["motion_confirmed"] <= x["motion_checked"] <= n
            and x["strict"] + x["held_K"] <= x["K"]
            and x["wording_only"] <= n
            and x["T1_no_scale"] == (n if row["task"] == "T1" else 0),
            "Inconsistent confirmation stages",
        )
        if row["scope"] == "method":
            require(
                x["strict"] == x["held_K"] == 0,
                "Method evidence must stay out of production",
            )
        if row["scope"] == "production":
            require(x["strict"] + x["held_K"] == x["K"], "Unreconciled parent K")
        if row["task"] == "T1":
            require(x["K"] + x["C"] == 0, "Metric scale missing")
        if row["task"] == "T3":
            require(x["motion_confirmed"] == x["K"] + x["C"], "Endpoint checks missing")
        else:
            require(x["motion_checked"] == 0, "Unexpected localization")
    for scope, summary in (
        ("method", method["screen"]),
        ("production", prod["parent_counts"]),
    ):
        rows = [r for r in support if r["scope"] == scope]
        require(total(rows, "items") == summary["covered"], "Audit size")
        agreement(rows, summary, ("K", "C", "X", "U"))
        if scope == "production":
            for k in strata[scope]:
                part = [r for r in rows if r["stratum"] == k]
                require(
                    total(part, "items") == prod["audit"][k]["rows"], "Audit stratum"
                )
                agreement(part, prod["audit"][k], CODES)
    disposition_check(disposition, prod)


def disposition_check(disposition, prod):
    classes = ("strict", "graded", "withheld", "all")
    groups = {(r["task"], r["disposition"]): r for r in disposition}
    require(
        len(groups) == len(disposition)
        and set(groups) == {(t, k) for t in (*TASKS, "all") for k in classes},
        "Disposition grid",
    )
    additive = ("rows", *CODES, *GRADES)
    for t in (*TASKS, "all"):
        rows = [groups[t, k] for k in classes[:-1]]
        overall = groups[t, "all"]
        for r in [*rows, overall]:
            partition(r)
            require(
                integer(r["rows"]) == sum(integer(r[k]) for k in GRADES),
                "Eligibility grade mismatch",
            )
            n = integer(r["rows"])
            sources, units, components = (
                integer(r[k]) for k in ("sources", "units", "groups")
            )
            require(
                sources <= min(units, components)
                and (sources > 0) == (n > 0),
                "Disposition sources and evidence counts",
            )
        strict, graded, _ = rows
        require(
            integer(strict["K"]) == integer(strict["rows"])
            and integer(graded["K"]) == 0,
            "Disposition outcomes",
        )
        agreement(rows, overall, (*additive, "reviewed"))
        for key in ("groups", "units", "sources"):
            require(
                max(integer(r[key]) for r in rows)
                <= integer(overall[key]) <= total(rows, key),
                "Disposition union count",
            )
        reference = prod["parent_counts"] if t == "all" else prod["tasked"][t]
        agreement([overall], reference, (*additive, "groups", "units"))
        require(
            integer(overall["reviewed"]) == integer(reference["covered"])
            and integer(strict["rows"]) == integer(reference["strict"]),
            "Release mismatch",
        )
    for disposition_class in classes:
        rows = [groups[t, disposition_class] for t in TASKS]
        overall = groups["all", disposition_class]
        # Components and units include a task key. A source can occur in several tasks.
        agreement(rows, overall, (*additive, "reviewed", "groups", "units"))
        require(
            max(integer(r["sources"]) for r in rows)
            <= integer(overall["sources"]) <= total(rows, "sources"),
            "Disposition source union",
        )
    require(
        integer(groups["all", "withheld"]["rows"]) == integer(prod["held_candidates"])
        and integer(groups["all", "withheld"]["groups"])
        <= integer(prod["held_groups"]) <= integer(prod["parent_counts"]["groups"]),
        "Hold totals",
    )
    release_counts(prod, integer(groups["all", "strict"]["units"]))


def release_counts(prod, parent_strict_units):
    parents = prod["parent_counts"]
    parent_strict = integer(parents["strict"])
    variants = integer(prod["variants"])
    variant_k = integer(prod["variant_K"])
    variant_strict = integer(prod["variant_strict"])
    strict_all = integer(prod["strict_all"])
    strict_units = integer(prod["strict_units"])
    require(
        variant_strict <= variant_k <= variants <= integer(parents["covered"])
        and variant_strict <= integer(parents["X"])
        and parent_strict <= integer(parents["K"])
        and strict_all == parent_strict + variant_strict
        and integer(prod["individual_clearances"]) <= strict_all,
        "Variant or strict release counts",
    )
    require(
        parent_strict_units
        <= strict_units
        <= min(
            strict_all, parent_strict_units + variant_strict, integer(parents["units"]),
        )
        and (strict_units > 0) == (strict_all > 0)
        and integer(prod["pilot"]) == min(999, strict_units)
        and integer(prod["gap"]) == max(0, 1000 - strict_units),
        "Pilot unit count or gap",
    )


def risk_row(row, grades):
    """Grade B contains all flagged rows and the remaining unknown-only rows."""
    count = integer(row["rows"])
    flags = integer(row["flagged"])
    edge_only = integer(row["edge_only"])
    signals = (
        "edge",
        "small_mask",
        "mask_overlap",
        "depth_tail",
        "nonpositive",
        "lost_margin",
        "changed_decision",
        "tracking_gap",
    )
    values = [integer(row[k]) for k in signals]
    require(
        len(grades) == 3
        and {r["grade"] for r in grades} == set("ABC")
        and total(grades, "rows") == count,
        "Risk and grade populations differ",
    )
    counts = {r["grade"]: integer(r["rows"]) for r in grades}
    require(
        flags + integer(row["unknown"]) == counts["B"]
        and integer(row["timed"]) == counts["A"] + counts["B"]
        and edge_only <= values[0] <= flags
        and max(values[1:]) <= flags - edge_only <= sum(values[1:])
        and max(values) <= flags <= sum(values),
        "Risk flags inconsistent with grades",
    )


def audit_linkage(root, prod):
    risk = records(root, "risk.csv")
    grades = records(root, "grades.csv")
    support = records(root, "support.csv")
    audit = records(root, "audit.csv")
    ledger = records(root, "production-grid.csv")
    eligibility = records(root, "disposition.csv")
    require(
        len(risk) == len(BOTH) * len(TASKS)
        and {(r["scope"], r["task"]) for r in risk}
        == {(s, t) for s in BOTH for t in TASKS},
        "Missing risk cell",
    )
    batches = range(1, (prod["positions"] + 4) // 5 + 1)
    require(
        {(integer(r["batch"]), r["task"]) for r in audit}
        == {(b, t) for b in batches for t in TASKS}
        and len(audit) == len(batches) * len(TASKS),
        "Missing audit cell",
    )
    for r in audit:
        cells = [
            x
            for x in ledger
            if (int(x["position"][1:]) - 1) // 5 + 1 == integer(r["batch"])
            and x["task"] == r["task"]
        ]
        require(
            total(cells, "units") == integer(r["units"])
            and integer(r["risk_available"])
            <= integer(r["units"]) - integer(r["general"]),
            "Audit source or eligible unit count",
        )
    for row in risk:
        scope, task = row["scope"], row["task"]
        sub = [r for r in grades if (r["scope"], r["task"]) == (scope, task)]
        votes = [r for r in support if (r["scope"], r["task"]) == (scope, task)]
        risk_row(row, sub)
        require(
            total(sub, "reviewed") == total(votes, "items")
            and all(total(sub, k) == total(votes, k) for k in "KCXU"),
            "Task-level support or reviewed count",
        )
        if scope == "production":
            units = [r for r in audit if r["task"] == task]
            available = [integer(r["units"]) for r in units]
            expected_draws = {
                "round_1": sum(u >= 1 for u in available),
                "round_2": sum(u >= 2 for u in available),
                "risk": total(units, "risk"),
            }
            release = {r["disposition"]: r for r in eligibility if r["task"] == task}
            require(
                {v["stratum"]: integer(v["items"]) for v in votes} == expected_draws
                and integer(release["strict"]["rows"]) == total(votes, "strict")
                and integer(release["withheld"]["K"]) == total(votes, "held_K")
                and integer(release["graded"]["K"]) == 0
                and total(votes, "strict") == prod["tasked"][task]["strict"]
                and total(votes, "items") == prod["tasked"][task]["covered"]
                and all(total(sub, k) == prod["tasked"][task][k] for k in CODES),
                "Task audit draws or release differ",
            )


def evidence_states(root, data):
    method = data["method"]
    policies = method["selection"]
    bounds = {"S1-S0", "S2-S1"}
    arms = method["paired"]
    require(
        set(arms["arms"]) == {"M0", "M1", "M2"}
        and set(arms["contrasts"]) == {"M1-M0", "M2-M0", "M2-M1"}
        and set(policies["by_task"]) == set(TASKS)
        and set(policies["decisions"]) == bounds
        and set(method["capacity"]) == {*TASKS, "all"},
        "Missing registered comparison",
    )
    source_rows = records(root, "opportunities.csv")
    workers = records(root, "workers.csv")
    method_workers = {r["position"]: r for r in workers if r["scope"] == "method"}
    require(
        {r["position"] for r in source_rows} == set(method_workers),
        "Unknown opportunity position",
    )
    seconds = [float(data["resources"][s]["observed_union_s"]) for s in BOTH]
    require(
        max(seconds) - 0.01
        <= float(data["resources"]["window_union_s"])
        <= sum(seconds) + 0.01,
        "Global worker interval bounds",
    )
    require(set(data["concentration"]) == set(BOTH), "Concentration scope")
    for scope, path, count in [
        ("method", "method-grid.csv", "selected"),
        ("production", "production-grid.csv", "rows"),
    ]:
        raw = records(root, path)
        tasks = data["concentration"][scope]
        require(set(tasks) == set(TASKS), "Concentration tasks")
        for task, totals in tasks.items():
            buckets = [
                integer(r[count])
                for r in raw
                if r["task"] == task and r["status"] != "unavailable"
            ]
            size = sum(buckets)
            source = {
                "largest": max(buckets, default=0),
                "categories": sum(k > 0 for k in buckets),
                "concentration": round(sum(n * n for n in buckets) / (size * size), 6)
                if size
                else None,
            }
            require(
                totals["rows"] == size and totals["source"] == source,
                "Source concentration",
            )
            answers = totals["answer"]
            n = integer(answers["categories"])
            peak = integer(answers["largest"])
            require(
                (n == peak == 0 and answers["concentration"] is None)
                if not size
                else (
                    1 <= n <= size
                    and peak + n - 1 <= size <= peak * n
                    and 1 / n - 1e-6
                    <= float(answers["concentration"])
                    <= peak / size + 1e-6
                ),
                "Answer concentration bounds",
            )
    for row in source_rows:
        w = method_workers[row["position"]]
        require(
            row["valid"] == w["valid"]
            and (row["status"] == "unavailable") == (w["status"] == "failed"),
            "Opportunity registration",
        )
    lost = sum(v["status"] == "failed" for v in method_workers.values())
    require(
        arms["registered_positions"] == 6
        and arms["positions_without_source"] == lost
        and arms["all_sources_available"] is (lost == 0)
        and arms["bound_scope"] == "selected_rows_only"
        and Counter(r["status"] for r in records(root, "replay.csv"))
        == data["production"]["status"],
        "Method coverage or production eligibility",
    )
    for task, group in [("all", policies["overall"]), *policies["by_task"].items()]:
        require(
            set(group["bounds"]) == bounds
            and set(group["strategies"]) == set(POLICIES),
            "Missing strategy",
        )
        cells = method["capacity"][task]["matched"]
        for name, selection in group["strategies"].items():
            require(
                selection["rows"]
                == selection["distinct_units"]
                == cells["strategies"][name]["n"],
                "Matched counts",
            )
        for name, estimate in group["bounds"].items():
            new, old = name.split("-")
            pair = cells["pairs"][old + "_" + new]
            require(
                pair["intersection"] == estimate["shared_rows"]
                and pair["left_only"] == estimate["lost_rows"]
                and pair["right_only"] == estimate["gained_rows"],
                "Shared evidence counts",
            )
    overall = policies["overall"]
    for name, d in policies["decisions"].items():
        new, old = name.split("-")
        a, b = [overall["strategies"][k]["ratings"] for k in (old, new)]
        delta = overall["bounds"][name]
        different = delta["gained_rows"] > 0
        complete = lost == 0 and not any(z[k] for z in (a, b) for k in ("P", "U"))
        positive = integer(d["positive_blocks"])
        signal = delta["lower"] > 0 and positive >= 2 and b["X"] <= a["X"]
        expected = (
            "capacity_only"
            if not different
            else "incomplete"
            if not complete
            else "signal"
            if signal
            else "no_signal"
        )
        require(
            d["different"] is different
            and d["determinate"] is complete
            and d["status"] == expected
            and positive <= 5,
            "Selection decision",
        )
    for section in method["capacity"].values():
        for tier in STEPS:
            card = section[tier]
            require(
                set(card["strategies"]) == set(POLICIES)
                and set(card["pairs"]) == {"S0_S1", "S0_S2", "S1_S2"},
                "Incomplete overlap",
            )
            for pair in card["pairs"].values():
                union = integer(pair["union"])
                common = integer(pair["intersection"])
                require(
                    common <= union
                    and (
                        isclose(pair["jaccard"], common / union)
                        if union
                        else pair["jaccard"] is None
                    ),
                    "Jaccard denominator",
                )


def method_totals(method, timing_pass):
    paired = method["paired"]["arms"]
    screen = method["screen"]
    for arm in paired.values():
        require(
            arm == paired["M0"]
            and arm["ratings"] == {k: screen[k] for k in CODES}
            and arm["rows"] == screen["rows"]
            and arm["distinct_units"] == screen["units"]
            and arm["timing_pass_rows"] == screen["timed"]
            and arm["timing_pass_units"] == integer(timing_pass["units"])
            and screen["strict"] == 0,
            "Method arm and screen totals",
        )
    selection = method["selection"]
    for s in POLICIES:
        overall = selection["overall"]["strategies"][s]
        parts = [selection["by_task"][t]["strategies"][s] for t in TASKS]
        agreement(parts, overall, ARM_COUNTS)
        agreement([r["ratings"] for r in parts], overall["ratings"], CODES)
    for pair, overall in selection["overall"]["bounds"].items():
        parts = [selection["by_task"][t]["bounds"][pair] for t in TASKS]
        agreement(parts, overall, BOUND_COUNTS)
        require(
            all(sum(r[k] for r in parts) == overall[k] for k in SIGNED_BOUNDS),
            "Additive support bounds differ",
        )


def coverage_totals(coverage, times, grades, summary):
    require(set(coverage) == {"pass", "outside"}, "Timing coverage keys")
    grade_counts = {
        grade: total([r for r in grades if r["grade"] == grade], "rows")
        for grade in "ABC"
    }
    for time in times:
        condition = time["condition"]
        part = coverage[condition]
        partition(part)
        require(
            all(
                integer(time[k]) == integer(part[k])
                for k in ("rows", "units", "groups", *CODES)
            )
            and integer(time["reviewed"]) == integer(part["covered"]),
            "Timing outcome counts",
        )
        for grade, key in zip("ABC", GRADES, strict=True):
            belongs = (grade in "AB") == (condition == "pass")
            require(
                integer(part[key]) == (grade_counts[grade] if belongs else 0),
                "Timing coverage grades",
            )
        require(
            integer(part["timed"])
            == (integer(part["rows"]) if condition == "pass" else 0)
            and integer(part["strict"]) <= integer(part["K"]),
            "Timing coverage eligibility",
        )
    agreement(
        list(coverage.values()), summary, ("rows", "covered", "timed", "strict", *GRADES, *CODES)
    )


def allocator(workers, stages, report):
    counts = Counter(r["CUDA_measurement"] for r in stages)
    require(
        set(report) == {"measured", "unmeasured", "error"}
        and counts == Counter(report),
        "Allocator stage coverage",
    )
    for sample in stages:
        state = sample["CUDA_measurement"]
        a = sample["CUDA_peak_allocated_MiB"]
        r = sample["CUDA_peak_reserved_MiB"]
        require(
            (0 <= float(a) <= float(r)) if state == "measured" else (a == r == ""),
            "Unmeasured peaks must remain blank",
        )
    for worker in workers:
        group = [
            r
            for r in stages
            if r["position"] == worker["position"]
            and r["layer"] == "worker"
            and r["CUDA_measurement"] == "measured"
        ]
        for k in ("CUDA_peak_allocated_MiB", "CUDA_peak_reserved_MiB"):
            require(
                isclose(
                    float(worker[k]), max(float(z[k]) for z in group), abs_tol=0.006
                )
                if group
                else worker[k] == "",
                "Worker allocator peak",
            )


def verify(root):
    root = Path(root)
    hashes(root)
    data = json.loads((root / "aggregate.json").read_text(encoding="utf-8"))
    require(data["schema"] == "r17-aggregate-v1", "Schema")
    supply, method, prod = data["supply"], data["method"], data["production"]
    require(
        supply["archive"] == 160
        and supply["associated"] == 73
        and supply["reserved"] == 5
        and supply["method"] == 6
        and supply["candidates"] == 62
        and supply["candidates"] == supply["registered"] + supply["remaining"]
        and supply["registered"] == prod["positions"],
        "Allocation",
    )
    supply_check(
        records(root, "intake.csv"),
        records(root, "opportunities.csv"),
        records(root, "backend.csv"),
        supply,
        method,
    )
    resource_check(root, data)
    support_checks(root, method, prod)
    audit_linkage(root, prod)
    evidence_states(root, data)
    done = method_grid(records(root, "method-grid.csv"), method["capacity"])
    paired = method["paired"]
    require(
        done == 4 * (6 - paired["positions_without_source"]),
        "Unavailable source coverage",
    )
    contrast(paired, "arms", "contrasts")
    selection = method["selection"]
    for group in [selection["overall"], *selection["by_task"].values()]:
        contrast(group, "strategies", "bounds")
    grades = records(root, "grades.csv")
    timing = records(root, "timing.csv")
    motion = records(root, "motion.csv")
    for row in grades + timing + motion:
        partition(row)
    for scope, summary in (
        ("method", method["screen"]),
        ("production", prod["parent_counts"]),
    ):
        partition(summary)
        g = [r for r in grades if r["scope"] == scope]
        m = [r for r in motion if r["scope"] == scope]
        times = [r for r in timing if r["scope"] == scope]
        require(
            len(g) == 12
            and {(r["task"], r["grade"]) for r in g}
            == {(t, x) for t in TASKS for x in "ABC"},
            "Missing grade cell",
        )
        require(
            len(m) == 3 and {r["layer"] for r in m} == {"0", "1", "2plus"},
            "Motion layers",
        )
        require(
            len(times) == 2 and {r["condition"] for r in times} == {"pass", "outside"},
            "Timing cross-tab",
        )
        for time in times:
            matching = [
                r for r in g if (r["grade"] in "AB") == (time["condition"] == "pass")
            ]
            agreement(matching, time, ("rows", "reviewed", *CODES))
        if scope == "production" or "by_coverage" in data[scope]:
            coverage_totals(data[scope]["by_coverage"], times, g, summary)
        if scope == "method":
            method_totals(method, next(r for r in times if r["condition"] == "pass"))
        common = [r for r in g if r["task"] == "T3" and r["grade"] in "AB"]
        dense = next(r for r in m if r["layer"] == "2plus")
        agreement(common, dense, ("rows", "reviewed", *CODES))
        for table in (g, times):
            agreement(table, summary, ("rows", *CODES))
        require(
            sum(integer(r["rows"]) for r in times if r["condition"] == "pass")
            == summary["timed"]
            == summary["A"] + summary["B"],
            "Timing pass",
        )
        for grade, key in zip("ABC", ("A", "B", "C_grade"), strict=True):
            require(
                total([r for r in g if r["grade"] == grade], "rows") == summary[key],
                "Grade count",
            )
        for k in ("rows", *CODES):
            require(
                total(m, k) == total([r for r in g if r["task"] == "T3"], k),
                "Motion count",
            )
        for r in m:
            require(
                sum(
                    integer(r[k])
                    for k in (
                        "continuous",
                        "interrupted",
                        "unknown",
                        "boundary",
                        "no_pair",
                    )
                )
                == integer(r["rows"])
                and integer(r["no_recorded_rival"])
                <= integer(r["exact_anchor"])
                <= integer(r["rows"]),
                "Motion evidence denominators",
            )
    grid = records(root, "production-grid.csv")
    require(
        len(grid)
        == len({(r["task"], r["position"]) for r in grid})
        == 4 * prod["positions"],
        "Production allocation",
    )
    for row in grid:
        if row["status"] in ("failed", "excluded"):
            require(
                row["valid"] == "" and integer(row["rows"]) == 0,
                "Failure treated as zero",
            )
        else:
            require(
                integer(row["valid"])
                == sum(integer(row[k]) for k in ("rows", "duplicates", "quarantined")),
                "Production flow",
            )
    parents = prod["parent_counts"]
    require(
        prod["raw"] == parents["rows"] + prod["duplicates"] + prod["quarantine"],
        "Cleaning",
    )
    agreement(grid, parents, ("rows", "units", "groups", "timed", "A", "B", "C_grade"))
    agreement(
        list(prod["tasked"].values()),
        parents,
        ("rows", "units", "groups", "timed", "covered", "strict", *GRADES, *CODES),
    )
    for r in prod["tasked"].values():
        partition(r)
    for r in prod["audit"].values():
        partition(r)
    audit = records(root, "audit.csv")
    require(len(audit) == 4 * ((prod["positions"] + 4) // 5), "Audit allocation")
    for row in audit:
        require(
            integer(row["general"])
            == min(2, integer(row["units"]))
            == 2 - integer(row["general_deficit"])
            and integer(row["risk"])
            == min(1, integer(row["risk_available"]))
            == 1 - integer(row["risk_deficit"]),
            "Audit draw",
        )
    require(
        total(audit, "general")
        == prod["audit"]["round_1"]["rows"] + prod["audit"]["round_2"]["rows"]
        and total(audit, "risk") == prod["audit"]["risk"]["rows"]
        and total(audit, "risk") + total(audit, "general") == parents["covered"],
        "Audit obligations",
    )
    return {
        "ready_for_formal_training": False,
        "reviewed_parents": parents["covered"],
        "graded_parents": parents["rows"],
        "pilot": prod["pilot"],
        "gap_to_1000": prod["gap"],
    }


if __name__ == "__main__":
    print(json.dumps(verify(sys.argv[1]), sort_keys=True))
