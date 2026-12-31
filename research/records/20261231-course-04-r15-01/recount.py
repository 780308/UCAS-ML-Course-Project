"""Verify portable aggregate identities. Uses the standard library and no experiment media."""

import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
TASKS = ("T1", "T2", "T3", "T4")
SCOPES = ("M0", "M2", "shared", "lost", "new")


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def data(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))


def rows(name):
    with (BASE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def checksums():
    found = set()
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        code, space, name = line.partition("  ")
        ensure(
            space
            and re.fullmatch("[0-9a-f]{64}", code)
            and re.fullmatch("[a-zA-Z0-9_.-]+", name)
            and name not in found
            and name != "SHA256SUMS",
            "Invalid checksum entry",
        )
        path = BASE / name
        ensure(
            path.is_file()
            and not path.is_symlink()
            and hashlib.sha256(path.read_bytes()).hexdigest() == code,
            "Changed " + name,
        )
        found.add(name)
    wanted = {x.name for x in BASE.iterdir() if x.is_file() and x.name != "SHA256SUMS"}
    ensure(found == wanted, "Unaccounted or missing artifact")
    return len(found)


def supply():
    s = data("supply.json")
    total = sum(s["source_decisions"].values())
    n = s["training_side_related_candidates"]
    ensure(
        total == s["archive_member_digests_verified"] == 160
        and total * (total - 1) // 2 == s["screen_internal_pairs"],
        "Archive universe",
    )
    ensure(n == s["source_decisions"]["related_candidate"] == 73, "Candidate flow")
    blocks = s["anonymous_training_side_blocks"]
    ensure(
        len(blocks) == len({b["block"] for b in blocks}) == 5
        and all(
            b["method"] > 0
            and b["pilot"] == 1
            and b["candidates"] >= b["method"] + b["pilot"]
            for b in blocks
        ),
        "Block spread",
    )
    ensure(
        sum(b["candidates"] for b in blocks) == n
        and sum(b["method"] for b in blocks) == s["method_reserved"] == 6
        and sum(b["pilot"] for b in blocks) == s["pilot_reserved"] == 5
        and n
        == s["method_reserved"]
        + s["pilot_reserved"]
        + s["unallocated_related_candidates"],
        "Allocation",
    )
    ensure(
        s["formal_eligible_clip_count"] is None
        and s["formal_training_release"] == 0
        and s["verified_independent_groups"] == 0,
        "Unverified formal supply",
    )
    pos = rows("pilot.csv")
    ensure(
        [int(x["slot"]) for x in pos] == [1, 2, 3, 4, 5]
        and all(
            x["outcome"] == "not_started"
            and x["reason"] == "blocked_by_strict_control"
            and all(x[t] == "" for t in ("valid", "selected", "timed", "timed_units"))
            for x in pos
        ),
        "Missing quantities cannot become zeros",
    )
    return {
        "screened": total,
        "related": n,
        "method_reserved": 6,
        "pilot_unstarted": 5,
        "unallocated": s["unallocated_related_candidates"],
    }


def endpoints():
    e = data("endpoints.json")
    points = e["points"]
    ensure(
        set(points) == {"0", "256", "320", "384"}
        and e["distinct_pairs"] == len(e["pairs"]) == 2,
        "Endpoint scope",
    )
    for frame, d in points.items():
        ensure(
            sum(d[t] for t in ("hit", "miss", "abstain", "unavailable"))
            == d["readers"]
            == 2,
            "Coverage",
        )
        if int(frame) % 3:
            ensure(
                d["exact_mask_pixels"] is None and d["exact_mask_clicks"] is None,
                "Off-grid mask",
            )
        else:
            ensure(
                0 < d["interior_pixels"] <= d["exact_mask_pixels"]
                and d["hit"] <= d["exact_mask_clicks"] <= 2,
                "Same-frame support",
            )
    for ends, v in e["pairs"].items():
        a, b = ends.split("-")
        ensure(
            v["both_hits_and_same"]
            <= min(points[a]["hit"], points[b]["hit"], v["same_reports"])
            and (v["both_hits_and_same"] == 2) == v["joint"],
            "Pair consistency",
        )
    return {
        "strict_hits_by_frame": {k: d["hit"] for k, d in points.items()},
        "joint_pairs": sum(v["joint"] for v in e["pairs"].values()),
    }


def control():
    z = data("control.json")
    ensure(
        not z["strict_control"] and not z["pilot_admitted"] and z["promotions"] == 0,
        "Control gate",
    )
    ensure(
        all(v["changed"] == (30 if k == "pose" else 0) for k, v in z["files"].items())
        and z["changed_cameras"] == 30
        and z["masked_centroids_reproduced_exactly"] == [262, 262],
        "Geometry comparison",
    )
    tasks = z["tasks"]
    ensure(
        set(tasks) == set(TASKS)
        and all(
            t["new"]
            == t["lost"]
            == t["changed"]["question"]
            == t["changed"]["options"]
            == t["changed"]["answer"]
            == 0
            and t["matched"] == t["changed"]["id"]
            for t in tasks.values()
        ),
        "Control alignment",
    )
    ensure(
        sum(t["matched"] for t in tasks.values()) == z["positions_changed"] == 21
        and tasks["T3"]["changed"]["metadata"] == 14
        and z["train_row_multiset_equal"]
        and not z["train_order_equal"],
        "Control order",
    )
    jobs = rows("resources.csv")
    ensure(
        [int(x["exit"]) for x in jobs] == [1, 0, 0]
        and all(
            int(x["release_free_mib"]) > 23500
            and (
                datetime.fromisoformat(x["end_local"])
                - datetime.fromisoformat(x["start_local"])
            ).total_seconds()
            == int(x["driver_s"])
            for x in jobs
        ),
        "Job receipts",
    )
    stages = rows("stages.csv")
    ensure(
        len(stages) == 39 and all(float(x["seconds"]) >= 0 for x in stages),
        "Stage inventory",
    )
    workers = data("workers.json")
    for name, v in workers.items():
        ensure(
            v["grid_points"] == 1200
            and v["passes"] == 13
            and v["technical"]["tracking_frames"] == 150
            and v["technical"]["geometry_frames"] == 30,
            "Worker grid",
        )
        ensure(
            v["promotions"] == int(name == "V03 recovery")
            and all(v["valid"][k] == v["selected"][k]["rows"] for k in TASKS),
            "Worker counts",
        )
    return {
        "matched": 21,
        "changed_answers": 0,
        "changed_ids": 21,
        "control_accepted": False,
    }


def method():
    m = data("method.json")
    flow = rows("flow.csv")
    ensure(
        len(flow) == len({(x["scope"], x["task"]) for x in flow}) == 20,
        "Full flow required",
    )
    scope_data = data("scope.json")
    table = m["flow"]
    for row in flow:
        scope, t = row["scope"], row["task"]
        ensure(scope in SCOPES and t in TASKS, "Unknown arm or task")
        v = table[scope][t]
        ensure(
            int(row["valid"]) == int(row["selected"]) == v["rows"]
            and all(int(row[k]) == v[k] for k in ("distinct", "timed", "timed_units"))
            and 0 <= v["timed_units"] <= v["timed"] <= v["distinct"] <= v["rows"],
            "QA grain",
        )
    for arm, side in [("M0", "lost"), ("M2", "new")]:
        for task in TASKS:
            ensure(
                table[arm][task]["rows"]
                == table["shared"][task]["rows"] + table[side][task]["rows"],
                "Raw arm identity",
            )
    ensure(
        [table["M0"][t]["rows"] for t in TASKS] == [8, 18, 3, 1]
        and sum(m["first_loss"].values())
        == sum(table["lost"][t]["rows"] for t in TASKS),
        "Reference or loss ledger",
    )
    ensure(
        sum(m["prompt_disposition"].values()) == 8
        and m["runtime"]["full_pass_requests"] == 20
        and m["device"] in ("cpu", "gpu"),
        "Verifier coverage",
    )
    lost = sum(v["rows"] for v in table["lost"].values())
    overlap = scope_data["conditions_among_lost"]
    ensure(
        scope_data["distinct_detail_panels"] == scope_data["competitor_reports"]["none"] == 20
        and scope_data["same_provisional_binding_set_as_baseline"] is True
        and scope_data["baseline_eligible_tracks"] == m["prompt_disposition"]["bound"]
        and scope_data["unresolved_suppression_bindings"] == 1
        and scope_data["unresolved_suppression_rows"] == 0
        and scope_data["P6_distinct_evidence_strings"] == 2
        and scope_data["P6_most_frequent_string_count"] == 10
        and scope_data["different_phrase_same_category_at_query_among_losses"] == lost
        and scope_data["missing_view_among_timed_losses"] == 0
        and sum(overlap.values()) == lost
        and overlap["missing_view_1_competition_1"] == m["first_loss"]["unshown_target_time"]
        and overlap["missing_view_0_competition_1"] == m["first_loss"]["competition"],
        "Post-lock overlap and scope",
    )
    for cohort, count in (("all", 20), ("P6", 11)):
        g = m["verifier"][cohort]
        x = g["model_verdicts"]
        ensure(
            g["n"] == count == sum(x.values()) == sum(g["model_entities"].values())
            and 0 <= g["bound"] <= x["compatible"]
            and 0 <= g["malformed"] <= x["abstain"],
            "Candidate ledger",
        )
    ensure(
        m["verifier"]["all"]["bound"] == m["prompt_disposition"].get("bound", 0),
        "Bindings",
    )
    return {
        scope: {
            k: sum(v[k] for v in table[scope].values())
            for k in ("rows", "distinct", "timed", "timed_units")
        }
        for scope in SCOPES
    }


def main():
    facts = {
        "files_verified": checksums(),
        "supply": supply(),
        "identity": endpoints(),
        "control": control(),
        "method": method(),
    }
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
