"""Checks for portable arithmetic and the scope of the public file manifest."""

import csv
import json
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from random import Random

import pytest
from course_r16_counts import arm_metrics, bounds
from course_r17_arithmetic import (
    contrast,
    coverage_totals,
    hashes,
    integer,
    method_grid,
    partition,
    records,
    release_counts,
)
from course_r17_capacity import compare

REPO = Path(__file__).resolve().parents[2]
DATED_RECORD = REPO / "research/records/20261231-course-04-r16-02"
CLI = REPO / "research/src/course_r17_arithmetic.py"


def aggregate_sources():
    root = os.environ.get("COURSE_R17_ARITHMETIC_FIXTURES")
    if root:
        return [Path(root) / f"aggregate-check-{suffix}" for suffix in ("b", "c")]
    if (DATED_RECORD / "aggregate.json").is_file():
        return [DATED_RECORD]
    return [pytest.param(
        None,
        id="aggregate-absent",
        marks=pytest.mark.skip(reason="Dated aggregate bundle has not been staged"),
    )]


@pytest.fixture(params=aggregate_sources(), ids=lambda path: path.name)
def sealed_aggregate(request):
    return request.param


def run_arithmetic(path):
    return subprocess.run(
        [sys.executable, "-B", str(CLI), str(path)],
        capture_output=True,
        text=True,
        check=False,
    )


def reseal(path):
    (path / "SHA256SUMS").write_text(
        "".join(
            f"{sha256(file.read_bytes()).hexdigest()}  {file.name}\n"
            for file in sorted(path.iterdir())
            if file.name != "SHA256SUMS"
        ),
        encoding="utf-8",
    )
    hashes(path)


def change_table(path, name, mutate):
    rows = records(path, name)
    mutate(rows)
    with (path / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def change_count(row, key, delta):
    previous = row[key]
    count = int(previous) + delta
    assert count >= 0
    row[key] = str(count) if isinstance(previous, str) else count


def move_rating(row, old, new):
    change_count(row, old, -1)
    change_count(row, new, 1)


def change_intake(rows):
    fields = {row["condition"]: row for row in rows}
    change_count(fields["pilot_reserved"], "count", 1)
    change_count(fields["method_reserved"], "count", -1)
    fields["verified_independent_groups"]["count"] = "10"


def change_disposition(rows):
    overall = {row["disposition"]: row for row in rows if row["task"] == "all"}
    move_rating(overall["strict"], "K", "U")
    move_rating(overall["graded"], "U", "K")


def change_opportunity(rows):
    next(row for row in rows if row["status"] == "blocked")["status"] = "accepted"


def test_cli_accepts_complete_aggregate(sealed_aggregate):
    result = run_arithmetic(sealed_aggregate)
    assert result.returncode == 0, result.stderr
    checked = json.loads(result.stdout)
    assert checked["ready_for_formal_training"] is False
    assert checked["reviewed_parents"] <= checked["graded_parents"]


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("intake", "Initial allocations"),
        ("disposition", "Disposition outcomes"),
        ("variants", "Variant or strict release counts"),
        ("coverage", "Timing outcome counts"),
        ("method_arms", "Method arm and screen totals"),
        ("uncertainty", "Uncertainty exceeds changed evidence"),
        ("matched_totals", "Additive totals differ"),
        ("opportunity", "Unknown opportunity status"),
    ],
)
def test_cli_rejects_resealed_mutation(sealed_aggregate, tmp_path, defect, message):
    path = tmp_path / "record"
    shutil.copytree(sealed_aggregate, path, copy_function=shutil.copyfile)
    if defect == "intake":
        change_table(path, "intake.csv", change_intake)
    elif defect == "disposition":
        change_table(path, "disposition.csv", change_disposition)
    elif defect == "opportunity":
        change_table(path, "opportunities.csv", change_opportunity)
    else:
        aggregate = path / "aggregate.json"
        data = json.loads(aggregate.read_text(encoding="utf-8"))
        prod, method = data["production"], data["method"]
        bounds = method["selection"]["overall"]["bounds"]
        if defect == "variants":
            parent_strict = prod["parent_counts"]["strict"]
            invented = max(1, 1000 - parent_strict)
            prod.update(
                variants=0,
                variant_K=invented,
                variant_strict=invented,
                strict_all=parent_strict + invented,
            )
        elif defect == "coverage":
            move_rating(prod["by_coverage"]["pass"], "K", "U")
        elif defect == "method_arms":
            for arm in method["paired"]["arms"].values():
                arm["ratings"]["U"] += arm["ratings"]["K"]
                arm["ratings"]["K"] = arm["K_units"] = 0
        elif defect == "uncertainty":
            estimate = bounds["S1-S0"]
            estimate["possible_gains"] = estimate["gained_rows"] + 1000
            estimate["upper"] = (
                estimate["confirmed_gains"]
                - estimate["confirmed_losses"]
                + estimate["possible_gains"]
            )
        elif defect == "matched_totals":
            # Keep totals and contrast bounds feasible while changing a task subtotal.
            tasks = method["selection"]["by_task"]
            arm = next(
                task["strategies"]["S0"]
                for task in tasks.values()
                if task["strategies"]["S0"]["timing_pass_rows"] > 0
            )
            arm["timing_pass_rows"] -= 1
            arm["timing_pass_units"] -= 1
        aggregate.write_text(json.dumps(data), encoding="utf-8")
    reseal(path)
    result = run_arithmetic(path)
    assert result.returncode != 0, result.stdout
    assert f"ValueError: {message}" in result.stderr


@pytest.mark.parametrize("strict_units", [2, 3])
def test_valid_variant_can_share_or_add_a_strict_unit(strict_units):
    prod = {
        "parent_counts": {"strict": 2, "covered": 7, "units": 5, "K": 3, "X": 2},
        "variants": 2,
        "variant_K": 2,
        "variant_strict": 1,
        "strict_all": 3,
        "strict_units": strict_units,
        "individual_clearances": 1,
        "pilot": strict_units,
        "gap": 1000 - strict_units,
    }
    release_counts(prod, 2)
    for mutation in (
        {"variants": 1},
        {"variant_K": 0},
        {"variant_strict": -1},
        {"strict_all": 4},
        {"strict_units": 4, "pilot": 4, "gap": 996},
        {"strict_units": 1, "pilot": 1, "gap": 999},
        {"individual_clearances": 4},
        {"pilot": 0},
        {"gap": 0},
    ):
        with pytest.raises(ValueError):
            release_counts(prod | mutation, 2)


def test_timing_cross_tab_allows_overlapping_evidence_units():
    common = dict(rows=1, units=1, groups=1, covered=1, C=0, X=0, P=0)
    passed = common | dict(timed=1, A=1, B=0, C_grade=0, strict=1, K=1, U=0)
    outside = common | dict(timed=0, A=0, B=0, C_grade=1, strict=0, K=0, U=1)
    coverage = {"pass": passed, "outside": outside}
    timings = [
        {k: row[k] for k in ("rows", "units", "groups", "K", "C", "X", "U", "P")}
        | {"condition": condition, "reviewed": row["covered"]}
        for condition, row in coverage.items()
    ]
    grades = [dict(grade=k, rows=n) for k, n in zip("ABC", (1, 0, 1), strict=True)]
    summary = {k: passed[k] + outside[k] for k in passed} | dict(units=1, groups=1)
    coverage_totals(coverage, timings, grades, summary)
    # Preserve overall totals and the individual partitions during the timing swap.
    altered = {"pass": passed | dict(K=0, U=1, strict=0),
               "outside": outside | dict(K=1, U=0, strict=1)}
    with pytest.raises(ValueError, match="Timing outcome counts"):
        coverage_totals(altered, timings, grades, summary)


def test_coverage_excludes_pending():
    row = {
        "rows": 12,
        "covered": 5,
        "units": 8,
        "groups": 7,
        "K": 1,
        "C": 1,
        "X": 1,
        "U": 2,
        "P": 7,
    }
    partition(row)
    with pytest.raises(ValueError):
        partition(row | {"covered": 12})
    with pytest.raises(ValueError):
        partition(row | {"groups": 13})
    with pytest.raises(ValueError):
        partition(row | {"U": 3})


@pytest.mark.parametrize("bad", [False, "-2", 0.0, "2.0", "", "two", None])
def test_reject_coercion(bad):
    with pytest.raises(ValueError):
        integer(bad)


def test_relative_manifest_is_exhaustive(tmp_path):
    x = tmp_path / "grades.csv"
    x.write_text("a,b\n0,2\n")
    pin = tmp_path / "SHA256SUMS"
    need = sha256(x.read_bytes()).hexdigest()
    pin.write_text(need + "  grades.csv\n")
    hashes(tmp_path)
    assert records(tmp_path, "grades.csv") == [{"a": "0", "b": "2"}]
    pin.write_text(need + "  ../grades.csv\n")
    with pytest.raises(ValueError):
        hashes(tmp_path)
    pin.write_text(need + "  grades.csv\n")
    shadow = tmp_path / "else.md"
    shadow.write_text("unexpected")
    with pytest.raises(ValueError):
        hashes(tmp_path)
    shadow.unlink()
    x.write_text("a,a\n0,2\n")
    with pytest.raises(ValueError):
        hashes(tmp_path)
    with pytest.raises(ValueError):
        records(tmp_path, "grades.csv")


def test_correlated_support():
    a = [
        ("shared", True, "x", False, "U"),
        ("one", True, "x", False, "K"),
        ("possible", False, "y", True, "U"),
    ]
    b = [("shared", True, "x", False, "U"), ("other", True, "z", False, "K")]
    result = {
        "arms": {"M0": arm_metrics(a), "M1": arm_metrics(b)},
        "contrasts": {"M1-M0": bounds(a, b)},
    }
    contrast(result, "arms", "contrasts")
    result["contrasts"]["M1-M0"]["upper"] += 1
    with pytest.raises(ValueError):
        contrast(result, "arms", "contrasts")


def test_contrast_accepts_reference_counts_with_shared_units():
    rng = Random(42)
    for _ in range(500):
        population = [
            (str(i), rng.choice((True, False)), str(rng.randrange(8)),
             rng.choice((False, False, True)), rng.choice("KCXUP"))
            for i in range(rng.randrange(30))
        ]
        a, b = ([row for row in population if rng.randrange(2)] for _ in range(2))
        contrast(
            {
                "arms": {"M0": arm_metrics(a), "M1": arm_metrics(b)},
                "contrasts": {"M1-M0": bounds(a, b)},
            },
            "arms", "contrasts",
        )


def test_six_positions_and_unknowns():
    cells = []
    for i in range(1, 7):
        for t in ("T1", "T2", "T3", "T4"):
            cells.append(
                dict(
                    position=f"M{i:02d}",
                    task=t,
                    status="true_zero" if i != 2 else "unavailable",
                    **{
                        k: "0" if i != 2 else ""
                        for k in [
                            "valid",
                            "selected",
                            *[
                                s + "_" + a
                                for s in ["raw", "capped", "matched"]
                                for a in ("S0", "S1", "S2")
                            ],
                        ]
                    },
                )
            )
    cap = compare([])[0]["by_task"]
    for task, x in cap.items():
        n = 4 if task == "all" else 1
        x["registered_strata"] = {"total": n * 6, "matched": 0, "unavailable": n}
    assert method_grid(cells, cap) == 20
    cells[4]["valid"] = "0"
    with pytest.raises(ValueError):
        method_grid(cells, cap)
    with pytest.raises(ValueError):
        method_grid(cells[:20], cap)


@pytest.mark.parametrize(
    "defect",
    [
        None,
        "worker_missing",
        "worker_misplaced",
        "stale_meter",
        "source_swap",
        "failure_zero",
        "failed_selected",
        "failed_worker",
        "excluded_worker",
        "task_swap",
        "different_scope",
        "different_grid",
    ],
)
def test_worker_and_replay_match(defect):
    from course_r17_arithmetic import TASKS, source_receipts

    method, production, workers, replay = [], [], [], []
    positions = [(f"M{i:02d}", "completed") for i in range(1, 6)]
    positions += [
        ("M06", "failed"),
        ("P01", "completed"),
        ("P02", "failed"),
        ("P03", "true_zero"),
        ("P04", "excluded"),
    ]
    for key, state in positions:
        mode = "method" if key.startswith("M") else "production"
        count = 1 if state == "completed" else 0 if state == "true_zero" else ""
        per_task = dict.fromkeys(TASKS, "" if count == "" else 0)
        per_task["T3"] = count
        if state != "excluded":
            workers.append(
                dict(
                    position=key,
                    status=state,
                    scope=mode,
                    valid=count,
                    stock_selected=count,
                    **per_task,
                )
            )
        if mode == "method":
            method.extend(
                {"position": key, "task": t, "valid": n} for t, n in per_task.items()
            )
        else:
            status = "zero" if state == "true_zero" else state
            production.extend(
                {
                    "position": key,
                    "status": status,
                    "task": t,
                    "valid": n,
                    "rows": n or 0,
                }
                for t, n in per_task.items()
            )
            replay.append(
                {
                    "position": key,
                    "status": status,
                    "candidates": count or 0,
                    "replay_cap": "" if count == "" else 1,
                    "native_total": count,
                    "retained": count,
                }
            )
    if defect is None:
        source_receipts(workers, replay, method, production, 4)
        return
    if defect == "worker_missing":
        workers.pop()
    if defect == "worker_misplaced":
        workers[-1]["position"] = "P20"
    if defect == "stale_meter":
        workers[:] = workers[:-3]
    if defect == "source_swap":
        workers[-1]["position"], workers[-2]["position"] = "P02", "P03"
    if defect == "failure_zero":
        replay[1]["native_total"] = 0
    if defect == "failed_selected":
        workers[-2]["stock_selected"] = 0
    if defect == "failed_worker":
        workers[5]["valid"] = 0
    if defect == "excluded_worker":
        workers.append(workers[-1] | {"position": "P04"})
    if defect == "task_swap":
        workers[0].update(T3=0, T4=1)
    if defect == "different_scope":
        workers[-1]["scope"] = "method"
    if defect == "different_grid":
        production[0]["rows"] = 1
    with pytest.raises(ValueError):
        source_receipts(workers, replay, method, production, 4)


@pytest.mark.parametrize(
    "defect",
    [None, "new", "defect", "incomplete", "same", "negative", "missing", "turn"],
)
def test_view_transition(defect):
    from course_r17_arithmetic import transition

    row = {
        "items": 7,
        "eight_A": 3,
        "eight_X": 1,
        "eight_U": 3,
        "eight_P": 0,
        "film_A": 3,
        "film_X": 1,
        "film_U": 3,
        "film_P": 0,
        "same_supported": 1,
        "different_supported": 1,
        "new_from_uncertain": 1,
        "lost_to_uncertain": 1,
        "both_uncertain": 2,
        "involves_defect": 1,
        "incomplete": 0,
    }
    if defect is None:
        transition(row)
        return
    if defect == "new":
        row.update(new_from_uncertain=2, both_uncertain=1)
    if defect == "defect":
        row.update(eight_X=0, film_X=0, eight_U=4, film_U=4)
    if defect == "incomplete":
        row.update(eight_P=1, eight_X=0)
    if defect == "same":
        row.update(same_supported=2, both_uncertain=1)
    if defect == "negative":
        row.update(film_A=-1)
    if defect == "missing":
        row.update(film_A="")
    if defect == "turn":
        row.update(lost_to_uncertain=2)
    with pytest.raises(ValueError):
        transition(row)


@pytest.mark.parametrize(
    "defect",
    [
        None,
        "timed",
        "unknown",
        "edge_only",
        "mask_overlap",
        "tracking_gap",
        "flagged",
        "rows",
    ],
)
def test_mechanical_risk_totals(defect):
    from course_r17_arithmetic import risk_row

    grades = [{"grade": g, "rows": n} for g, n in zip("ABC", (1, 5, 2), strict=True)]
    risk = {
        "rows": 8,
        "timed": 6,
        "flagged": 4,
        "unknown": 1,
        "edge": 3,
        "edge_only": 2,
        "mask_overlap": 1,
        "tracking_gap": 2,
        "lost_margin": 0,
        "nonpositive": 0,
        "changed_decision": 1,
        "small_mask": 0,
        "depth_tail": 0,
    }
    if defect is None:
        risk_row(risk, grades)
        return
    risk[defect] += 3
    with pytest.raises(ValueError):
        risk_row(risk, grades)
