"""Independent structural queue for the frozen r17 recovery study."""

from hashlib import sha256


def _tier(row, screen):
    if row["task"] == "T3":
        return {"pass": "motion_A", "outside": "motion_low",
                "risk": "motion_B", "unknown": "motion_B"}[row["grade"]]
    if (row["task"] == "T2" and row["timed"] and row["grade"] == "risk"
            and screen["risk"] == ["edge"] and not screen["unknown"]):
        return "relative_edge"
    if row["task"] == "T4":
        return "travel"
    return None


def recover(rows, diagnostics, withheld, pending):
    """Audit one pending question per unseen evidence unit in frozen priority."""
    limits = {"motion_A": 13, "motion_B": 4, "motion_low": 4,
              "relative_edge": 4, "travel": 2}
    diag = {r["id"]: r for r in diagnostics}
    keys = {r["id"] for r in rows}
    pending, withheld = set(pending), set(withheld)
    if (len(keys) != len(rows) or not keys or len(diag) != len(diagnostics)
            or set(diag) != keys or not (withheld | pending) <= keys):
        raise ValueError("Inconsistent screening or disposition")
    seen = {r["unit"] for r in rows if r["id"] not in pending}
    used, selected, report = set(), [], {}
    for name, limit in limits.items():
        pool = [r for r in rows if _tier(r, diag[r["id"]]) == name]
        units = {r["unit"] for r in pool}
        live = [r for r in pool if r["id"] not in withheld]
        available = {r["unit"] for r in live}
        eligible = available - seen - used
        chosen = []
        for r in sorted(live, key=lambda q: sha256(("r18-a|" + q["id"]).encode()).digest()):
            if r["unit"] in eligible - used and len(chosen) < limit:
                chosen.append(r["id"])
                used.add(r["unit"])
        selected.extend(chosen)
        report[name] = dict(rows=len(pool), units=len(units),
                            held=len(units - available), reviewed=len(seen & available),
                            eligible=len(eligible), selected=len(chosen), short=limit-len(chosen))
    return selected, report
