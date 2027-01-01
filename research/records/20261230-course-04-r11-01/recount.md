# Offline aggregate recount

Use this directory as the working directory. The relative checksum list covers every delivered file except itself. Verify its SHA-256 against the digest supplied separately before relying on it. No server data, question IDs, response records or videos are required for the following arithmetic.

```bash
sha256sum --strict -c SHA256SUMS
```

The CSV files use UTF-8. The tables appear under matching keys in results.json or replication.json, except the separate sensitivity_review.csv comparison with the superseded post-lock interpretation. Entries with clip or task equal to all are margins. Never add a margin to its detail. The five-position flow includes eight observed clip-task cells and twelve unavailable ones. The sixteen observed timing cells include actual zeros. All totals cover only the two verified inputs. The field prefix_selected refers only to their joint snapshot. No five-input selection was produced. Each grade applies once per deduplicated row. For groups or pairs spanning multiple layers, unit_membership counts the nonempty layer subsets. reuse_frequency gives the number of units with each multiplicity. Only rows with a fixed pair enter identity and pair-reuse denominators. No pair is a separate condition. A boundary concerns the tracking plan only.

```python
import json
from pathlib import Path
r = json.loads(Path("results.json").read_text(encoding="utf-8"))
flow = [v for v in r["flow"] if "all" not in (v["clip"], v["task"]) and v["build"] == "complete"]
cross = [v for v in r["timing_cross"] if "all" not in (v["clip"], v["task"])]
assert len(flow) == 8 and len(cross) == 16
missing = [x for x in r["flow"] if x["build"] in ("failed","blocked") and x["task"] != "all"]
assert len(missing) == 12 and all(x["valid"] is None and x["prefix_selected"] is None for x in missing)
assert r["scope"]["completed"] == 2 and r["scope"]["selected_full_batch"] is None
grades = "KCXUP"
for x in flow:
    cells = [y for y in cross if (y["clip"], y["task"]) == (x["clip"], x["task"])]
    assert len(cells) == 2
    assert x["prefix_selected"] == x["deduplicated"] + x["duplicates_removed"]
    assert x["deduplicated"] == sum(x[k] for k in grades)
    assert x["reviewed"] == x["deduplicated"] - x["P"]
    assert x["X"] == x["X_rewrite"] + x["X_exclude"]
    assert x["timing_pass"] == sum(y["rows"] for y in cells if y["timing"] == "pass")
    for k in grades:
        assert x[k] == sum(y[k] for y in cells)
    for y in cells:
        assert y["rows"] == sum(y[k] for k in grades)
for state, key, events in [
    ("pass","timing_pass_inapplicable","X"), ("fail","timing_fail_supported","KC")
]:
    cells = [z for z in cross if z["timing"] == state]
    test = r["predictions"][key]
    assert test["positive"] == sum(sum(x[k] for k in events) for x in cells)
    assert test["target_rows"] == sum(x["rows"] for x in cells)
    assert test["unresolved"] == sum(x["U"] + x["P"] for x in cells)
for row in r["sampling"]:
    for k in ("valid", "prefix_selected"):
        assert row[k] == sum(x[k] for x in flow if x["task"] == row["task"])
    assert row["prefix_selected"] == min(row["valid"], row["limit"])
for z in (x for x in r["t3"] if x["clip"] == "all"):
    layer = z["layer"]
    layers = ("zero", "one", "two_plus")
    active = layers if layer == "all" else layers[:2] if layer == "low" else [layer]
    assert sum(z["identity"].values()) == z["paired_rows"]
    assert sum(z["tracking"].values()) + z["no_pair"] == z["rows"]
    assert sum(z["risk"].values()) == z["rows"]
    for unit, k in (("group", "groups"), ("target_pair", "distinct_target_pairs"),
                    ("target_pair_reference", "distinct_target_pair_references")):
        membership = [m for m in r["unit_membership"] if m["unit"] == unit]
        assert sum(m["units"] for m in membership if any(m[l] for l in active)) == z[k]
        bins = [m for m in r["reuse_frequency"] if m["unit"] == unit and m["layer"] == layer]
        assert sum(m["units"] for m in bins) == z[k]
        assert sum(m["rows"] for m in bins) == z["rows" if unit == "group" else "paired_rows"]
K, C, X, U, P = (sum(x[k] for x in flow) for k in grades)
assert r["supply"]["N"] is None and r["supply"]["five_clip_threshold"] is None
print("K, C, X, U, P", K, C, X, U, P)
print("Current support and two accounting upper bounds", K, K + U + P, K + C + U + P)
for n in (75, 60, 50, 40, 25):
    print("Illustration only", n, 1000 / n, (5000 + n - 1) // n)
extra = json.loads(Path("replication.json").read_text(encoding="utf-8"))
for name, layer, event in [
    ("low_continuous_ambiguous","low","continuous_ambiguous"),
    ("stable_reference_and_surface_change","all","risk_any"),
    ("surface_change_attachment_only","all","risk_attachment")
]:
    sizes = {d["criterion"]:d for d in extra["motion_union"] if d["layer"] == layer}
    test = r["predictions"][name]
    assert test["positive"] == sizes[event]["rows"]
    assert test["positive_groups"] == sizes[event]["groups"]
    assert test["target_rows"] == sizes["continuous" if layer=="low" else "all_items"]["rows"]
for key, test in r["predictions"].items():
    status = ("supported" if test["positive"] else
              "not_supported_in_batch" if test["target_rows"] and not test["unresolved"] else
              "undetermined")
    assert test["status"] == status
    print(key, test["positive"], test["target_rows"], status)
```

The calculation verifies accounting consistency. Substantiating provenance, locks, masks or visual judgements requires authorized local access to the controlled evidence. Timing failure K and C remain separate. An uncertain or unreviewed question cannot establish a negative existence result.
