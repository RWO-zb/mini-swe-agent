"""Compare fixed official tests against the replay agent's own baseline."""

import json
from pathlib import Path


def outcomes(evaluation: dict) -> tuple[dict, set, list]:
    states, targets, missing = {}, set(), []
    for group in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        status = evaluation.get("tests_status", {}).get(group, {})
        for key, value in (("success", "passed"), ("failure", "failed"), ("missing", "unknown")):
            for name in status.get(key, []):
                states[name] = value
                if group == "FAIL_TO_PASS":
                    targets.add(name)
        for key in ("success", "failure"):
            if key not in status:
                missing.append(f"{group}.{key}")
    return states, targets, missing


def compare_evaluations(original: dict, replay: dict) -> dict:
    old, targets, old_missing = outcomes(original)
    new, new_targets, new_missing = outcomes(replay)
    unknown = sorted(
        name
        for name in old.keys() | new.keys()
        if old.get(name) not in {"passed", "failed"} or new.get(name) not in {"passed", "failed"}
    )
    missing = [*(f"baseline:{key}" for key in old_missing), *(f"replay:{key}" for key in new_missing), *unknown]
    if targets != new_targets:
        missing.append("FAIL_TO_PASS test set differs")
    improved = sorted(name for name in targets if old.get(name) == "failed" and new.get(name) == "passed")
    regressed = sorted(name for name in old if old[name] == "passed" and new.get(name) == "failed")
    passed = replay.get("resolved") is True
    status = (
        "passed"
        if passed
        else "incomparable"
        if missing
        else "improved"
        if improved and not regressed
        else "regressed"
        if regressed
        else "unchanged"
    )
    return {
        "status": status,
        "eligible": passed or status == "improved",
        "improved_tests": improved,
        "regressed_tests": regressed,
        "missing_tests": missing,
    }


def load_evaluation(index: dict, report: Path | None, task_id: str) -> dict:
    evaluation = index.get("evaluation", {})
    if report is None:
        return evaluation
    raw = json.loads(report.read_text())
    raw = raw.get(task_id, raw)
    if "tests_status" in raw:
        return raw
    # Pro raw reports list all executed tests; the index identifies the fixed required tests.
    states = {test["name"]: test["status"] for test in raw["tests"]}
    groups = {}
    for group, status in evaluation["tests_status"].items():
        names = set().union(*(set(items) for items in status.values()))
        groups[group] = {
            "success": sorted(name for name in names if states.get(name) == "PASSED"),
            "failure": sorted(name for name in names if states.get(name) in {"FAILED", "ERROR"}),
            "missing": sorted(name for name in names if states.get(name) not in {"PASSED", "FAILED", "ERROR"}),
        }
    return evaluation | {"tests_status": groups}
