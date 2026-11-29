#!/usr/bin/env python3
"""Audit frozen, grouped chart rankings. No image inference or label certification."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def digest_value(value):
    return sha256((json.dumps(value, sort_keys=True, ensure_ascii=False,
                              allow_nan=False, separators=(",", ":")) + "\n").encode())


def object_pairs(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, "Duplicate JSON object key")
        out[key] = value
    return out


def load(path):
    raw = Path(path).read_bytes()
    def invalid_constant(_):
        raise AuditError("Nonfinite JSON constant")
    value = json.loads(raw, object_pairs_hook=object_pairs,
                       parse_constant=invalid_constant)
    return value, sha256(raw)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def unique_index(rows, key, kind):
    require(isinstance(rows, list) and bool(rows), kind + " must be a nonempty list")
    out = {}
    for row in rows:
        require(isinstance(row, dict), kind + " entry must be an object")
        identifier = row.get(key)
        require(nonempty(identifier), kind + " ID required")
        require(identifier not in out, "Duplicate " + kind + " ID")
        out[identifier] = row
    return out


def validate_plan(plan):
    require(isinstance(plan, dict), "Plan must be an object")
    require(plan.get("schema") == "scrollprize.chart-plan.v1", "Plan schema")
    require(type(plan.get("synthetic")) is bool, "Explicit synthetic status required")
    for key in ("protocol_sha256", "recipe_sha256", "labels_sha256",
                "input_support_receipt_sha256"):
        require(valid_sha(plan.get(key)), "Missing or invalid " + key)
    require(plan.get("cohort_kind") in
            {"natural", "hard_negative_challenge", "synthetic"}, "Cohort kind")
    require(plan["synthetic"] or plan["cohort_kind"] != "synthetic",
            "Synthetic cohort in real plan")
    fraction = plan.get("review_fraction")
    require(type(fraction) in (float, int) and math.isfinite(fraction)
            and 0 < fraction <= 1, "Review fraction must be in (0,1]")
    require(plan.get("input_support_groups_status") == "declared_audited",
            "Source-support groups must have a declared audit")
    charts = unique_index(plan.get("charts"), "chart_id", "chart")
    papyri = set()
    group_owner = {}
    for chart in charts.values():
        p = chart.get("papyrus_id")
        g = chart.get("source_support_group")
        require(nonempty(p) and nonempty(g), "Papyrus and support group required")
        papyri.add(p)
        require(group_owner.get(g, p) == p,
                "One source-support group crosses papyrus folds")
        group_owner[g] = p
    require(len(papyri) >= 2, "At least two original papyri needed for leave-one-out")
    folds = unique_index(plan.get("folds"), "fold_id", "fold")
    seen = set()
    for fold in folds.values():
        held = fold.get("held_out_papyrus")
        require(held in papyri and held not in seen,
                "Every papyrus needs exactly one held-out fold")
        seen.add(held)
        train = fold.get("training_papyri")
        require(isinstance(train, list) and all(nonempty(x) for x in train)
                and len(train) == len(set(train)), "Training IDs must be unique")
        require(set(train) == papyri - {held},
                "Training papyri must be exactly the other original papyri")
        for key in ("selected_pipeline_sha256", "selection_receipt_sha256"):
            require(valid_sha(fold.get(key)), "Fold requires " + key)
        require(fold.get("selected_without_heldout_labels") is True,
                "Pipeline selection used held-out labels or is unresolved")
        require(fold.get("detector_training_relation") in
                {"excluded", "present", "unknown"}, "Detector ancestry status required")
    require(seen == papyri, "Missing held-out papyrus fold")
    return charts, folds


def validate_scores(plan, scores):
    charts, folds = validate_plan(plan)
    require(isinstance(scores, dict)
            and scores.get("schema") == "scrollprize.chart-scores.v1", "Scores schema")
    require(scores.get("synthetic") is plan["synthetic"], "Scores synthetic mismatch")
    require(scores.get("plan_canonical_sha256") == digest_value(plan),
            "Scores were produced for a different plan")
    rows = unique_index(scores.get("rows"), "chart_id", "score")
    require(set(rows) == set(charts), "Scores must cover exactly every planned chart")
    for identifier, row in rows.items():
        fold = folds.get(row.get("fold_id"))
        require(fold is not None, "Unknown score fold")
        require(fold["held_out_papyrus"] == charts[identifier]["papyrus_id"],
                "Score is not from the declared held-out fold")
        require(row.get("selected_pipeline_sha256") == fold["selected_pipeline_sha256"],
                "Score pipeline differs from the frozen fold pipeline")
        for field in ("score", "baseline_score"):
            value = row.get(field)
            require(type(value) in (int, float) and math.isfinite(value),
                    "Missing or nonfinite ranking score")
    return rows


def validate_labels(plan, labels):
    charts, _ = validate_plan(plan)
    require(isinstance(labels, dict)
            and labels.get("schema") == "scrollprize.chart-labels.v1", "Labels schema")
    require(labels.get("synthetic") is plan["synthetic"], "Labels synthetic mismatch")
    rows = unique_index(labels.get("rows"), "chart_id", "label")
    require(set(rows) == set(charts), "Labels must cover every planned chart")
    for row in rows.values():
        kind = row.get("class")
        require(kind in {"known_text", "confirmed_blank", "unlabelled"}, "Label class")
        if kind == "unlabelled":
            continue
        origin = row.get("reference_kind")
        require(origin in {"photograph", "independent_expert_reference", "synthetic"},
                "Known label requires independent reference provenance")
        require(plan["synthetic"] or origin != "synthetic",
                "Synthetic reference in real labels")
        require(valid_sha(row.get("reference_sha256")), "Reference hash required")
        if kind == "known_text":
            count = row.get("reference_forms")
            require(type(count) is int and count >= 3,
                    "Known-text chart requires at least three reference forms")
    return rows


def budget_bounds(rows, labels, score_field, fraction):
    """Exact extrema over all tie breakings at a fixed review capacity."""
    n = len(rows)
    require(n > 0, "Empty ranking cohort")
    capacity = min(n, math.ceil(Fraction(str(fraction))*n))
    ordered = sorted((r[score_field] for r in rows), reverse=True)
    cutoff = ordered[capacity-1]
    above = [r for r in rows if r[score_field] > cutoff]
    tied = [r for r in rows if r[score_field] == cutoff]
    slots = capacity-len(above)
    total = Counter(labels[r["chart_id"]]["class"] for r in rows)
    fixed = Counter(labels[r["chart_id"]]["class"] for r in above)
    boundary = Counter(labels[r["chart_id"]]["class"] for r in tied)
    counts = {}
    for kind in ("known_text", "confirmed_blank", "unlabelled"):
        lower = fixed[kind]+max(0, slots-(len(tied)-boundary[kind]))
        upper = fixed[kind]+min(slots, boundary[kind])
        counts[kind] = {"available": total[kind], "selected_min": lower,
                        "selected_max": upper,
                        "allocation_rate_bounds": [lower/total[kind], upper/total[kind]]
                        if total[kind] else None}
    recall = counts["known_text"]["allocation_rate_bounds"]
    return {"cohort_size":n, "review_capacity":capacity,
            "actual_review_fraction":capacity/n, "cutoff":cutoff,
            "strictly_above":len(above), "boundary_tie_size":len(tied),
            "boundary_slots":slots, "known_text_recall_bounds":recall,
            "counts":counts}


def evaluate(plan, scores, labels):
    charts, folds = validate_plan(plan)
    predictions = validate_scores(plan, scores)
    references = validate_labels(plan, labels)
    reports = []
    for fold_id in sorted(folds):
        fold = folds[fold_id]
        rows = [predictions[i] for i, chart in charts.items()
                if chart["papyrus_id"] == fold["held_out_papyrus"]]
        method = budget_bounds(rows, references, "score", plan["review_fraction"])
        baseline = budget_bounds(rows, references, "baseline_score", plan["review_fraction"])
        a, b = method["known_text_recall_bounds"], baseline["known_text_recall_bounds"]
        gain = [a[0]-b[1], a[1]-b[0]] if a is not None and b is not None else None
        reports.append({"fold_id":fold_id, "held_out_papyrus":fold["held_out_papyrus"],
                        "source_support_groups":len({charts[r["chart_id"]]["source_support_group"]
                                                     for r in rows}),
                        "detector_training_relation":fold["detector_training_relation"],
                        "method":method,"baseline":baseline,"recall_gain_bounds":gain})
    all_labelled = all(r["recall_gain_bounds"] is not None for r in reports)
    macro = [sum(r["recall_gain_bounds"][i] for r in reports)/len(reports)
             for i in (0,1)] if all_labelled else None
    return {"schema":"scrollprize.chart-audit.v1", "synthetic":plan["synthetic"],
            "cohort_kind":plan["cohort_kind"], "papyrus_count":len(folds),
            "chart_count":len(charts), "all_folds_have_reference_positive":all_labelled,
            "macro_recall_gain_bounds":macro, "folds":reports,
            "decision":"not_assigned_by_this_auditor",
            "limitations":[
                "Declared group membership, reference truth, blindness and training ancestry are not independently verified.",
                "Hash receipts bind bytes, not an independently witnessed chronology.",
                "Chart counts are not independent physical observations; no population confidence interval is computed.",
                "Confirmed-blank allocation is not a blinded-reader false-positive rate.",
                "Nonfinite or missing scores fail the audit; no chart is dropped silently."]}


def make_freeze(plan, plan_sha, tool_sha):
    charts, folds = validate_plan(plan)
    return {"schema":"scrollprize.chart-freeze.v1",
            "local_time_utc":datetime.now(timezone.utc).isoformat(),
            "independent_timestamp":False, "plan_sha256":plan_sha,
            "tool_sha256":tool_sha, "chart_count":len(charts), "fold_count":len(folds)}


def check_freeze(receipt, plan_sha, tool_sha):
    require(isinstance(receipt, dict), "Freeze must be an object")
    require(receipt.get("schema") == "scrollprize.chart-freeze.v1", "Freeze schema")
    require(receipt.get("plan_sha256") == plan_sha, "Plan changed after freeze")
    require(receipt.get("tool_sha256") == tool_sha, "Auditor changed after freeze")


def write_new(path, value, synthetic):
    path = Path(path).resolve()
    require(path.parent.is_dir(), "Create the output directory first")
    if not synthetic:
        require(not any((p/".git").exists() for p in [path.parent, *path.parent.parents]),
                "Real-data artifacts must be written outside Git worktrees")
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("plan")
    freeze.add_argument("--output", required=True)
    lock = sub.add_parser("lock-scores")
    for arg in ("plan","freeze","scores"):
        lock.add_argument(arg)
    lock.add_argument("--output", required=True)
    score = sub.add_parser("evaluate")
    for arg in ("plan","freeze","scores","score_lock","labels"):
        score.add_argument(arg)
    score.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        plan, plan_sha = load(args.plan)
        validate_plan(plan)
        tool_sha = sha256(Path(__file__).read_bytes())
        if args.command == "freeze":
            result = make_freeze(plan, plan_sha, tool_sha)
        else:
            receipt, receipt_sha = load(args.freeze)
            check_freeze(receipt, plan_sha, tool_sha)
            scores, scores_sha = load(args.scores)
            validate_scores(plan, scores)
            if args.command == "lock-scores":
                result = {"schema":"scrollprize.chart-score-lock.v1",
                          "local_time_utc":datetime.now(timezone.utc).isoformat(),
                          "independent_timestamp":False, "plan_sha256":plan_sha,
                          "freeze_sha256":receipt_sha, "scores_sha256":scores_sha,
                          "tool_sha256":tool_sha}
            else:
                score_lock, lock_sha = load(args.score_lock)
                require(isinstance(score_lock, dict), "Score lock must be an object")
                require(score_lock.get("schema") == "scrollprize.chart-score-lock.v1",
                        "Score lock schema")
                for key, value in (("plan_sha256",plan_sha),("freeze_sha256",receipt_sha),
                                   ("scores_sha256",scores_sha),("tool_sha256",tool_sha)):
                    require(score_lock.get(key) == value, "Score lock mismatch: "+key)
                labels, labels_sha = load(args.labels)
                require(labels_sha == plan["labels_sha256"],
                        "Labels differ from the precommitted label manifest")
                result = evaluate(plan, scores, labels)
                result["input_sha256"] = {"plan":plan_sha,"freeze":receipt_sha,
                                          "scores":scores_sha,"score_lock":lock_sha,
                                          "labels":labels_sha,"auditor":tool_sha}
        write_new(args.output, result, plan["synthetic"])
        print(json.dumps({"status":"written","synthetic":plan["synthetic"]}))
        return 0
    except (AuditError, ValueError, TypeError, KeyError, OSError) as exc:
        # Avoid leaking source IDs, paths or scientific labels in shell logs.
        print(json.dumps({"status":"rejected","error_type":type(exc).__name__}))
        return 2


if __name__ == "__main__":
    sys.exit(main())

