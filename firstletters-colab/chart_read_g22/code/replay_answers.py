#!/usr/bin/env python3
"""Recount the public g22 packet from raw reader tables; no image interpretation.

Exit 1 means a record mismatch, not the scientific FAIL of the original rule.
Only the Python standard library is required. No files are modified.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def read_answers(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = [s.strip() for s in line.strip().strip("|").split("|")]
        if not fields or not re.fullmatch(r"L\d+", fields[0]):
            continue
        lot, writing, half, forms = fields[:4]
        if lot in rows or writing not in {"yes", "no", "unsure"}:
            raise ValueError(f"Invalid or duplicate answer: {path.name}: {lot}")
        if half not in {"left", "right", "both", "none"}:
            raise ValueError(f"Invalid half: {path.name}: {lot}")
        rows[lot] = {"writing": writing, "half": half, "forms": int(forms)}
    return rows


def replay(packet):
    names = ["answers_A.md", "answers_B.md", "lot_key_opened.json",
             "chart_key_opened.json", "unblinded.json"]
    hashes = {n: hashlib.sha256((packet / n).read_bytes()).hexdigest() for n in names}
    lot_key = json.loads((packet / names[2]).read_text())
    chart_key = json.loads((packet / names[3]).read_text())
    opened_rows = json.loads((packet / names[4]).read_text())
    opened = {row["lot"]: row for row in opened_rows}
    readers = {who: read_answers(packet / f"answers_{who}.md") for who in "AB"}
    issues = []
    if len(opened) != len(opened_rows):
        raise ValueError("Duplicate lot in unblinded.json")
    if any(set(x) != set(lot_key) for x in [opened, *readers.values()]):
        raise ValueError("Lot IDs differ between keys, aggregate and raw answers")
    groups = {}
    seen_sources = set()
    for lot, key in lot_key.items():
        row = opened[lot]
        for field in ["chart", "left", "right"]:
            if row[field] != key[field]:
                issues.append({"lot": lot, "field": field, "issue": "lot key mismatch"})
        identity = (key["job"], key["chart"])
        if identity in seen_sources:
            issues.append({"lot": lot, "issue": "duplicate source chart"})
        seen_sources.add(identity)
        if key["job"] == "positive_p343":
            groups[lot] = ("calibration_P", "PHerc0343")
            if row["info"] is not None or row["scroll"] != "p343":
                issues.append({"lot": lot, "issue": "calibration provenance mismatch"})
        else:
            scroll = {"he_20_i211": "PHerc0211", "he_21_i846": "PHerc0846B"}[key["job"]]
            source = chart_key[scroll]["charts"][key["chart"][1:]]
            if row["info"] != source or row["scroll"] != scroll:
                issues.append({"lot": lot, "issue": "chart provenance mismatch"})
            group = {"on": "P_by_placement", "decoy": "U"}[source["kind"]]
            groups[lot] = (group, scroll)
        for who, raw in readers.items():
            expected = [raw[lot]["writing"], raw[lot]["forms"]]
            if row[who] != expected:
                issues.append({"lot": lot, "reader": who,
                               "aggregate": row[who], "raw": expected})
    counts, gates = {}, {}
    for who, raw in readers.items():
        counts[who] = {}
        for group in ["calibration_P", "P_by_placement", "U"]:
            ids = [lot for lot, g in groups.items() if g[0] == group]
            selected = [raw[lot] for lot in ids]
            writing = Counter(r["writing"] for r in selected)
            orders = Counter(lot_key[lot][raw[lot]["half"]]
                             if raw[lot]["half"] in {"left", "right"}
                             else raw[lot]["half"] for lot in ids
                             if raw[lot]["writing"] == "yes")
            counts[who][group] = {
                "n": len(ids), **{s: writing[s] for s in ["yes", "no", "unsure"]},
                "yes_and_at_least_3_forms": sum(r["writing"] == "yes" and r["forms"] >= 3 for r in selected),
                "both_half_calls": sum(r["half"] == "both" for r in selected),
                "yes_order": dict(sorted(orders.items()))}
        calibrated = counts[who]["calibration_P"]["yes"] >= 2
        per_scroll = {}
        for scroll in ["PHerc0211", "PHerc0846B"]:
            p = [lot for lot, g in groups.items() if g == ("P_by_placement", scroll)]
            u = [lot for lot, g in groups.items() if g == ("U", scroll)]
            qualified = lambda lot: raw[lot]["writing"] == "yes" and raw[lot]["forms"] >= 3
            on_calls = [lot for lot in p if qualified(lot)]
            other_calls = [lot for lot in u if qualified(lot)]
            per_scroll[scroll] = {"on_sheet_qualified": on_calls, "other_sheet_qualified": other_calls,
                                  "original_rule_pass": bool(on_calls) and not other_calls}
        gates[who] = {"calibrated_by_writing_call": calibrated, "per_scroll": per_scroll,
                      "original_rule": "NOT_INTERPRETED" if not calibrated else
                      ("PASS" if all(v["original_rule_pass"] for v in per_scroll.values()) else "FAIL")}
    return {"input_sha256": hashes, "lot_count": len(lot_key), "reader_answer_count": sum(map(len, readers.values())),
            "verified_negative_charts": 0, "counts_from_raw_answers": counts,
            "rules": gates, "record_mismatches": issues,
            "interpretation": "U is unknown. P_by_placement is not independent character truth. Depth-order counts are descriptive; no false-alarm estimate."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = replay(args.packet)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(result["record_mismatches"]))


if __name__ == "__main__":
    raise SystemExit(main())
