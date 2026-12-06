#!/usr/bin/env python3
"""Aggregate real experiment logs for E1, E2, E3, E4 and E6.

This script does not run model inference or fabricate missing measurements. It only
computes metrics from a CSV containing predictions/latencies produced by an actual run.
See docs/experiments/EXPERIMENT_RUNBOOK.md for the input schema and protocol.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LABELS_3 = ("Real", "Printed", "On-screen")
ATTACK_LABELS = {"Printed", "On-screen", "Deepfake", "Spoof", "Fake"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No experiment rows found in {path}")
    return rows


def as_float(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"Non-finite numeric value: {value}")
    return x


def binary_metrics(rows: list[dict[str, str]], threshold: float) -> dict[str, Any]:
    # E1 score is spoof probability: score >= threshold means attack.
    real = [r for r in rows if r.get("y_true", "").strip().lower() == "real"]
    attack = [r for r in rows if r.get("y_true", "").strip().lower() in {"spoof", "printed", "on-screen", "onscreen"}]
    if not real or not attack:
        raise ValueError("E1 requires both Real and Spoof/Printed/On-screen samples.")
    fn_attack_as_real = sum(1 for r in attack if float(r["spoof_score"]) < threshold)
    fp_real_as_attack = sum(1 for r in real if float(r["spoof_score"]) >= threshold)
    apcer = fn_attack_as_real / len(attack)
    bpcer = fp_real_as_attack / len(real)
    return {
        "threshold": round(threshold, 6),
        "n_real": len(real),
        "n_attack": len(attack),
        "apcer": round(apcer, 6),
        "bpcer": round(bpcer, 6),
        "acer": round((apcer + bpcer) / 2, 6),
    }


def choose_threshold(val_rows: list[dict[str, str]]) -> float:
    scores = sorted({float(r["spoof_score"]) for r in val_rows if r.get("spoof_score", "").strip()})
    if not scores:
        raise ValueError("E1 validation rows need spoof_score values.")
    candidates = [scores[0] - 1e-9] + scores + [scores[-1] + 1e-9]
    best: tuple[float, float, float] | None = None
    for tau in candidates:
        m = binary_metrics(val_rows, tau)
        balanced_acc = 1.0 - m["acer"]
        # Deterministic tie-break: lower ACER, then lower threshold.
        key = (balanced_acc, -m["acer"], -tau)
        if best is None or key > best:
            best, selected = key, tau
    return float(selected)


def confusion_matrix(rows: list[dict[str, str]], labels: tuple[str, ...]) -> dict[str, dict[str, int]]:
    matrix = {actual: {pred: 0 for pred in labels} for actual in labels}
    for r in rows:
        actual, pred = r.get("y_true", "").strip(), r.get("y_pred", "").strip()
        if actual not in matrix or pred not in matrix:
            continue
        matrix[actual][pred] += 1
    return matrix


def multiclass_metrics(rows: list[dict[str, str]]) -> dict[str, Any]:
    labels = tuple(x for x in LABELS_3 if any(r.get("y_true") == x or r.get("y_pred") == x for r in rows))
    if not labels:
        raise ValueError("No recognized Real/Printed/On-screen labels.")
    cm = confusion_matrix(rows, labels)
    total = sum(sum(v.values()) for v in cm.values())
    correct = sum(cm[x][x] for x in labels)
    real_n = sum(cm["Real"].values()) if "Real" in cm else 0
    attack_n = sum(sum(cm[x].values()) for x in labels if x != "Real")
    bpcer = (sum(cm["Real"][p] for p in labels if p != "Real") / real_n) if real_n else None
    apcer = (sum(cm[a]["Real"] for a in labels if a != "Real") / attack_n) if attack_n else None
    return {
        "n_samples": total,
        "accuracy": round(correct / total, 6) if total else None,
        "apcer": round(apcer, 6) if apcer is not None else None,
        "bpcer": round(bpcer, 6) if bpcer is not None else None,
        "acer": round((apcer + bpcer) / 2, 6) if apcer is not None and bpcer is not None else None,
        "labels": list(labels),
        "confusion_matrix": cm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV of actual experiment predictions/latencies.")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "experiment_metrics.json")
    args = parser.parse_args()
    rows = read_rows(args.input)
    output: dict[str, Any] = {
        "source_csv": str(args.input),
        "n_rows": len(rows),
        "note": "Metrics are aggregated from supplied run records; this script does not perform inference.",
    }

    e1 = [r for r in rows if r.get("experiment", "").upper() == "E1"]
    if e1:
        val = [r for r in e1 if r.get("split", "").lower() == "val"]
        test = [r for r in e1 if r.get("split", "").lower() == "test"]
        if not val or not test:
            raise ValueError("E1 requires split=val rows for threshold selection and split=test rows for final metrics.")
        tau = choose_threshold(val)
        output["E1"] = {
            "threshold_selection": "minimum ACER on val",
            "selected_tau_s": round(tau, 6),
            "val": binary_metrics(val, tau),
            "test": binary_metrics(test, tau),
        }

    e2 = [r for r in rows if r.get("experiment", "").upper() == "E2" and r.get("split", "").lower() == "test"]
    if e2:
        output["E2"] = multiclass_metrics(e2)

    e3 = [r for r in rows if r.get("experiment", "").upper() == "E3" and r.get("split", "").lower() == "test"]
    if e3:
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in e3:
            groups[r.get("domain", "unspecified") or "unspecified"].append(r)
        output["E3"] = {domain: multiclass_metrics(group) for domain, group in sorted(groups.items())}

    e4 = [r for r in rows if r.get("experiment", "").upper() == "E4" and r.get("split", "").lower() == "test"]
    if e4:
        groups_n: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in e4:
            if r.get("n_frames", "").strip() not in {"1", "5", "10", "30"}:
                raise ValueError(f"E4 n_frames must be one of 1,5,10,30; got {r.get('n_frames')!r}")
            groups_n[r["n_frames"]].append(r)
        output["E4"] = {f"N={n}": multiclass_metrics(group) for n, group in sorted(groups_n.items(), key=lambda x: int(x[0]))}

    e6 = [r for r in rows if r.get("experiment", "").upper() == "E6"]
    if e6:
        groups_mode: dict[str, list[float]] = defaultdict(list)
        for r in e6:
            latency = as_float(r.get("latency_ms"))
            if latency is None or latency < 0:
                raise ValueError("E6 rows require non-negative latency_ms.")
            mode = r.get("input_mode", "unspecified") or "unspecified"
            stage = r.get("stage", "end_to_end") or "end_to_end"
            groups_mode[f"{mode} | {stage}"].append(latency)
        e6_result = {}
        for key, values in sorted(groups_mode.items()):
            mean_ms = statistics.mean(values)
            ordered = sorted(values)
            p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
            e6_result[key] = {
                "n": len(values),
                "mean_latency_ms": round(mean_ms, 3),
                "p95_latency_ms": round(p95, 3),
                "effective_fps": round(1000.0 / mean_ms, 3) if mean_ms > 0 else None,
            }
        output["E6"] = e6_result

    if not any(k in output for k in ("E1", "E2", "E3", "E4", "E6")):
        raise ValueError("Input contains no supported experiment IDs (E1, E2, E3, E4, E6).")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote experiment metrics: {args.output}")


if __name__ == "__main__":
    main()
