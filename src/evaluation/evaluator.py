from __future__ import annotations
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence
import pandas as pd
from src.schemas import (
    FinalDecision,
    LABEL_DEEPFAKE,
    LABEL_NO_FACE,
    LABEL_ONSCREEN,
    LABEL_PRINTED,
    LABEL_REAL,
)
from .metrics import compute_apcer_bpcer, compute_acer, compute_auc, compute_confusion_matrix
from .plots import save_confusion_matrix, save_roc_curve

LABELS = [LABEL_REAL, LABEL_PRINTED, LABEL_ONSCREEN, LABEL_DEEPFAKE, LABEL_NO_FACE]
ALL_EVAL_LABELS = LABELS
DATA_ROOT = Path("data_sampled")


def compute_metrics(
    predictions: Sequence[FinalDecision | str],
    labels: Sequence[str],
) -> Dict[str, Any]:
    """Compute APCER, BPCER, ACER, Accuracy, and multi-class Confusion Matrix (ISO/IEC 30107-3)."""
    if len(predictions) != len(labels):
        raise ValueError(f"Length mismatch: {len(predictions)} predictions vs {len(labels)} labels")

    pred_labels: List[str] = [
        p.final_label if isinstance(p, FinalDecision) else str(p) for p in predictions
    ]
    true_labels: List[str] = [str(y) for y in labels]

    n_total = len(true_labels)
    n_correct = sum(1 for p, y in zip(pred_labels, true_labels) if p == y)
    accuracy = (n_correct / n_total) if n_total > 0 else 0.0

    real_indices = [i for i, y in enumerate(true_labels) if y == LABEL_REAL]
    attack_indices = [i for i, y in enumerate(true_labels) if y != LABEL_REAL]

    bpcer = (
        sum(1 for i in real_indices if pred_labels[i] != LABEL_REAL) / len(real_indices)
        if real_indices
        else 0.0
    )
    apcer = (
        sum(1 for i in attack_indices if pred_labels[i] == LABEL_REAL) / len(attack_indices)
        if attack_indices
        else 0.0
    )
    acer = 0.5 * (apcer + bpcer)

    present_classes = [c for c in ALL_EVAL_LABELS if c in set(true_labels) | set(pred_labels)]
    cm: Dict[str, Dict[str, int]] = {
        true_c: {pred_c: 0 for pred_c in present_classes} for true_c in present_classes
    }
    for p, y in zip(pred_labels, true_labels):
        cm.setdefault(y, {})
        cm[y][p] = cm[y].get(p, 0) + 1

    return {
        "n_samples": n_total,
        "accuracy": round(float(accuracy), 4),
        "apcer": round(float(apcer), 4),
        "bpcer": round(float(bpcer), 4),
        "acer": round(float(acer), 4),
        "APCER": round(float(apcer), 4),
        "BPCER": round(float(bpcer), 4),
        "ACER": round(float(acer), 4),
        "confusion_matrix": cm,
    }


evaluate = compute_metrics


def load_config(config_path: str = "configs/evaluation.yaml") -> dict:
    p = Path(config_path)
    if not p.exists():
        return {
            "sample_fps": 5,
            "max_frames": 30,
            "enable_deepfake": True,
            "scale_ratio": 1.2,
            "thresholds": {"tau_spoof": 0.60, "tau_deepfake": 0.60},
        }
    if p.suffix in (".yaml", ".yml"):
        import yaml

        with open(p, encoding="utf-8") as f:
            return yaml.safe_load(f)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def evaluate_dataset(metadata_csv_path: str, config: dict, output_dir: str = "results/") -> dict:
    from src.pipeline import run_pipeline

    df = pd.read_csv(metadata_csv_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows_log, y_true, y_pred, y_score = [], [], [], []

    for _, row in df.iterrows():
        source = str(DATA_ROOT / row["filepath"])
        try:
            decision = run_pipeline(source, config)
            pred_label = decision.final_label
            score = float(decision.confidence)
        except Exception as e:
            pred_label, score = LABEL_NO_FACE, 0.0

        y_true.append(row["label"])
        y_pred.append(pred_label)
        y_score.append(score)
        rows_log.append(
            {
                "sample_id": row["sample_id"],
                "y_true": row["label"],
                "y_pred": pred_label,
                "confidence": round(score, 4),
            }
        )

    cm = compute_confusion_matrix(y_true, y_pred, LABELS)
    apcer, bpcer = compute_apcer_bpcer(y_true, y_pred, real_label=LABEL_REAL)
    acer = compute_acer(apcer, bpcer)

    y_bin = [0 if t == LABEL_REAL else 1 for t in y_true]
    try:
        auc = compute_auc(y_bin, [1.0 - s for s in y_score])
    except ValueError:
        auc = float("nan")

    save_confusion_matrix(cm, LABELS, str(out / "confusion_matrix.png"))
    try:
        save_roc_curve(y_bin, [1.0 - s for s in y_score], str(out / "roc_curve.png"))
    except ValueError:
        pass

    pd.DataFrame(rows_log).to_csv(out / "predictions_log.csv", index=False)

    metrics = {
        "n_samples": len(df),
        "apcer": round(apcer, 4),
        "bpcer": round(bpcer, 4),
        "acer": round(acer, 4),
        "auc": round(auc, 4) if auc == auc else "nan",
    }
    with open(out / "E1_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=metrics.keys())
        writer.writeheader()
        writer.writerow(metrics)
    return metrics


if __name__ == "__main__":
    cfg = load_config("configs/evaluation.yaml")
    print("Bắt đầu đánh giá...")
    result = evaluate_dataset("data/metadata.csv", cfg, "results/")
    print("Hoàn tất:", result)