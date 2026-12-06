from scripts.evaluate_experiments import binary_metrics, choose_threshold, multiclass_metrics


def test_e1_binary_metrics_uses_spoof_threshold():
    rows = [
        {"y_true": "Real", "spoof_score": "0.1"},
        {"y_true": "Real", "spoof_score": "0.8"},
        {"y_true": "Spoof", "spoof_score": "0.9"},
        {"y_true": "Spoof", "spoof_score": "0.2"},
    ]
    metrics = binary_metrics(rows, 0.5)
    assert metrics["apcer"] == 0.5
    assert metrics["bpcer"] == 0.5
    assert metrics["acer"] == 0.5


def test_e1_threshold_is_selected_from_validation_rows():
    rows = [
        {"y_true": "Real", "spoof_score": "0.1"},
        {"y_true": "Real", "spoof_score": "0.2"},
        {"y_true": "Spoof", "spoof_score": "0.8"},
        {"y_true": "Spoof", "spoof_score": "0.9"},
    ]
    threshold = choose_threshold(rows)
    assert 0.2 <= threshold <= 0.8
    assert binary_metrics(rows, threshold)["acer"] == 0.0


def test_three_class_confusion_matrix_and_metrics():
    rows = [
        {"y_true": "Real", "y_pred": "Real"},
        {"y_true": "Printed", "y_pred": "Printed"},
        {"y_true": "On-screen", "y_pred": "Real"},
    ]
    metrics = multiclass_metrics(rows)
    assert metrics["n_samples"] == 3
    assert metrics["accuracy"] == round(2 / 3, 6)
    assert metrics["confusion_matrix"]["On-screen"]["Real"] == 1
