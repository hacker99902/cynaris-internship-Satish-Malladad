from src.model_evaluation import build_model, calculate_metrics, load_dataset


def test_dataset_shape():
    X, y, names = load_dataset()
    assert X.shape == (569, 30)
    assert len(y) == 569
    assert len(names) == 2


def test_pipeline_contains_scaler_and_classifier():
    model = build_model()
    assert "scaler" in model.named_steps
    assert "classifier" in model.named_steps


def test_metrics_return_expected_values():
    metrics = calculate_metrics(
        [0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.6, 0.7, 0.9]
    )
    assert set(metrics) == {"accuracy", "precision", "recall", "f1_score", "roc_auc"}
    assert 0 <= metrics["roc_auc"] <= 1
