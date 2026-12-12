from src.bias_variance import (
    build_lasso_model,
    build_polynomial_model,
    build_ridge_model,
    load_dataset,
)


def test_diabetes_dataset_shape():
    X, y = load_dataset()
    assert X.shape[0] == 442
    assert X.shape[1] == 10
    assert len(y) == 442


def test_model_builders_return_pipelines():
    assert "regressor" in build_polynomial_model(2).named_steps
    assert "regressor" in build_ridge_model(1.0).named_steps
    assert "regressor" in build_lasso_model(0.1).named_steps


def test_polynomial_degree_is_configurable():
    model = build_polynomial_model(3)
    assert model.named_steps["polynomial"].degree == 3
