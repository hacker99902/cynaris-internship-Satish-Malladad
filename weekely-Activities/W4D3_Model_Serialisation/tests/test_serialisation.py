import numpy as np

from src.model_serialisation import (
    build_model,
    load_dataset,
    load_with_joblib,
    load_with_pickle,
    save_with_joblib,
    save_with_pickle,
)


def test_iris_dataset_shape():
    X, y, class_names = load_dataset()
    assert X.shape == (150, 4)
    assert len(y) == 150
    assert len(class_names) == 3


def test_joblib_round_trip(tmp_path):
    X, y, _ = load_dataset()
    model = build_model()
    model.fit(X, y)

    model_path = tmp_path / "model.joblib"
    save_with_joblib(model, model_path)
    loaded_model = load_with_joblib(model_path)

    assert np.array_equal(model.predict(X), loaded_model.predict(X))


def test_pickle_round_trip(tmp_path):
    X, y, _ = load_dataset()
    model = build_model()
    model.fit(X, y)

    model_path = tmp_path / "model.pkl"
    save_with_pickle(model, model_path)
    loaded_model = load_with_pickle(model_path)

    assert np.array_equal(model.predict(X), loaded_model.predict(X))
