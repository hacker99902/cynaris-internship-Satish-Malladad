from src.svm_knn_comparison import build_models, load_dataset


def test_dataset_has_expected_shape():
    X, y, target_names = load_dataset()
    assert X.shape[0] == len(y)
    assert X.shape[1] == 30
    assert len(target_names) == 2


def test_both_classifiers_are_available():
    models = build_models()
    assert set(models) == {"SVM", "KNN"}
