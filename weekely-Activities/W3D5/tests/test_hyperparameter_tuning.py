from src.hyperparameter_tuning import build_search_spaces, load_dataset


def test_dataset_dimensions_and_labels():
    X, y, target_names = load_dataset()
    assert X.shape == (569, 30)
    assert len(y) == 569
    assert len(target_names) == 2


def test_both_algorithms_have_grid_and_random_search():
    spaces = build_search_spaces()
    names = [item[0] for item in spaces]
    assert names == [
        "SVM GridSearch",
        "SVM RandomizedSearch",
        "KNN GridSearch",
        "KNN RandomizedSearch",
    ]
