"""Tests des modèles et de leurs hyperparamètres."""

from sklearn.pipeline import Pipeline

from src.models import get_models, get_model_search_spaces


def test_get_models():
    """Vérifie la présence des quatre modèles."""

    models = get_models()

    assert len(models) == 4

    expected_models = {
        "Logistic Regression",
        "KNN",
        "SVM (RBF)",
        "Random Forest",
    }

    assert set(models.keys()) == expected_models

    for model in models.values():
        assert isinstance(model, Pipeline)


def test_get_model_search_spaces():
    """Vérifie les grilles de recherche."""

    spaces = get_model_search_spaces()

    assert len(spaces) == 4

    for name, space in spaces.items():
        assert "pipeline" in space
        assert "params" in space
        assert isinstance(space["pipeline"], Pipeline)
        assert len(space["params"]) > 0