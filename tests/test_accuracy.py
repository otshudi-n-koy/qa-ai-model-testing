import pytest
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from model.categorizer import train, load_model, predict

# Seuils qualité — ce qu'on s'engage à maintenir
ACCURACY_THRESHOLD = 0.80
F1_THRESHOLD = 0.75
CATEGORY_F1_THRESHOLDS = {
    "Alimentation": 0.80,
    "Transport":    0.90,
    "Loisirs":      0.75,
    "Logement":     0.90,
    "Santé":        0.70,
    "Shopping":     0.80,
    "Revenus":      0.65,
}


@pytest.fixture(scope="session")
def trained_model():
    """Entraîne le modèle une seule fois pour toute la session de tests."""
    pipeline, accuracy, report = train(save=True)
    return pipeline


@pytest.fixture(scope="session")
def test_data():
    """Charge et splitte les données de test."""
    df = pd.read_csv("data/transactions.csv")
    X = df["description"]
    y = df["category"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_test, y_test


def test_model_accuracy_above_threshold(trained_model, test_data):
    """L'accuracy globale doit dépasser le seuil minimum."""
    X_test, y_test = test_data
    y_pred = trained_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    assert accuracy >= ACCURACY_THRESHOLD, (
        f"Accuracy {accuracy:.2%} en dessous du seuil {ACCURACY_THRESHOLD:.2%}"
    )


def test_model_f1_macro_above_threshold(trained_model, test_data):
    """Le F1-score macro doit dépasser le seuil minimum."""
    X_test, y_test = test_data
    y_pred = trained_model.predict(X_test)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    assert f1 >= F1_THRESHOLD, (
        f"F1-macro {f1:.2%} en dessous du seuil {F1_THRESHOLD:.2%}"
    )


def test_model_f1_per_category(trained_model, test_data):
    """Chaque catégorie doit atteindre son seuil F1 individuel."""
    X_test, y_test = test_data
    y_pred = trained_model.predict(X_test)

    categories = sorted(y_test.unique())
    f1_scores = f1_score(
        y_test, y_pred,
        labels=categories,
        average=None,
        zero_division=0
    )
    results = dict(zip(categories, f1_scores))

    failures = []
    for category, threshold in CATEGORY_F1_THRESHOLDS.items():
        score = results.get(category, 0.0)
        if score < threshold:
            failures.append(
                f"{category}: F1={score:.2f} < seuil={threshold:.2f}"
            )

    assert not failures, "Catégories en dessous du seuil :\n" + "\n".join(failures)


def test_predict_known_transactions():
    """Vérifie des prédictions sur des transactions connues."""
    cases = [
        ("CARREFOUR MARKET", "Alimentation"),
        ("NETFLIX", "Loisirs"),
        ("SNCF BILLET TGV", "Transport"),
        ("LOYER VIREMENT", "Logement"),
        ("PHARMACIE DU CENTRE", "Santé"),
        ("AMAZON ACHAT", "Shopping"),
        ("SALAIRE VIREMENT", "Revenus"),
    ]
    for description, expected in cases:
        predicted = predict(description)
        assert predicted == expected, (
            f"'{description}' → prédit '{predicted}', attendu '{expected}'"
        )


def test_model_not_none():
    """Le modèle doit être chargeable."""
    model = load_model()
    assert model is not None


def test_model_has_all_categories(trained_model):
    """Le modèle doit couvrir toutes les catégories métier."""
    expected = {"Alimentation", "Transport", "Loisirs",
                "Logement", "Santé", "Shopping", "Revenus"}
    assert expected == set(trained_model.classes_)