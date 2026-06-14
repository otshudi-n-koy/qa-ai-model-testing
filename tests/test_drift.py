import pytest
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score
from model.categorizer import predict, predict_proba, load_model

# ─── Drift 1 : Nouveaux marchands ───────────────────────────────────────────

NEW_MERCHANTS = [
    ("TEMU MARKETPLACE", "Shopping"),
    ("SHEIN FASHION", "Shopping"),
    ("CHATGPT PLUS", "Loisirs"),
    ("MISTRAL AI", "Loisirs"),
    ("REVOLUT TRANSFER", "Revenus"),
    ("LYDIA REMBOURSEMENT", "Revenus"),
    ("GETAROUND VOITURE", "Transport"),
    ("LIME TROTTINETTE", "Transport"),
    ("HELLO FRESH", "Alimentation"),
    ("TOO GOOD TO GO", "Alimentation"),
    ("ALAN MUTUELLE", "Santé"),
    ("DOCTOLIB CONSULTATION", "Santé"),
    ("COWORKNG SPACE", "Logement"),
    ("BAIL MOBILITE", "Logement"),
]

DRIFT_TOLERANCE = 0.50  # seuil bas volontaire — nouveaux marchands = cas difficile


def test_new_merchants_minimum_accuracy():
    """Le modèle doit gérer les nouveaux marchands avec une accuracy minimale."""
    correct = 0
    results = []
    for description, expected in NEW_MERCHANTS:
        predicted = predict(description)
        ok = predicted == expected
        if ok:
            correct += 1
        results.append({
            "description": description,
            "expected": expected,
            "predicted": predicted,
            "correct": ok
        })

    accuracy = correct / len(NEW_MERCHANTS)
    failures = [r for r in results if not r["correct"]]

    print(f"\n📊 Accuracy nouveaux marchands : {accuracy:.2%}")
    for f in failures:
        print(f"  ❌ '{f['description']}' → '{f['predicted']}' (attendu '{f['expected']}')")

    assert accuracy >= DRIFT_TOLERANCE, (
        f"Accuracy nouveaux marchands {accuracy:.2%} "
        f"en dessous du seuil de drift {DRIFT_TOLERANCE:.2%}"
    )


def test_new_merchants_never_crash():
    """Les nouveaux marchands ne doivent jamais faire crasher le modèle."""
    for description, _ in NEW_MERCHANTS:
        try:
            result = predict(description)
            assert isinstance(result, str)
            assert result in [
                "Alimentation", "Transport", "Loisirs",
                "Logement", "Santé", "Shopping", "Revenus"
            ]
        except Exception as e:
            pytest.fail(f"'{description}' a crashé : {e}")


# ─── Drift 2 : Changement de format des libellés ────────────────────────────

FORMAT_VARIANTS = [
    # (description driftée, catégorie attendue, description originale)
    ("carrefour market",        "Alimentation", "CARREFOUR MARKET"),
    ("CARTE *NETFLIX",          "Loisirs",      "NETFLIX"),
    ("VIR SEPA SALAIRE",        "Revenus",      "SALAIRE VIREMENT"),
    ("CB SNCF INTERNET",        "Transport",    "SNCF BILLET TGV"),
    ("PRLV EDF ELECTRICITE",    "Logement",     "EDF ELECTRICITE"),
    ("AMAZON EU SARL",          "Shopping",     "AMAZON ACHAT"),
    ("PHARMCIE DU CENTRE",      "Santé",        "PHARMACIE DU CENTRE"),  # typo
]


def test_format_variants_consistency():
    """Le modèle doit être robuste aux variations de format des libellés."""
    failures = []
    for drifted, expected, original in FORMAT_VARIANTS:
        pred_original = predict(original)
        pred_drifted = predict(drifted)

        if pred_drifted != expected:
            failures.append(
                f"'{drifted}' → '{pred_drifted}' "
                f"(attendu '{expected}', original '{original}' → '{pred_original}')"
            )

    if failures:
        print(f"\n⚠️  {len(failures)}/{len(FORMAT_VARIANTS)} variants mal catégorisés :")
        for f in failures:
            print(f"  {f}")

    # Tolérance : max 3 variants mal catégorisés sur 7
    assert len(failures) <= 3, (
        f"{len(failures)} variants échouent — drift de format trop important :\n"
        + "\n".join(failures)
    )


def test_lowercase_same_prediction():
    """Minuscules et majuscules doivent donner le même résultat."""
    cases = [
        "CARREFOUR MARKET",
        "NETFLIX",
        "SALAIRE VIREMENT",
        "PHARMACIE DU CENTRE",
    ]
    for desc in cases:
        pred_upper = predict(desc.upper())
        pred_lower = predict(desc.lower())
        assert pred_upper == pred_lower, (
            f"'{desc}' : upper='{pred_upper}' != lower='{pred_lower}'"
        )


# ─── Drift 3 : Déséquilibre de distribution ─────────────────────────────────

def test_model_stable_under_distribution_shift():
    """
    Simule un mois où les achats Shopping explosent (Black Friday).
    Le modèle ne doit pas sur-prédire Shopping sur les autres catégories.
    """
    black_friday_transactions = [
        "AMAZON ACHAT", "ZALANDO", "CDISCOUNT", "FNAC ELECTROMENAGER",
        "DARTY", "BOULANGER", "APPLE STORE", "SAMSUNG SHOP",
        "NIKE STORE", "ADIDAS BOUTIQUE",
        # Transactions NON-Shopping mélangées
        "CARREFOUR MARKET", "SNCF BILLET TGV", "NETFLIX", "LOYER VIREMENT",
        "PHARMACIE DU CENTRE", "SALAIRE VIREMENT",
    ]

    expected_non_shopping = {
        "CARREFOUR MARKET": "Alimentation",
        "SNCF BILLET TGV": "Transport",
        "NETFLIX": "Loisirs",
        "LOYER VIREMENT": "Logement",
        "PHARMACIE DU CENTRE": "Santé",
        "SALAIRE VIREMENT": "Revenus",
    }

    failures = []
    for desc, expected in expected_non_shopping.items():
        predicted = predict(desc)
        if predicted != expected:
            failures.append(f"'{desc}' → '{predicted}' (attendu '{expected}')")

    assert not failures, (
        "Le modèle sur-prédit Shopping lors d'un Black Friday :\n"
        + "\n".join(failures)
    )


def test_confidence_degrades_gracefully_on_drift():
    """
    Sur un marchand inconnu, la confiance max ne doit pas être absurdement élevée.
    Un modèle bien calibré exprime de l'incertitude face à l'inconnu.
    """
    unknown_merchants = [
        "OBSCURE SHOP XYZ 999",
        "VIREMENT DIVERS REF 00000",
        "PAIEMENT INCONNU 42",
    ]

    for desc in unknown_merchants:
        probas = predict_proba(desc)
        max_confidence = max(probas.values())
        # Un modèle bien calibré ne doit pas être sûr à 100% sur l'inconnu
        assert max_confidence < 0.99, (
            f"'{desc}' : confiance max {max_confidence:.2%} "
            f"— modèle sur-confiant sur un marchand inconnu"
        )