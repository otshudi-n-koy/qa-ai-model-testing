import pytest
from model.categorizer import predict, predict_proba

# ─── Cas ambigus ────────────────────────────────────────────────────────────

def test_virement_ami_is_revenus():
    """Un remboursement d'ami doit être classé Revenus, pas Logement."""
    assert predict("VIREMENT AMI PIERRE") == "Revenus"

def test_apple_store_is_shopping_not_loisirs():
    """Apple Store = Shopping (matériel), pas Loisirs (streaming)."""
    assert predict("APPLE STORE IPHONE") == "Shopping"

def test_apple_tv_is_loisirs_not_shopping():
    """Apple TV = Loisirs (abonnement), pas Shopping."""
    assert predict("APPLE TV ABONNEMENT") == "Loisirs"

def test_pharmacie_parapharmacie_is_sante():
    """Une parapharmacie doit rester en Santé."""
    assert predict("PHARMACIE PARAPHARMACIE LECLERC") == "Santé"

def test_fnac_livre_is_loisirs_not_shopping():
    """FNAC = Loisirs (culture), pas Shopping."""
    assert predict("FNAC LIVRE") == "Loisirs"

def test_parking_hopital_is_transport_not_sante():
    """Parking à l'hôpital = Transport, pas Santé."""
    assert predict("PARKING HOPITAL CHU") == "Transport"

# ─── Cas extrêmes ───────────────────────────────────────────────────────────

def test_empty_description_does_not_crash():
    """Une description vide ne doit pas lever d'exception."""
    try:
        result = predict("")
        assert isinstance(result, str)
    except Exception as e:
        pytest.fail(f"predict('') a levé une exception : {e}")

def test_numeric_only_description_does_not_crash():
    """Une description 100% numérique ne doit pas crasher."""
    try:
        result = predict("123456789")
        assert isinstance(result, str)
    except Exception as e:
        pytest.fail(f"predict('123456789') a levé une exception : {e}")

def test_special_characters_do_not_crash():
    """Des caractères spéciaux ne doivent pas crasher."""
    try:
        result = predict("*** VIREMENT /// €€€ ###")
        assert isinstance(result, str)
    except Exception as e:
        pytest.fail(f"Caractères spéciaux ont levé une exception : {e}")

def test_very_long_description_does_not_crash():
    """Une description très longue ne doit pas crasher."""
    long_desc = "CARREFOUR " * 100
    try:
        result = predict(long_desc)
        assert isinstance(result, str)
    except Exception as e:
        pytest.fail(f"Description longue a levé une exception : {e}")

def test_unknown_merchant_returns_a_category():
    """Un marchand inconnu doit quand même retourner une catégorie."""
    result = predict("ENSEIGNE INCONNUE XYZ 42")
    assert result in [
        "Alimentation", "Transport", "Loisirs",
        "Logement", "Santé", "Shopping", "Revenus"
    ]

# ─── Confiance du modèle ────────────────────────────────────────────────────

def test_high_confidence_on_obvious_transaction():
    """Le modèle doit être très confiant sur une transaction évidente."""
    probas = predict_proba("SALAIRE VIREMENT MENSUEL")
    assert probas["Revenus"] >= 0.60, (
        f"Confiance Revenus trop faible : {probas['Revenus']:.2%}"
    )

def test_predict_proba_sums_to_one():
    """Les probabilités doivent sommer à 1."""
    probas = predict_proba("NETFLIX ABONNEMENT")
    total = sum(probas.values())
    assert abs(total - 1.0) < 1e-6, f"Somme des probas : {total}"

def test_predict_proba_returns_all_categories():
    """predict_proba doit retourner toutes les catégories."""
    probas = predict_proba("CARREFOUR")
    expected = {"Alimentation", "Transport", "Loisirs",
                "Logement", "Santé", "Shopping", "Revenus"}
    assert set(probas.keys()) == expected