import pytest
from model.categorizer import train

@pytest.fixture(scope="session", autouse=True)
def train_model_once():
    """Entraîne et sauvegarde le modèle une seule fois pour toute la session."""
    train(save=True)