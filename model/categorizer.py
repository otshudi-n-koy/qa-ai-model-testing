import pandas as pd
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import FunctionTransformer
import numpy as np
import pickle
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/transactions.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "categorizer_model.pkl")

# Mots-clés métier par catégorie — connaissance domaine bancaire
KEYWORDS = {
    "Alimentation": ["carrefour", "leclerc", "lidl", "aldi", "casino", "monoprix",
                     "intermarche", "franprix", "picard", "mcdonalds", "burger",
                     "pizza", "sushi", "subway", "boulangerie", "biocoop", "naturalia",
                     "grand frais", "simply", "colruyt", "netto", "super u", "kfc"],
    "Transport":    ["sncf", "uber", "total", "shell", "bp", "parking", "taxi",
                     "blablacar", "ouigo", "flixbus", "autoroute", "ratp", "navigo",
                     "velomagg", "transdev", "tam", "avis", "europcar", "air france",
                     "easyjet", "ryanair"],
    "Loisirs":      ["netflix", "spotify", "fnac", "cinema", "steam", "deezer",
                     "nintendo", "amazon prime", "disney", "canal", "apple tv",
                     "playstation", "xbox", "theatre", "concert", "musee", "parc",
                     "allocine", "club med", "airbnb", "booking", "twitch"],
    "Logement":     ["loyer", "edf", "orange", "ikea", "axa", "veolia", "bouygues",
                     "free", "sfr", "engie", "syndic", "maif", "leroy merlin",
                     "castorama", "brico", "electricite", "charges", "taxe", "parking"],
    "Santé":        ["pharmacie", "mutuelle", "docteur", "dr ", "opticien", "doctolib",
                     "dentiste", "cpam", "laboratoire", "kine", "hopital", "clinique",
                     "psychologue", "ophtalmologue", "audika", "thermes", "lentilles",
                     "prevoyance"],
    "Shopping":     ["amazon", "zalando", "h&m", "cdiscount", "paypal", "decathlon",
                     "la redoute", "zara", "uniqlo", "adidas", "nike", "darty",
                     "boulanger", "apple store", "samsung", "ebay", "vinted", "etsy",
                     "aliexpress"],
    "Revenus":      ["salaire", "virement", "allocation", "remboursement", "freelance",
                     "caf", "prime", "indemnite", "rsa", "dividende", "loyer percu",
                     "pension", "interets", "livret"],
}


def keyword_features(descriptions):
    """Feature engineering : score de correspondance par catégorie."""
    categories = list(KEYWORDS.keys())
    features = np.zeros((len(descriptions), len(categories)))
    for i, desc in enumerate(descriptions):
        desc_lower = desc.lower()
        for j, (cat, keywords) in enumerate(KEYWORDS.items()):
            features[i, j] = sum(1 for kw in keywords if kw in desc_lower)
    return features


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df["description"], df["category"]


def build_pipeline():
    keyword_transformer = FunctionTransformer(keyword_features)

    return Pipeline([
        ("features", FeatureUnion([
            ("tfidf", TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                lowercase=True,
                max_features=1000,
                sublinear_tf=True
            )),
            ("keywords", Pipeline([
                ("extract", keyword_transformer),
            ]))
        ])),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=42,
            class_weight="balanced"
        ))
    ])


def train(save=True):
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    print(f"\n✅ Accuracy : {accuracy:.2%}")
    print(f"\n📊 Classification Report :\n{report}")

    if save:
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(pipeline, f)
        print(f"💾 Modèle sauvegardé : {MODEL_PATH}")

    return pipeline, accuracy, report


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Modèle non trouvé. Lance d'abord train() pour l'entraîner."
        )
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict(description: str) -> str:
    model = load_model()
    return model.predict([description])[0]


def predict_proba(description: str) -> dict:
    model = load_model()
    classes = model.classes_
    probas = model.predict_proba([description])[0]
    return dict(zip(classes, probas))


if __name__ == "__main__":
    train()