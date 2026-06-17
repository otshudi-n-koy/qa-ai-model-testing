# 🏦 QA AI Model Testing — Catégorisation Bancaire

> Framework de tests automatisés pour valider un modèle d'IA de catégorisation
> de transactions bancaires — inspiré des problématiques rencontrées dans les
> programmes de banque digitale (assistants financiers intelligents, agrégation
> de comptes, prédiction de soldes).

## 🎯 Contexte métier

Les banques modernes intègrent des modèles IA pour catégoriser automatiquement
les transactions de leurs clients (Alimentation, Transport, Loisirs...).
Ce projet simule la démarche QA d'une squad produit : **comment tester
la fiabilité, la robustesse et la stabilité d'un tel modèle dans le temps ?**

## 📊 Résultats

| Métrique | Valeur | Seuil |
|---|---|---|
| Accuracy globale | **89.66%** | ≥ 80% |
| F1-Score macro | **89.56%** | ≥ 75% |
| Accuracy nouveaux marchands | **50%** | ≥ 50% |
| Tests automatisés | **26 / 26** ✅ | 100% |

## 🧪 Stratégie de tests

### 1. Tests de précision (`test_accuracy.py`)
Valide que le modèle respecte des **seuils contractuels** par catégorie.
Approche orientée SLA : chaque catégorie a son propre seuil de F1-score.

### 2. Tests de cas limites (`test_edge_cases.py`)
Teste la **robustesse technique** du modèle :
- Transactions ambiguës (Apple Store vs Apple TV, FNAC vs Pharmacie Leclerc)
- Inputs extrêmes (description vide, numérique, caractères spéciaux, 1000 chars)
- Calibration des probabilités (`predict_proba`)

### 3. Tests de drift (`test_drift.py`)
Simule la **dérive des données** dans le temps :
- Nouveaux marchands apparus après l'entraînement (Temu, Shein, Mistral AI...)
- Variations de format des libellés (minuscules, prefixes SEPA, typos)
- Stabilité sous distribution shift (simulation Black Friday)
- Calibration de la confiance sur l'inconnu

## 🏗️ Architecture

qa-ai-model-testing/

├── data/

│   └── transactions.csv      # 143 transactions simulées, 7 catégories

├── model/

│   └── categorizer.py        # Pipeline sklearn (TF-IDF char n-grams + Random Forest)

├── tests/

│   ├── conftest.py           # Fixture session : entraînement unique

│   ├── test_accuracy.py      # 6 tests — seuils contractuels

│   ├── test_edge_cases.py    # 14 tests — robustesse et cas limites

│   └── test_drift.py         # 6 tests — détection de dérive

├── reports/

│   ├── generate_report.py    # Générateur de dashboard qualité HTML

│   ├── quality_report.html   # Dashboard métier (généré)

│   └── pytest_report.html    # Rapport pytest (généré)

├── Dockerfile

└── docker-compose.yml

## 🚀 Lancement

### Prérequis
- Docker Desktop

### Un seul commande

```bash
docker-compose up
```

Lance les 26 tests et génère les rapports qualité dans `reports/`.

### Commandes individuelles

```bash
# Tests uniquement
docker-compose run --rm qa-tests pytest tests/ -v

# Tests d'accuracy
docker-compose run --rm qa-tests pytest tests/test_accuracy.py -v

# Tests de drift avec détail
docker-compose run --rm qa-tests pytest tests/test_drift.py -v -s

# Rapport qualité uniquement
docker-compose run --rm qa-tests python reports/generate_report.py
```

## 🤖 Modèle

Pipeline sklearn en deux étapes :

1. **Feature extraction** — combinaison de :
   - TF-IDF sur caractères (n-grams 3-5) — capture les patterns morphologiques
   - Keyword features — connaissance domaine bancaire explicite

2. **Classification** — Random Forest (200 estimateurs, class_weight=balanced)

Le modèle est entraîné à chaque run Docker (non versionné).
Accuracy reproductible grâce au `random_state=42`.

## 💡 Points clés QA

- **Seuils contractuels par catégorie** — pas juste une accuracy globale
- **Tests de drift proactifs** — anticipe la dégradation avant la prod
- **Rapport métier HTML** — lisible par un PO ou Data Scientist
- **Pipeline CI-ready** — `docker-compose up` = run complet reproductible
- **Calibration de confiance** — `predict_proba` exposé et testé

## 🔗 Projets liés

- [qa-mcp-playwright](https://github.com/otshudi-n-koy/qa-mcp-playwright)
- [qa-genai-toolkit](https://github.com/otshudi-n-koy/qa-genai-toolkit)
- [rfe-api-test-demo](https://github.com/otshudi-n-koy/rfe-api-test-demo)

---

*N'Koy Otshudi — QA Senior Automation Engineer*
*[nkoyotshudi.fr](https://nkoyotshudi.fr)*