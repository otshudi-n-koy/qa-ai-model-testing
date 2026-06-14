import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from model.categorizer import train, predict
from datetime import datetime
import json
import os

REPORT_PATH = "reports/quality_report.html"
METRICS_PATH = "reports/metrics.json"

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


def compute_metrics():
    df = pd.read_csv("data/transactions.csv")
    X, y = df["description"], df["category"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline, accuracy, _ = train(save=True)
    y_pred = pipeline.predict(X_test)

    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    categories = sorted(y_test.unique())
    f1_per_cat = dict(zip(
        categories,
        f1_score(y_test, y_pred, labels=categories, average=None, zero_division=0)
    ))

    # Drift metrics
    drift_results = []
    for desc, expected in NEW_MERCHANTS:
        predicted = predict(desc)
        drift_results.append({
            "description": desc,
            "expected": expected,
            "predicted": predicted,
            "correct": predicted == expected
        })
    drift_accuracy = sum(r["correct"] for r in drift_results) / len(drift_results)

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "accuracy": round(float(accuracy), 4),
        "f1_macro": round(float(f1_macro), 4),
        "f1_per_category": {k: round(float(v), 4) for k, v in f1_per_cat.items()},
        "drift_accuracy": round(float(drift_accuracy), 4),
        "drift_results": drift_results,
        "dataset_size": len(df),
        "test_size": len(X_test),
    }


def f1_color(score):
    if score >= 0.85:
        return "#22c55e"  # vert
    elif score >= 0.70:
        return "#f59e0b"  # orange
    else:
        return "#ef4444"  # rouge


def generate_html(metrics):
    cats = metrics["f1_per_category"]
    cat_rows = ""
    for cat, score in cats.items():
        color = f1_color(score)
        bar = int(score * 100)
        cat_rows += f"""
        <tr>
            <td>{cat}</td>
            <td>
                <div style="background:#e5e7eb;border-radius:4px;height:20px;width:100%">
                    <div style="background:{color};width:{bar}%;height:20px;
                                border-radius:4px;transition:width 0.3s"></div>
                </div>
            </td>
            <td style="color:{color};font-weight:600">{score:.2%}</td>
        </tr>"""

    drift_rows = ""
    for r in metrics["drift_results"]:
        icon = "✅" if r["correct"] else "❌"
        bg = "#f0fdf4" if r["correct"] else "#fef2f2"
        drift_rows += f"""
        <tr style="background:{bg}">
            <td>{icon}</td>
            <td><code>{r['description']}</code></td>
            <td>{r['expected']}</td>
            <td>{r['predicted']}</td>
        </tr>"""

    acc_color = f1_color(metrics["accuracy"])
    f1_color_ = f1_color(metrics["f1_macro"])
    drift_color = f1_color(metrics["drift_accuracy"])

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>QA Quality Report — Catégorisation Bancaire</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                background: #f8fafc; color: #1e293b; padding: 2rem; }}
        .header {{ background: linear-gradient(135deg, #1e40af, #3b82f6);
                   color: white; padding: 2rem; border-radius: 12px; margin-bottom: 2rem; }}
        .header h1 {{ font-size: 1.8rem; margin-bottom: 0.5rem; }}
        .header p {{ opacity: 0.85; font-size: 0.95rem; }}
        .kpis {{ display: grid; grid-template-columns: repeat(3, 1fr);
                 gap: 1rem; margin-bottom: 2rem; }}
        .kpi {{ background: white; border-radius: 10px; padding: 1.5rem;
                box-shadow: 0 1px 3px rgba(0,0,0,0.1); text-align: center; }}
        .kpi .value {{ font-size: 2.5rem; font-weight: 700; }}
        .kpi .label {{ font-size: 0.85rem; color: #64748b; margin-top: 0.25rem; }}
        .section {{ background: white; border-radius: 10px; padding: 1.5rem;
                    box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 1.5rem; }}
        .section h2 {{ font-size: 1.1rem; margin-bottom: 1rem;
                       padding-bottom: 0.5rem; border-bottom: 2px solid #e2e8f0; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
        th {{ text-align: left; padding: 0.5rem; color: #64748b;
              font-weight: 600; border-bottom: 1px solid #e2e8f0; }}
        td {{ padding: 0.6rem 0.5rem; border-bottom: 1px solid #f1f5f9; }}
        code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px;
                font-size: 0.85rem; }}
        .badge {{ display: inline-block; padding: 2px 8px; border-radius: 12px;
                  font-size: 0.8rem; font-weight: 600; }}
        .footer {{ text-align: center; color: #94a3b8; font-size: 0.8rem;
                   margin-top: 2rem; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🏦 QA Quality Report — Catégorisation Bancaire</h1>
        <p>Généré le {metrics['timestamp']} &nbsp;|&nbsp;
           Dataset : {metrics['dataset_size']} transactions &nbsp;|&nbsp;
           Test set : {metrics['test_size']} transactions</p>
    </div>

    <div class="kpis">
        <div class="kpi">
            <div class="value" style="color:{acc_color}">{metrics['accuracy']:.2%}</div>
            <div class="label">Accuracy globale</div>
        </div>
        <div class="kpi">
            <div class="value" style="color:{f1_color_}">{metrics['f1_macro']:.2%}</div>
            <div class="label">F1-Score macro</div>
        </div>
        <div class="kpi">
            <div class="value" style="color:{drift_color}">{metrics['drift_accuracy']:.2%}</div>
            <div class="label">Accuracy nouveaux marchands</div>
        </div>
    </div>

    <div class="section">
        <h2>📊 F1-Score par catégorie</h2>
        <table>
            <tr><th>Catégorie</th><th>Score</th><th>Valeur</th></tr>
            {cat_rows}
        </table>
    </div>

    <div class="section">
        <h2>🔄 Détection de drift — Nouveaux marchands</h2>
        <table>
            <tr><th></th><th>Transaction</th><th>Attendu</th><th>Prédit</th></tr>
            {drift_rows}
        </table>
    </div>

    <div class="footer">
        qa-ai-model-testing · N'Koy Otshudi · QA Senior Automation Engineer
    </div>
</body>
</html>"""
    return html


def generate_report():
    os.makedirs("reports", exist_ok=True)
    print("⏳ Calcul des métriques...")
    metrics = compute_metrics()

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"✅ Métriques sauvegardées : {METRICS_PATH}")

    html = generate_html(metrics)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"✅ Rapport généré : {REPORT_PATH}")
    print(f"\n📈 Résumé :")
    print(f"   Accuracy       : {metrics['accuracy']:.2%}")
    print(f"   F1-macro       : {metrics['f1_macro']:.2%}")
    print(f"   Drift accuracy : {metrics['drift_accuracy']:.2%}")


if __name__ == "__main__":
    generate_report()