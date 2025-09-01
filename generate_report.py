# generate_report.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch

# -- Répertoires
ROOT = os.path.abspath(os.path.dirname(__file__))
CHARTS_DIR = os.path.join(ROOT, "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)

# -- Charger un dataset (ici on utilise Breast Cancer de sklearn comme exemple)
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y_raw = pd.Series(data.target)  # NOTE: 0 = malignant (on considérera comme "panne"), 1 = benign (normal)

# Remappage : on veut y_panne = 1 si panne, 0 sinon
y = (y_raw == 0).astype(int)

# -- Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -- Entraînement (RandomForest)
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# -- Rapports métriques
print("=== Classification report ===")
print(classification_report(y_test, y_pred))

# -- Matrice de confusion (sauvegarde image)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.title('Matrice de confusion')
plt.colorbar()
xticks = [0,1]
plt.xticks(xticks, ['Pas de panne','Panne'])
plt.yticks(xticks, ['Pas de panne','Panne'])
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i,j], ha='center', va='center', color='black', fontsize=12)
plt.xlabel('Prédiction')
plt.ylabel('Vérité terrain')
plt.tight_layout()
cm_path = os.path.join(CHARTS_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()

# -- Courbe ROC
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(5,4))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0,1], [0,1], linestyle='--')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.title('ROC Curve')
plt.legend(loc='lower right')
roc_path = os.path.join(CHARTS_DIR, "roc_curve.png")
plt.savefig(roc_path, dpi=150)
plt.close()

# -- Analyse financière (coûts)
C_PANNE = 5000     # coût d'une panne non prise en charge
C_MAINT = 1000     # coût d'une maintenance préventive (ou fausse alerte)

def cost_row(vrai, pred):
    if vrai == 1 and pred == 1:
        return C_MAINT       # panne détectée -> maintenance faite
    elif vrai == 1 and pred == 0:
        return C_PANNE       # panne ratée -> coût lourd
    elif vrai == 0 and pred == 1:
        return C_MAINT       # fausse alerte -> maintenance inutile
    else:
        return 0

results = pd.DataFrame({"Vérité": y_test.values, "Prédiction": y_pred})
results["Coût"] = results.apply(lambda r: cost_row(r["Vérité"], r["Prédiction"]), axis=1)

cout_ia = int(results["Coût"].sum())
cout_reactif = int(y_test.sum() * C_PANNE)
economies = cout_reactif - cout_ia

print(f"Coût stratégie réactive : {cout_reactif} €")
print(f"Coût stratégie IA       : {cout_ia} €")
print(f"Économies (réactive - IA): {economies} €")

# -- Graphique comparaison coûts
plt.figure(figsize=(5,4))
plt.bar(["Réactive", "IA Prédictive"], [cout_reactif, cout_ia])
plt.ylabel("Coût total (€)")
plt.title("Comparaison des stratégies")
cost_plot_path = os.path.join(CHARTS_DIR, "cost_comparison.png")
plt.tight_layout()
plt.savefig(cost_plot_path, dpi=150)
plt.close()

# -- Génération du PDF
pdf_path = os.path.join(ROOT, "rapport_maintenance_finance.pdf")
doc = SimpleDocTemplate(pdf_path, pagesize=A4)
styles = getSampleStyleSheet()
elements = []

elements.append(Paragraph("Rapport de Maintenance Prédictive avec Impact Financier", styles["Title"]))
elements.append(Spacer(1, 12))
elements.append(Paragraph(f"Coût stratégie réactive : {cout_reactif:,} €", styles["Normal"]))
elements.append(Paragraph(f"Coût stratégie IA       : {cout_ia:,} €", styles["Normal"]))
elements.append(Paragraph(f"Économies              : {economies:,} €", styles["Normal"]))
elements.append(Spacer(1, 12))

# Inclure les images si présentes
for img_path in [cm_path, roc_path, cost_plot_path]:
    if os.path.exists(img_path):
        elements.append(Image(img_path, width=6*inch, height=3*inch))
        elements.append(Spacer(1, 12))

doc.build(elements)
print("✅ PDF généré :", pdf_path)
