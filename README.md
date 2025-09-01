# Robot Maintenance Finance 🤖💰

Ce projet combine IA (Random Forest) et analyse financière pour optimiser la stratégie de maintenance des machines.
Il montre une preuve de concept : prédiction de pannes + estimation financière (coûts vs économies).

Fichiers importants :
- `generate_report.py` : script qui entraîne un modèle toy, calcule les coûts et génère `rapport_maintenance_finance.pdf`.
- `charts/` : graphiques (matrice de confusion, ROC, comparaison coûts).
- `rapport_maintenance_finance.pdf` : rapport généré automatiquement.

Installation :
1. python3 + venv
2. venv\Scripts\activate
3. pip install -r requirements.txt
4. python generate_report.py
