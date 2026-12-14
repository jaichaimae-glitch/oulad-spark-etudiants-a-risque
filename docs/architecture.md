# Architecture du pipeline

Projet Spark · JAI Chaimae et BOUADOU Hasnaa

```mermaid
flowchart TD
    A["CSV OULAD<br/>7 fichiers, ~32 000 inscriptions, plus de 10 M lignes de clics"]
    subgraph D["Docker : Spark local + Jupyter"]
        B["Ingestion PySpark<br/>src/ingestion.py · schémas explicites"]
        C["Nettoyage et stockage Parquet<br/>src/nettoyage.py"]
        E["Indicateurs S2, S4, S8 (Spark SQL)<br/>src/indicateurs.py · données coupées à J+14, J+28, J+56"]
        F["Modèles MLlib<br/>src/modeles.py · LogReg, arbre, Random Forest, GBT, SVM linéaire<br/>StandardScaler, déséquilibre, CrossValidator, temps"]
        G["Prédictions exportées en CSV<br/>src/export.py"]
    end
    H["Tableau de bord Streamlit<br/>dashboard/app.py"]
    A --> B --> C --> E --> F --> G --> H
```

| Étape | Fichier | Entrée | Sortie |
| --- | --- | --- | --- |
| Ingestion | `src/ingestion.py` | `data/raw/*.csv` | DataFrames typés |
| Nettoyage | `src/nettoyage.py` | DataFrames | `data/parquet/` |
| Indicateurs | `src/indicateurs.py` | `data/parquet/` | `data/features/S2`, `S4`, `S8` |
| Modèles | `src/modeles.py` | `data/features/` | 15 modèles (5 algorithmes × 3 horizons), avec temps d'entraînement et de prédiction |
| Déséquilibre | `src/desequilibre.py` | `data/features/` | `outputs/desequilibre.csv` (sans correction / pondération / sous-échantillonnage) |
| Optimisation | `src/validation_croisee.py` | `data/features/` | `outputs/validation_croisee.csv` (CrossValidator, 3 plis) |
| Passage à l'échelle | `src/passage_echelle.py` | `data/features/` | `outputs/passage_echelle.csv` (25/50/100 % des données, 1/2/4 cœurs) |
| Export | `src/export.py` | prédictions | `outputs/predictions/`, `outputs/metriques.csv` |
| Tableau de bord | `dashboard/app.py` | `outputs/` | application web (port 8501) |

`src/pipeline.py` enchaîne toutes les étapes. `src/config.py` regroupe les chemins, les horizons et le découpage 2013 / 2014.
