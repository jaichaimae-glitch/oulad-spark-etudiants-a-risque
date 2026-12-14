# Détection précoce des étudiants à risque avec Spark

Projet Big Data en binôme (décembre 2026).

**Binôme** : JAI Chaimae et BOUADOU Hasnaa

Pipeline PySpark qui repère, à 2, 4 et 8 semaines du début d'un module, les étudiants à risque d'échec ou d'abandon, à partir du jeu de données [OULAD](https://analyse.kmi.open.ac.uk/open_dataset).

## Architecture

```mermaid
flowchart TD
    A["CSV OULAD"]
    subgraph D["Docker : Spark local + Jupyter"]
        B["Ingestion PySpark<br/>src/ingestion.py"]
        C["Nettoyage et stockage Parquet<br/>src/nettoyage.py"]
        E["Indicateurs S2, S4, S8 (Spark SQL)<br/>src/indicateurs.py"]
        F["Modèles MLlib<br/>src/modeles.py"]
        G["Prédictions exportées en CSV<br/>src/export.py"]
    end
    H["Tableau de bord Streamlit<br/>dashboard/app.py"]
    A --> B --> C --> E --> F --> G --> H
```

Détail des étapes, entrées et sorties : [docs/architecture.md](docs/architecture.md).

## Démarrage

```bash
# 1. Télécharger OULAD et décompresser les 7 CSV dans data/raw/
# 2. Lancer Spark + Jupyter
docker compose up -d
# Jupyter : http://localhost:8888

# 3. Lancer tout le pipeline dans le conteneur
docker exec -it oulad-spark bash -c "cd work && spark-submit --driver-memory 4g src/pipeline.py"
# Tableau de bord : http://localhost:8501
```

Pour suivre un traitement pendant qu'il tourne (jobs, DAG, stages et shuffles), ouvrir l'interface Spark UI : http://localhost:4040.

Avec les données factices (rôle B, avant les vraies tables d'indicateurs) :

```bash
docker exec -it oulad-spark bash -c "cd work && spark-submit --driver-memory 4g src/table_factice.py && spark-submit --driver-memory 4g src/entrainer_et_exporter.py"
```

Expériences de comparaison des modèles (après `entrainer_et_exporter.py`, résultats dans les onglets « Les 5 modèles » et « Temps d'exécution ») :

```bash
docker exec -it oulad-spark bash -c "cd work && spark-submit --driver-memory 4g src/desequilibre.py"        # déséquilibre des classes
docker exec -it oulad-spark bash -c "cd work && spark-submit --driver-memory 4g src/validation_croisee.py"  # CrossValidator
docker exec -it oulad-spark bash -c "cd work && spark-submit --driver-memory 4g src/passage_echelle.py"     # 1/2/4 cœurs, 25/50/100 %
```

## Structure

| Dossier | Contenu |
| --- | --- |
| `data/raw/` | CSV OULAD bruts (non versionnés) |
| `data/parquet/` | Tables nettoyées (non versionnées) |
| `data/features/` | Indicateurs S2, S4, S8 (non versionnés) |
| `notebooks/` | Exploration et expériences |
| `src/` | Code du pipeline (ingestion, indicateurs, modèles) |
| `outputs/predictions/` | Prédictions exportées en CSV |
| `dashboard/` | Application Streamlit |
| `docs/` | Rapport et présentation |

## Règles du projet

- Les indicateurs n'utilisent que les données antérieures à la date de prédiction.
- Les étudiants déjà désinscrits à cette date sont exclus.
- Entraînement sur les sessions 2013, test sur les sessions 2014.
- Métriques : rappel, précision, F1-score, AUC.
