"""Paramètres communs du pipeline."""

RAW_DIR = "data/raw"            # CSV OULAD bruts
PARQUET_DIR = "data/parquet"    # tables nettoyées
FEATURES_DIR = "data/features"  # indicateurs par horizon
PREDICTIONS_DIR = "outputs/predictions"
METRICS_PATH = "outputs/metriques.csv"

# Horizon de prédiction (en semaines) -> date limite en jours depuis le début du module
HORIZONS = {2: 14, 4: 28, 8: 56}

# Découpage temporel imposé : entraînement 2013, test 2014
TRAIN_PRESENTATIONS = ["2013B", "2013J"]
TEST_PRESENTATIONS = ["2014B", "2014J"]

# Étiquette : 1 = à risque, 0 = réussite
RISQUE = ["Fail", "Withdrawn"]
REUSSITE = ["Pass", "Distinction"]

SEED = 42
