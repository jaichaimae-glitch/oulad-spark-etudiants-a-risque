"""Étape 5 - Export des prédictions et des métriques en CSV pour le tableau de bord."""
import csv
import os

from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from config import HORIZONS, METRICS_PATH, PREDICTIONS_DIR


def exporter_predictions(pred, semaines, algo):
    sortie = (pred
              .withColumn("probabilite_risque", vector_to_array("probability")[1])
              .select(F.lit(semaines).alias("horizon_semaines"), F.lit(algo).alias("modele"),
                      "code_module", "code_presentation", "id_student",
                      "probabilite_risque", F.col("prediction").cast("int").alias("prediction"),
                      "label", "clics_total", "jours_actifs", "nb_devoirs_rendus", "note_moyenne"))
    (sortie.coalesce(1).write.mode("overwrite").option("header", True)
     .csv(f"{PREDICTIONS_DIR}/S{semaines}_{algo}"))


def exporter_metriques(lignes):
    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["horizon_semaines", "modele", "rappel", "precision", "f1", "auc"])
        w.writeheader()
        w.writerows(lignes)
