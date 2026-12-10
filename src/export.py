"""Étape 5 - Export des prédictions, des métriques et des variables en CSV pour le tableau de bord.

Le tableau de bord lit uniquement ces CSV : il n'a pas besoin de Spark.
"""
import csv
import os

from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from config import METRICS_PATH, PREDICTIONS_DIR

VARIABLES_PATH = "outputs/variables.csv"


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


def noms_des_variables(pred, colonne="features_brutes"):
    """Nom de chaque case du vecteur de variables, dans l'ordre (métadonnées du VectorAssembler)."""
    meta = pred.schema[colonne].metadata.get("ml_attr", {})
    if "attrs" not in meta:
        return [f"x{i}" for i in range(meta.get("num_attrs", 0))]
    tous = [a for groupe in meta["attrs"].values() for a in groupe]
    return [a["name"] for a in sorted(tous, key=lambda a: a["idx"])]


def exporter_variables(modele, pred, semaines, algo):
    """Poids (régression logistique) ou importance (Random Forest) de chaque variable."""
    final = modele.stages[-1]
    if algo == "regression_logistique":
        valeurs, mesure = final.coefficients.toArray(), "poids"
    else:
        valeurs, mesure = final.featureImportances.toArray(), "importance"
    return [{"horizon_semaines": semaines, "modele": algo, "variable": nom,
             "mesure": mesure, "valeur": float(v)}
            for nom, v in zip(noms_des_variables(pred), valeurs)]


def ecrire_variables(lignes):
    os.makedirs(os.path.dirname(VARIABLES_PATH), exist_ok=True)
    with open(VARIABLES_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["horizon_semaines", "modele", "variable", "mesure", "valeur"])
        w.writeheader()
        w.writerows(lignes)
