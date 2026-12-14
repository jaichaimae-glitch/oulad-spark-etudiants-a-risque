"""Étape 5 - Export des prédictions, des métriques et des variables en CSV pour le tableau de bord.

Le tableau de bord lit uniquement ces CSV : il n'a pas besoin de Spark.
"""
import csv
import os

from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from config import METRICS_PATH, PREDICTIONS_DIR

VARIABLES_PATH = "outputs/variables.csv"
EXPLICATIONS_DIR = "outputs/explications"


def score_de_risque(pred):
    """Probabilité d'être à risque. Le SVM linéaire ne donne pas de probabilité mais une marge
    (rawPrediction) : on la ramène entre 0 et 1 par une sigmoïde. L'ordre des étudiants (donc la
    courbe ROC) ne change pas, mais ce score n'est pas une vraie probabilité calibrée."""
    if "probability" in pred.columns:
        return vector_to_array("probability")[1]
    return 1 / (1 + F.exp(-vector_to_array("rawPrediction")[1]))


def exporter_predictions(pred, semaines, algo):
    sortie = (pred
              .withColumn("probabilite_risque", score_de_risque(pred))
              .select(F.lit(semaines).alias("horizon_semaines"), F.lit(algo).alias("modele"),
                      "code_module", "code_presentation", "id_student",
                      "probabilite_risque", F.col("prediction").cast("int").alias("prediction"),
                      "label", "clics_total", "jours_actifs", "nb_devoirs_rendus", "note_moyenne",
                      # attributs de profil gardés pour l'analyse d'équité (equite.py, onglet Équité)
                      "gender", "age_band", "disability", "imd_band"))
    (sortie.coalesce(1).write.mode("overwrite").option("header", True)
     .csv(f"{PREDICTIONS_DIR}/S{semaines}_{algo}"))


def ecrire_csv(chemin, lignes):
    """Écrit une liste de dictionnaires dans un CSV (colonnes dans l'ordre du premier dictionnaire)."""
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)


def exporter_metriques(lignes):
    """Une ligne par horizon et par modèle : rappel, précision, F1, AUC et temps d'exécution."""
    colonnes = ["horizon_semaines", "modele", "rappel", "precision", "f1", "auc",
                "temps_entrainement_s", "temps_prediction_s", "n_train", "n_test"]
    ecrire_csv(METRICS_PATH, [{c: l.get(c) for c in colonnes} for l in lignes])


def noms_des_variables(pred, colonne="features_brutes"):
    """Nom de chaque case du vecteur de variables, dans l'ordre (métadonnées du VectorAssembler)."""
    meta = pred.schema[colonne].metadata.get("ml_attr", {})
    if "attrs" not in meta:
        return [f"x{i}" for i in range(meta.get("num_attrs", 0))]
    tous = [a for groupe in meta["attrs"].values() for a in groupe]
    return [a["name"] for a in sorted(tous, key=lambda a: a["idx"])]


def exporter_variables(modele, pred, semaines, algo):
    """Poids (modèles linéaires) ou importance (modèles à arbres) de chaque variable."""
    final = modele.stages[-1]
    if hasattr(final, "coefficients"):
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


def exporter_explications(modele, pred, semaines, n=3):
    """Amélioration 1 - Les n raisons principales du risque de chaque étudiant (régression logistique).

    Dans la régression logistique, le score d'un étudiant est la somme des contributions
    poids_j x z_j, où z_j est la variable j centrée-réduite (écart à l'étudiant moyen).
    Une contribution positive pousse vers « à risque ». On garde les n plus fortes.
    Tout est fait avec des fonctions intégrées de Spark (pas d'UDF), comme le recommande le cours.
    """
    noms = noms_des_variables(pred)
    poids = modele.stages[-1].coefficients.toArray().tolist()
    z = vector_to_array("features")
    elements = F.transform(
        F.sequence(F.lit(0), F.lit(len(noms) - 1)),
        lambda i: F.struct(
            (z[i] * F.element_at(F.array(*[F.lit(w) for w in poids]), i + 1)).alias("contribution"),
            F.element_at(F.array(*[F.lit(nm) for nm in noms]), i + 1).alias("variable"),
            z[i].alias("z")))
    # Tri décroissant sur la contribution (premier champ de la structure), puis les n premières positives
    top = F.slice(F.filter(F.sort_array(elements, asc=False), lambda e: e["contribution"] > 0), 1, n)
    sortie = pred.select(F.lit(semaines).alias("horizon_semaines"), "code_module", "code_presentation",
                         "id_student", top.alias("top"))
    for k in range(n):
        e = F.col("top")[k]
        sortie = (sortie.withColumn(f"raison_{k + 1}", e["variable"])
                        .withColumn(f"contribution_{k + 1}", F.round(e["contribution"], 3))
                        .withColumn(f"ecart_{k + 1}", F.round(e["z"], 2)))
    (sortie.drop("top").coalesce(1).write.mode("overwrite").option("header", True)
     .csv(f"{EXPLICATIONS_DIR}/S{semaines}"))
