"""Rôle B, étape 2 - Table d'indicateurs factice au format du contrat.

Génère data/features/S2, S4 et S8 avec les 28 colonnes convenues et des valeurs
aléatoires (mais liées entre elles : moins d'activité = plus de risque), pour
développer les modèles et le tableau de bord avant d'avoir les vraies tables.
Les vraies tables du rôle A remplaceront simplement ces dossiers.

Usage (dans le conteneur) : spark-submit --driver-memory 4g src/table_factice.py
"""
import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from config import FEATURES_DIR, HORIZONS, SEED
from spark_session import get_spark

COLONNES = [
    "horizon_semaines", "code_module", "code_presentation", "id_student", "gender", "region",
    "highest_education", "imd_band", "age_band", "num_of_prev_attempts", "studied_credits",
    "disability", "date_registration", "label", "clics_total", "jours_actifs",
    "clics_derniere_semaine", "clics_forum", "clics_contenu", "clics_quiz", "clics_ressource",
    "clics_accueil", "jours_depuis_derniere_activite", "nb_devoirs_dus", "nb_devoirs_rendus",
    "nb_retards", "nb_devoirs_manquants", "note_moyenne",
]


def generer(semaines, n=5000, seed=SEED):
    L = HORIZONS[semaines]
    rng = np.random.default_rng(seed)
    label = rng.binomial(1, 0.5, n)
    # Les étudiants à risque sont moins actifs : l'intensité dépend du label
    intensite = np.where(label == 1, rng.gamma(1.5, 2.0, n), rng.gamma(3.0, 3.0, n))
    jours_actifs = np.minimum(rng.poisson(intensite * L / 14), L)
    clics_total = rng.poisson(jours_actifs * 15)
    parts = rng.dirichlet([3, 4, 2, 2, 5], n)
    clics_types = (parts * clics_total[:, None]).astype(int)
    nb_dus = np.full(n, max(0, semaines // 4))
    p_rendu = np.where(label == 1, 0.5, 0.9)
    nb_rendus = rng.binomial(nb_dus, p_rendu)
    notes = np.where(label == 1, rng.normal(55, 18, n), rng.normal(75, 12, n)).clip(0, 100)

    df = pd.DataFrame({
        "horizon_semaines": semaines,
        "code_module": rng.choice(list("ABCDEFG"), n),
        "code_presentation": rng.choice(["2013B", "2013J", "2014B", "2014J"], n),
        "id_student": np.arange(100000, 100000 + n),
        "gender": rng.choice(["M", "F"], n),
        "region": rng.choice(["London Region", "Scotland", "Wales", "North Region"], n),
        "highest_education": rng.choice(["A Level or Equivalent", "Lower Than A Level", "HE Qualification"], n),
        "imd_band": rng.choice(["0-10%", "10-20%", "30-40%", "50-60%", "90-100%", "Inconnu"], n),
        "age_band": rng.choice(["0-35", "35-55", "55<="], n, p=[0.7, 0.28, 0.02]),
        "num_of_prev_attempts": rng.poisson(0.2, n),
        "studied_credits": rng.choice([30, 60, 90, 120], n),
        "disability": rng.choice(["N", "Y"], n, p=[0.9, 0.1]),
        "date_registration": rng.integers(-180, 10, n).astype(float),
        "label": label,
        "clics_total": clics_total,
        "jours_actifs": jours_actifs,
        "clics_derniere_semaine": (clics_total * rng.uniform(0, 0.5, n)).astype(int),
        "clics_forum": clics_types[:, 0],
        "clics_contenu": clics_types[:, 1],
        "clics_quiz": clics_types[:, 2],
        "clics_ressource": clics_types[:, 3],
        "clics_accueil": clics_types[:, 4],
        "jours_depuis_derniere_activite": np.where(jours_actifs > 0, rng.integers(1, L + 1, n), L + 30),
        "nb_devoirs_dus": nb_dus,
        "nb_devoirs_rendus": nb_rendus,
        "nb_retards": rng.binomial(nb_rendus, 0.15),
        "nb_devoirs_manquants": nb_dus - nb_rendus,
        "note_moyenne": np.where(nb_rendus > 0, notes.round(1), np.nan),
    })
    df.loc[rng.random(n) < 0.01, "date_registration"] = np.nan
    return df[COLONNES]


def main():
    spark = get_spark("oulad-table-factice")
    for semaines in HORIZONS:
        pdf = generer(semaines, seed=SEED + semaines)
        sdf = spark.createDataFrame(pdf)
        for c in ["date_registration", "note_moyenne"]:  # NaN pandas -> valeur vide Spark
            sdf = sdf.withColumn(c, F.when(F.isnan(c), None).otherwise(F.col(c)))
        sdf.write.mode("overwrite").parquet(f"{FEATURES_DIR}/S{semaines}")
        print(f"S{semaines} factice : {sdf.count()} lignes, {len(sdf.columns)} colonnes")
    spark.stop()


if __name__ == "__main__":
    main()
