"""Rôle B, amélioration 2 - Simule l'arrivée des clics jour après jour.

Écrit un fichier JSON par jour de cours dans data/flux/entree/, avec une pause entre
deux jours : c'est la « source » lue en continu par streaming_score.py.
Chaque événement a la forme d'une ligne de studentVle jointe à vle :
code_module, code_presentation, id_student, date, activity_type, sum_click.

- Si les tables Parquet du rôle A existent (data/parquet/studentVle et vle), on rejoue
  les vrais clics des présentations de test (2014), en lecture seule.
- Sinon, on génère des clics factices pour les étudiants de test de la table factice.

Usage (dans le conteneur, dans un 2e terminal, après avoir lancé streaming_score.py) :
    spark-submit --driver-memory 2g src/streaming_simulateur.py [pause_en_secondes]
"""
import os
import sys
import time

import numpy as np
from pyspark.sql import functions as F

from config import FEATURES_DIR, HORIZONS, PARQUET_DIR, SEED, TEST_PRESENTATIONS
from spark_session import get_spark

ENTREE = "data/flux/entree"
DERNIER_JOUR = 56   # on rejoue les 8 premières semaines
TYPES = ["forumng", "oucontent", "quiz", "resource", "homepage", "subpage"]


def clics_reels(spark):
    """Vrais clics 2014 (tables du rôle A, uniquement lues)."""
    vle = spark.read.parquet(f"{PARQUET_DIR}/vle").select("id_site", "activity_type")
    return (spark.read.parquet(f"{PARQUET_DIR}/studentVle")
            .filter(F.col("code_presentation").isin(TEST_PRESENTATIONS) & (F.col("date") < DERNIER_JOUR))
            .join(vle, "id_site")
            # les clics d'avant le début du cours (date < 0) gardent leur vraie date : ils sont envoyés
            # avec le fichier du jour 0, comme dans src/indicateurs.py qui les compte aussi
            .groupBy("code_module", "code_presentation", "id_student", "date", "activity_type")
            .agg(F.sum("sum_click").cast("int").alias("sum_click"))
            .toPandas())


def clics_factices(spark):
    """Clics inventés à partir de la table factice. Ses tables S2, S4 et S8 sont tirées
    indépendamment (un même id n'y désigne pas le même étudiant) : on génère donc les clics de
    chaque ligne de test de chaque horizon, au rythme de ses jours_actifs, pour que le score
    en continu retrouve des valeurs cohérentes avec la table qu'il utilise."""
    import pandas as pd
    rng = np.random.default_rng(SEED)
    lignes = []
    for semaines, limite in HORIZONS.items():
        base = (spark.read.parquet(f"{FEATURES_DIR}/S{semaines}")
                .filter(F.col("code_presentation").isin(TEST_PRESENTATIONS))
                .select("code_module", "code_presentation", "id_student", "jours_actifs", "label")
                .toPandas())
        for r in base.itertuples():
            p = min(r.jours_actifs / limite, 1.0)
            # la moitié des étudiants à risque décroche : plus aucun clic après un jour tiré au hasard
            fin = int(rng.integers(limite // 2, DERNIER_JOUR)) if r.label == 1 and rng.random() < 0.5 else DERNIER_JOUR
            for jour in np.flatnonzero(rng.random(fin) < p):
                lignes.append((r.code_module, r.code_presentation, r.id_student, int(jour),
                               TYPES[rng.integers(len(TYPES))], int(rng.poisson(14)) + 1))
    return pd.DataFrame(lignes, columns=["code_module", "code_presentation", "id_student",
                                         "date", "activity_type", "sum_click"])


def main():
    pause = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
    spark = get_spark("oulad-simulateur")
    reel = os.path.exists(f"{PARQUET_DIR}/studentVle")
    clics = clics_reels(spark) if reel else clics_factices(spark)
    spark.stop()
    print(f"{len(clics)} événements {'réels' if reel else 'factices'} à rejouer sur {DERNIER_JOUR} jours")

    os.makedirs(ENTREE, exist_ok=True)   # vidé par streaming_score.py à son démarrage
    for jour in range(DERNIER_JOUR):
        du_jour = clics[clics.date <= 0] if jour == 0 else clics[clics.date == jour]
        # écriture dans un fichier caché puis renommage : le flux ne lit jamais un fichier à moitié écrit
        tmp = f"{ENTREE}/.jour_{jour:03d}.tmp"
        du_jour.to_json(tmp, orient="records", lines=True)
        os.rename(tmp, f"{ENTREE}/jour_{jour:03d}.json")
        print(f"jour {jour:2d} : {len(du_jour)} événements envoyés")
        time.sleep(pause)


if __name__ == "__main__":
    main()
