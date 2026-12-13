"""Rôle B, amélioration 3 - Prédire QUAND l'étudiant décroche (analyse de survie).

Le classifieur dit « à risque ou non ». Ici on estime la semaine probable de désinscription
avec une régression de survie AFT (Accelerated Failure Time, loi de Weibull) de MLlib.

- durée    : jour de désinscription (date_unregistration), ou fin du module si l'étudiant ne
             s'est pas désinscrit ;
- événement: 1 si l'étudiant s'est désinscrit, 0 sinon (observation « censurée » : on sait
             seulement qu'il n'a pas décroché avant la fin du module).
Sur les vraies données, garder les étudiants qui ne se désinscrivent jamais (censurés) repoussait
les prédictions après la fin du module : le modèle apprend donc sur ceux qui ont abandonné et
répond à « s'il abandonne, à quelle semaine ? ». Il est comparé à une référence naïve (la semaine
médiane d'abandon de 2013 annoncée à tous).

Les durées viennent des tables Parquet du rôle A (studentRegistration et courses, lues
seulement) ; si elles n'existent pas encore, on en génère des factices cohérentes avec la table
d'indicateurs factice. Même découpage : entraînement 2013, test 2014.

Usage (dans le conteneur) : spark-submit --driver-memory 4g src/survie.py
"""
import csv
import os

import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.feature import StandardScaler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.regression import AFTSurvivalRegression
from pyspark.sql import functions as F

from config import FEATURES_DIR, HORIZONS, PARQUET_DIR, SEED, TEST_PRESENTATIONS, TRAIN_PRESENTATIONS
from modeles import preparation, preparer_donnees
from spark_session import get_spark

SORTIE = "outputs/survie"
METRIQUES = "outputs/survie_metriques.csv"
CLES = ["code_module", "code_presentation", "id_student"]
QUANTILES = [0.25, 0.5, 0.75]
DUREE_MODULE_FACTICE = 260


def durees_reelles(spark):
    """Jour de désinscription (ou fin du module) pour chaque inscription, depuis les tables du rôle A."""
    reg = spark.read.parquet(f"{PARQUET_DIR}/studentRegistration")
    cours = spark.read.parquet(f"{PARQUET_DIR}/courses")
    return (reg.join(cours, ["code_module", "code_presentation"])
            .select(*CLES,
                    F.coalesce("date_unregistration", "module_presentation_length").cast("double").alias("duree"),
                    F.col("date_unregistration").isNotNull().cast("double").alias("evenement")))


def durees_factices(df, limite):
    """Durées inventées : les étudiants à risque peu actifs se désinscrivent plus souvent et plus
    tôt (comme dans OULAD, où les « Withdrawn » sont moins actifs que les « Fail ») ; les autres
    sont censurés à la fin du module."""
    u = F.rand(SEED)
    actif = F.col("jours_actifs") / F.lit(limite)            # part des jours où l'étudiant s'est connecté
    abandon = (F.col("label") == 1) & (F.rand(SEED + 1) < F.greatest(F.lit(0.9) - actif, F.lit(0.1)))
    delai = F.floor(F.pow(-F.log(u), 0.5) * (10 + 150 * actif))   # loi de Weibull
    return (df.withColumn("evenement", abandon.cast("double"))
              .withColumn("duree", F.when(abandon, F.least(F.lit(limite + 1) + delai,
                                                           F.lit(DUREE_MODULE_FACTICE - 1)))
                                     .otherwise(F.lit(DUREE_MODULE_FACTICE)).cast("double")))


def c_index(duree, evenement, risque):
    """Indice de concordance : parmi les paires comparables, part des cas où l'étudiant qui a
    décroché le premier avait bien le risque le plus élevé (0,5 = hasard, 1 = parfait).
    risque = moins la semaine prédite : plus le décrochage prévu est tôt, plus le risque est grand."""
    ok = total = 0.0
    for i in np.flatnonzero(evenement == 1):
        plus_tard = duree > duree[i]
        total += plus_tard.sum()
        ok += (risque[plus_tard] < risque[i]).sum() + 0.5 * (risque[plus_tard] == risque[i]).sum()
    return ok / total if total else float("nan")


def main():
    spark = get_spark("oulad-survie")
    reel = os.path.exists(f"{PARQUET_DIR}/studentRegistration")
    os.makedirs(SORTIE, exist_ok=True)
    lignes = []
    for semaines, limite in HORIZONS.items():
        df = preparer_donnees(spark.read.parquet(f"{FEATURES_DIR}/S{semaines}"))
        df = df.join(durees_reelles(spark), CLES) if reel else durees_factices(df, limite)
        # durée comptée à partir de la date de prédiction : on ne prédit que le futur
        df = df.withColumn("duree_restante", F.greatest(F.col("duree") - limite, F.lit(1.0)))
        # Deux étapes : le classifieur dit QUI est à risque, l'AFT dit QUAND, en répondant à la question
        # « s'il abandonne, à quelle semaine ? ». Il apprend donc sur les étudiants de 2013 qui se sont
        # désinscrits après la date de prédiction. Dans OULAD, plus de la moitié des étudiants à risque
        # échouent sans se désinscrire : les garder (censurés) repoussait toutes les prédictions après la
        # fin du module.
        train = df.filter(F.col("code_presentation").isin(TRAIN_PRESENTATIONS) & (F.col("evenement") == 1)).cache()
        test = df.filter(F.col("code_presentation").isin(TEST_PRESENTATIONS)).cache()

        aft = AFTSurvivalRegression(featuresCol="features", labelCol="duree_restante", censorCol="evenement",
                                    quantileProbabilities=QUANTILES, quantilesCol="quantiles",
                                    maxIter=300, tol=1e-6)
        modele = Pipeline(stages=preparation() + [
            StandardScaler(inputCol="features_brutes", outputCol="features", withMean=True, withStd=True),
            aft]).fit(train)
        q = vector_to_array("quantiles")
        pred = (modele.transform(test)
                .select(F.lit(semaines).alias("horizon_semaines"), *CLES, "label", "evenement", "duree",
                        *[F.ceil((F.lit(limite) + q[i]) / 7).cast("int").alias(n)
                          for i, n in enumerate(["semaine_tot", "semaine_probable", "semaine_tard"])])
                .toPandas())
        # semaine réelle de désinscription, seulement pour ceux qui ont décroché
        pred["semaine_reelle"] = np.where(pred.evenement == 1, np.ceil(pred.duree / 7), np.nan)

        # Évaluation sur les étudiants de 2014 qui se sont réellement désinscrits
        abandons = pred[pred.evenement == 1]
        ecart = (abandons.semaine_probable - abandons.semaine_reelle).abs()
        # Référence naïve : annoncer à tous la semaine médiane d'abandon de 2013. Le modèle doit faire mieux.
        mediane_2013 = float(np.ceil((train.approxQuantile("duree", [0.5], 0.001)[0]) / 7))
        ecart_reference = (abandons.semaine_reelle - mediane_2013).abs()
        lignes.append({"horizon_semaines": semaines,
                       "nb_abandons_entrainement": train.count(), "nb_abandons_test": len(abandons),
                       "erreur_mediane_semaines": round(float(ecart.median()), 1),
                       "erreur_mediane_reference": round(float(ecart_reference.median()), 1),
                       "part_a_2_semaines_pres": round(float((ecart <= 2).mean()), 3),
                       # alerte utile si l'abandon arrive après la semaine « au plus tôt » (quantile 25 %)
                       "part_alerte_a_temps": round(float((abandons.semaine_reelle >= abandons.semaine_tot).mean()), 3),
                       "c_index": round(c_index(abandons.duree.to_numpy(), abandons.evenement.to_numpy(),
                                                -abandons.semaine_probable.to_numpy().astype(float)), 3),
                       "donnees": "réelles" if reel else "factices"})
        pred.drop(columns="duree").to_csv(f"{SORTIE}/S{semaines}.csv", index=False)
        print(f"S{semaines} : " + ", ".join(f"{k}={v}" for k, v in lignes[-1].items()))
        train.unpersist(), test.unpersist()

    with open(METRIQUES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        w.writerows(lignes)
    print(f"Résultats dans {SORTIE}/ et {METRIQUES}")
    spark.stop()


if __name__ == "__main__":
    main()
