"""Rôle B, amélioration 4 - Équité : le modèle se trompe-t-il plus pour certains profils ?

Pour chaque horizon, chaque modèle et chaque groupe (genre, tranche d'âge, handicap, indice de
défavorisation imd_band), on compare sur 2014 :
  - le rappel      : part des étudiants réellement à risque qui sont signalés ;
  - la précision   : part des étudiants signalés qui sont réellement à risque ;
  - les faux négatifs : étudiants à risque NON signalés (ceux qu'on laisse sans aide) ;
  - le taux de signalement : part du groupe signalée.
Un écart de rappel important entre groupes veut dire qu'un groupe est moins bien protégé.

Lit les prédictions exportées (outputs/predictions/), écrit outputs/equite.csv.
Usage (dans le conteneur, après entrainer_et_exporter.py) : spark-submit --driver-memory 2g src/equite.py
"""
from functools import reduce

from pyspark.sql import functions as F

from config import PREDICTIONS_DIR
from spark_session import get_spark

ATTRIBUTS = {"gender": "Genre", "age_band": "Tranche d'âge", "disability": "Handicap", "imd_band": "Indice IMD"}
SORTIE = "outputs/equite.csv"


def par_groupe(pred, attribut):
    vp = F.sum(((F.col("prediction") == 1) & (F.col("label") == 1)).cast("int"))
    fp = F.sum(((F.col("prediction") == 1) & (F.col("label") == 0)).cast("int"))
    fn = F.sum(((F.col("prediction") == 0) & (F.col("label") == 1)).cast("int"))
    return (pred.groupBy("horizon_semaines", "modele", F.col(attribut).alias("groupe"))
            .agg(F.count("*").alias("effectif"), F.sum("label").alias("a_risque"),
                 vp.alias("vp"), fp.alias("fp"), fn.alias("fn"))
            .withColumn("attribut", F.lit(ATTRIBUTS[attribut])))


def main():
    spark = get_spark("oulad-equite")
    pred = (spark.read.option("header", True).option("inferSchema", True)
            .csv(f"{PREDICTIONS_DIR}/*/part-*.csv")
            .fillna("Inconnu", subset=list(ATTRIBUTS)))
    table = (reduce(lambda a, b: a.unionByName(b), [par_groupe(pred, a) for a in ATTRIBUTS])
             .withColumn("rappel", F.round(F.col("vp") / F.col("a_risque"), 3))
             .withColumn("precision", F.round(F.col("vp") / (F.col("vp") + F.col("fp")), 3))
             .withColumn("taux_faux_negatifs", F.round(F.col("fn") / F.col("a_risque"), 3))
             .withColumn("taux_signalement", F.round((F.col("vp") + F.col("fp")) / F.col("effectif"), 3))
             .select("horizon_semaines", "modele", "attribut", "groupe", "effectif", "a_risque",
                     "vp", "fp", "fn", "rappel", "precision", "taux_faux_negatifs", "taux_signalement")
             .orderBy("horizon_semaines", "modele", "attribut", "groupe"))
    resultat = table.toPandas()
    resultat.to_csv(SORTIE, index=False)

    # Résumé : plus grand écart de rappel entre groupes d'un même attribut (groupes de 30 étudiants ou plus)
    ecarts = (table.filter(F.col("a_risque") >= 30)
              .groupBy("horizon_semaines", "modele", "attribut")
              .agg(F.round(F.max("rappel") - F.min("rappel"), 3).alias("ecart_rappel"))
              .orderBy(F.desc("ecart_rappel")))
    ecarts.show(12, truncate=False)
    print(f"{len(resultat)} lignes écrites dans {SORTIE}")
    spark.stop()


if __name__ == "__main__":
    main()
