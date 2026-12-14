"""Rôle B - Étude du déséquilibre des classes.

Les étudiants à risque (Fail ou Withdrawn) et ceux qui réussissent ne sont pas aussi nombreux.
Un modèle entraîné tel quel favorise la classe majoritaire. On compare trois façons de faire,
appliquées à l'entraînement seulement (le test 2014 garde sa vraie distribution) :
  - aucune correction ;
  - pondération des classes (weightCol : les deux classes pèsent autant au total) ;
  - sous-échantillonnage de la classe majoritaire.
On regarde surtout l'effet sur le rappel et le F1 de la classe à risque.

Écrit outputs/desequilibre.csv et outputs/repartition_classes.csv.
Usage (dans le conteneur) : spark-submit --driver-memory 4g src/desequilibre.py
                            spark-submit --driver-memory 4g src/desequilibre.py --algos regression_logistique gbt
"""
import argparse

from pyspark.sql import functions as F

from config import FEATURES_DIR, HORIZONS, TEST_PRESENTATIONS, TRAIN_PRESENTATIONS
from export import ecrire_csv
from modeles import ALGOS, DESEQUILIBRES, entrainer_et_evaluer
from spark_session import get_spark

SORTIE = "outputs/desequilibre.csv"
REPARTITION = "outputs/repartition_classes.csv"


def repartition(spark):
    """Part des étudiants à risque dans l'entraînement et dans le test, pour chaque horizon."""
    lignes = []
    for semaines in HORIZONS:
        df = spark.read.parquet(f"{FEATURES_DIR}/S{semaines}")
        for jeu, presentations in [("entrainement", TRAIN_PRESENTATIONS), ("test", TEST_PRESENTATIONS)]:
            r = (df.filter(F.col("code_presentation").isin(presentations))
                 .agg(F.count("*").alias("n"), F.sum("label").alias("a_risque")).first())
            lignes.append({"horizon_semaines": semaines, "jeu": jeu, "effectif": r.n,
                           "a_risque": r.a_risque, "part_a_risque": round(r.a_risque / r.n, 4)})
            print(f"S{semaines} {jeu}: {r.n} étudiants, {r.a_risque / r.n:.1%} à risque")
    ecrire_csv(REPARTITION, lignes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algos", nargs="+", default=ALGOS, choices=ALGOS)
    args = parser.parse_args()

    spark = get_spark("oulad-desequilibre")
    repartition(spark)
    lignes = []
    for semaines in HORIZONS:
        for algo in args.algos:
            for methode in DESEQUILIBRES:
                _, pred, m = entrainer_et_evaluer(spark, semaines, algo, desequilibre=methode)
                pred.unpersist()
                lignes.append({"horizon_semaines": semaines, "modele": algo, "desequilibre": methode, **m})
                print(f"S{semaines} {algo:22s} {methode:20s} rappel={m['rappel']:.3f} "
                      f"F1={m['f1']:.3f} AUC={m['auc']:.3f}")
    ecrire_csv(SORTIE, lignes)
    print(f"Résultats dans {SORTIE}")
    spark.stop()


if __name__ == "__main__":
    main()
