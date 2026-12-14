"""Rôle B - Optimisation des hyperparamètres par validation croisée (CrossValidator).

Pour les meilleurs modèles (régression logistique, Random Forest et GBT par défaut), on essaie
une grille d'hyperparamètres. Chaque combinaison est évaluée par validation croisée à 3 plis
sur l'entraînement 2013 uniquement ; la meilleure est réentraînée sur tout 2013, puis évaluée
une seule fois sur le test 2014. Le test ne sert donc jamais à choisir les paramètres.

Écrit outputs/validation_croisee.csv (meilleurs paramètres, AUC en validation croisée,
métriques sur 2014 avant et après réglage, temps).
Usage (dans le conteneur) : spark-submit --driver-memory 4g src/validation_croisee.py
                            spark-submit --driver-memory 4g src/validation_croisee.py --horizons 8 --algos gbt
"""
import argparse
import json

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

from config import HORIZONS, SEED
from export import ecrire_csv
from modeles import ALGOS, entrainer_et_evaluer, pipeline
from spark_session import get_spark

SORTIE = "outputs/validation_croisee.csv"
PLIS = 3


def grille(algo, clf):
    """Hyperparamètres essayés pour chaque algorithme (clf : la dernière étape du pipeline)."""
    g = ParamGridBuilder()
    if algo == "regression_logistique":
        g = g.addGrid(clf.regParam, [0.001, 0.01, 0.1]).addGrid(clf.elasticNetParam, [0.0, 0.5])
    elif algo == "arbre_decision":
        g = g.addGrid(clf.maxDepth, [5, 8, 12]).addGrid(clf.minInstancesPerNode, [1, 20])
    elif algo == "random_forest":
        g = g.addGrid(clf.numTrees, [100, 200]).addGrid(clf.maxDepth, [8, 12])
    elif algo == "gbt":
        g = g.addGrid(clf.maxIter, [50, 100]).addGrid(clf.maxDepth, [3, 5])
    elif algo == "svm_lineaire":
        g = g.addGrid(clf.regParam, [0.001, 0.01, 0.1])
    return g.build()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algos", nargs="+", default=["regression_logistique", "random_forest", "gbt"],
                        choices=ALGOS)
    parser.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS), choices=list(HORIZONS))
    args = parser.parse_args()

    spark = get_spark("oulad-validation-croisee")
    lignes = []
    for semaines in args.horizons:
        for algo in args.algos:
            # Référence : les paramètres par défaut de modeles.py
            _, pred, avant = entrainer_et_evaluer(spark, semaines, algo)
            pred.unpersist()

            pipe = pipeline(algo)
            clf = pipe.getStages()[-1]
            cv = CrossValidator(estimator=pipe, estimatorParamMaps=grille(algo, clf),
                                evaluator=BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC"),
                                numFolds=PLIS, parallelism=2, seed=SEED)
            modele_cv, pred, apres = entrainer_et_evaluer(spark, semaines, algo, estimateur=cv)
            pred.unpersist()

            # Meilleure combinaison : celle qui a la plus grande AUC moyenne sur les plis
            i = max(range(len(modele_cv.avgMetrics)), key=lambda k: modele_cv.avgMetrics[k])
            meilleurs = {p.name: v for p, v in modele_cv.getEstimatorParamMaps()[i].items()}
            lignes.append({
                "horizon_semaines": semaines, "modele": algo,
                "combinaisons": len(modele_cv.avgMetrics), "plis": PLIS,
                "meilleurs_parametres": json.dumps(meilleurs),
                "auc_validation_croisee": round(modele_cv.avgMetrics[i], 4),
                "auc_avant": avant["auc"], "auc_apres": apres["auc"],
                "rappel_avant": avant["rappel"], "rappel_apres": apres["rappel"],
                "f1_avant": avant["f1"], "f1_apres": apres["f1"],
                "temps_validation_croisee_s": apres["temps_entrainement_s"],
            })
            print(f"S{semaines} {algo}: {meilleurs} AUC test {avant['auc']:.3f} -> {apres['auc']:.3f} "
                  f"({apres['temps_entrainement_s']:.0f}s)")
    ecrire_csv(SORTIE, lignes)
    print(f"Résultats dans {SORTIE}")
    spark.stop()


if __name__ == "__main__":
    main()
