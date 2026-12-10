"""Lance le pipeline complet : ingestion -> Parquet -> indicateurs -> modèles -> export.

Usage (dans le conteneur) : cd /home/jovyan/work && spark-submit --driver-memory 4g src/pipeline.py
"""
from config import FEATURES_DIR, HORIZONS
from export import exporter_metriques, exporter_predictions
from indicateurs import construire_indicateurs, enregistrer_vues
from ingestion import lire_tout
from modeles import entrainer_et_evaluer
from nettoyage import ecrire_parquet, nettoyer
from spark_session import get_spark


def main():
    spark = get_spark()

    print("1. Ingestion et nettoyage")
    ecrire_parquet(nettoyer(lire_tout(spark)))

    print("2. Indicateurs S2, S4, S8")
    enregistrer_vues(spark)
    for semaines in HORIZONS:
        construire_indicateurs(spark, semaines).write.mode("overwrite").parquet(f"{FEATURES_DIR}/S{semaines}")

    print("3. Modèles et évaluation")
    metriques = []
    for semaines in HORIZONS:
        for algo in ["regression_logistique", "random_forest"]:
            _, pred, m = entrainer_et_evaluer(spark, semaines, algo)
            exporter_predictions(pred, semaines, algo)
            metriques.append({"horizon_semaines": semaines, "modele": algo, **m})
            print(f"   S{semaines} {algo}: AUC={m['auc']:.3f} rappel={m['rappel']:.3f}")

    print("4. Export des métriques")
    exporter_metriques(metriques)
    spark.stop()


if __name__ == "__main__":
    main()
