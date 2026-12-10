"""Rôle B - Entraîne les 6 modèles sur data/features/ et exporte les résultats.

Contrairement à pipeline.py, ce script ne refait ni l'ingestion ni les indicateurs :
il part des tables d'indicateurs déjà présentes (factices ou réelles).

Usage (dans le conteneur) : python src/entrainer_et_exporter.py
"""
from config import HORIZONS
from export import exporter_metriques, exporter_predictions
from modeles import entrainer_et_evaluer
from spark_session import get_spark


def main():
    spark = get_spark("oulad-entrainer-exporter")
    metriques = []
    for semaines in HORIZONS:
        for algo in ["regression_logistique", "random_forest"]:
            _, pred, m = entrainer_et_evaluer(spark, semaines, algo)
            exporter_predictions(pred, semaines, algo)
            metriques.append({"horizon_semaines": semaines, "modele": algo, **m})
            print(f"S{semaines} {algo}: AUC={m['auc']:.3f} rappel={m['rappel']:.3f}")
    exporter_metriques(metriques)
    print("Prédictions dans outputs/predictions/, métriques dans outputs/metriques.csv")
    spark.stop()


if __name__ == "__main__":
    main()
