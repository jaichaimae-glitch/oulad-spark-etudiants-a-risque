"""Rôle B - Entraîne les 15 modèles (5 algorithmes x 3 horizons) sur data/features/ et exporte les résultats.

Contrairement à pipeline.py, ce script ne refait ni l'ingestion ni les indicateurs :
il part des tables d'indicateurs déjà présentes (factices ou réelles).

Usage (dans le conteneur) : spark-submit --driver-memory 4g src/entrainer_et_exporter.py
"""
from config import HORIZONS
from export import (ecrire_variables, exporter_explications, exporter_metriques,
                    exporter_predictions, exporter_variables)
from modeles import ALGOS, entrainer_et_evaluer
from spark_session import get_spark


def main():
    spark = get_spark("oulad-entrainer-exporter")
    metriques, variables = [], []
    for semaines in HORIZONS:
        for algo in ALGOS:
            modele, pred, m = entrainer_et_evaluer(spark, semaines, algo)
            exporter_predictions(pred, semaines, algo)
            variables += exporter_variables(modele, pred, semaines, algo)
            if algo == "regression_logistique":
                exporter_explications(modele, pred, semaines)
                # Sauvegarde du modèle : réutilisé par le score en continu (streaming_score.py)
                modele.write().overwrite().save(f"modeles_sauves/S{semaines}_{algo}")
            metriques.append({"horizon_semaines": semaines, "modele": algo, **m})
            print(f"S{semaines} {algo}: AUC={m['auc']:.3f} rappel={m['rappel']:.3f} "
                  f"entraînement={m['temps_entrainement_s']:.1f}s prédiction={m['temps_prediction_s']:.1f}s")
    exporter_metriques(metriques)
    ecrire_variables(variables)
    print("Résultats dans outputs/ : predictions/, explications/, metriques.csv, variables.csv")
    spark.stop()


if __name__ == "__main__":
    main()
