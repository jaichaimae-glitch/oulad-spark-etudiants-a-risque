"""Rôle B - Temps d'exécution et passage à l'échelle.

On fait varier :
  - la taille des données d'entraînement : 25 %, 50 % et 100 % de 2013 ;
  - le nombre de cœurs donnés à Spark : local[1], local[2], local[4].
Pour chaque combinaison et chaque algorithme, on mesure le temps d'entraînement et de prédiction.
On en déduit l'accélération (speedup) : temps avec 1 cœur / temps avec n cœurs.

Une nouvelle session Spark est créée pour chaque nombre de cœurs (le nombre de cœurs se fixe
au démarrage). Chaque mesure est répétée et on garde la médiane, pour lisser le bruit.

Remarque : avec spark-submit, lancer sans --master (le script choisit lui-même local[n]).
Écrit outputs/passage_echelle.csv.
Usage (dans le conteneur) : spark-submit --driver-memory 4g src/passage_echelle.py
                            spark-submit --driver-memory 4g src/passage_echelle.py --horizon 8 --repetitions 3
"""
import argparse
import statistics

from export import ecrire_csv
from modeles import ALGOS, entrainer_et_evaluer
from spark_session import get_spark

SORTIE = "outputs/passage_echelle.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--algos", nargs="+", default=ALGOS, choices=ALGOS)
    parser.add_argument("--coeurs", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.25, 0.5, 1.0])
    parser.add_argument("--repetitions", type=int, default=1)
    args = parser.parse_args()

    lignes = []
    for coeurs in args.coeurs:
        spark = get_spark(f"oulad-echelle-{coeurs}-coeurs", master=f"local[{coeurs}]")
        # Une première exécution « à vide » charge les classes Java (JIT) : sinon la première mesure est faussée
        _, pred, _ = entrainer_et_evaluer(spark, args.horizon, "regression_logistique", fraction=0.25)
        pred.unpersist()
        for fraction in args.fractions:
            for algo in args.algos:
                mesures = []
                for _ in range(args.repetitions):
                    _, pred, m = entrainer_et_evaluer(spark, args.horizon, algo, fraction=fraction)
                    pred.unpersist()
                    mesures.append(m)
                ligne = {"horizon_semaines": args.horizon, "coeurs": coeurs, "fraction": fraction,
                         "modele": algo, "n_train": m["n_train"],
                         "temps_entrainement_s": statistics.median(x["temps_entrainement_s"] for x in mesures),
                         "temps_prediction_s": statistics.median(x["temps_prediction_s"] for x in mesures),
                         "auc": m["auc"]}
                lignes.append(ligne)
                print(f"{coeurs} cœur(s) {fraction:.0%} {algo:22s} n={m['n_train']} "
                      f"entraînement={ligne['temps_entrainement_s']:.2f}s prédiction={ligne['temps_prediction_s']:.2f}s")
        spark.stop()

    # Accélération par rapport à l'exécution sur le plus petit nombre de cœurs
    base = {(l["fraction"], l["modele"]): l["temps_entrainement_s"] for l in lignes if l["coeurs"] == min(args.coeurs)}
    for l in lignes:
        l["acceleration"] = round(base[(l["fraction"], l["modele"])] / l["temps_entrainement_s"], 3)
    ecrire_csv(SORTIE, lignes)
    print(f"Résultats dans {SORTIE}")


if __name__ == "__main__":
    main()
