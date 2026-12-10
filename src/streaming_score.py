"""Rôle B, amélioration 2 - Score de risque mis à jour en continu (Structured Streaming).

Lit en continu les fichiers de clics déposés dans data/flux/entree/ (un par jour, voir
streaming_simulateur.py). À chaque micro-batch :
  1. Spark met à jour son état : les clics par étudiant, par jour et par type d'activité
     (agrégation avec état, mode « complete ») ;
  2. on recalcule les indicateurs de clics du contrat jusqu'au jour courant, avec les mêmes
     règles que src/indicateurs.py (date < limite, dernière semaine, 30 jours si aucune activité) ;
  3. on les combine aux colonnes non liées aux clics (profil, devoirs) de la table d'indicateurs
     de l'horizon déjà atteint, et on applique la régression logistique sauvegardée de cet horizon ;
  4. on écrit les scores du jour dans outputs/flux/, lu par l'onglet « En direct » du tableau de bord.

Prérequis : avoir lancé entrainer_et_exporter.py (il sauvegarde les modèles dans modeles_sauves/).
Usage (dans le conteneur) : spark-submit --driver-memory 4g src/streaming_score.py
puis, dans un 2e terminal : spark-submit --driver-memory 2g src/streaming_simulateur.py
"""
import os
import shutil

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

from config import FEATURES_DIR, HORIZONS, TEST_PRESENTATIONS
from modeles import preparer_donnees
from spark_session import get_spark

ENTREE = "data/flux/entree"
CHECKPOINT = "data/flux/checkpoint"
SORTIE = "outputs/flux"
MODELES = "modeles_sauves"
CLES = ["code_module", "code_presentation", "id_student"]
SCHEMA = StructType([
    StructField("code_module", StringType()), StructField("code_presentation", StringType()),
    StructField("id_student", IntegerType()), StructField("date", IntegerType()),
    StructField("activity_type", StringType()), StructField("sum_click", IntegerType()),
])
TYPES = {"forumng": "clics_forum", "oucontent": "clics_contenu", "quiz": "clics_quiz",
         "resource": "clics_ressource", "homepage": "clics_accueil"}
COLONNES_CLICS = ["clics_total", "jours_actifs", "clics_derniere_semaine", *TYPES.values(),
                  "jours_depuis_derniere_activite"]


def horizon_atteint(limite):
    """Dernier horizon dont la date est passée (S2 avant le jour 14)."""
    atteints = [s for s, jours in HORIZONS.items() if jours <= limite]
    return max(atteints) if atteints else min(HORIZONS)


def indicateurs_clics(etat, limite):
    """Mêmes règles que la requête clics de src/indicateurs.py, au jour `limite`."""
    return (etat.filter(F.col("date") < limite)
            .groupBy(*CLES)
            .agg(F.sum("clics").alias("clics_total"),
                 F.countDistinct("date").alias("jours_actifs"),
                 F.sum(F.when(F.col("date") >= limite - 7, F.col("clics")).otherwise(0)).alias("clics_derniere_semaine"),
                 *[F.sum(F.when(F.col("activity_type") == t, F.col("clics")).otherwise(0)).alias(c)
                   for t, c in TYPES.items()],
                 F.max("date").alias("dernier_jour_actif")))


def main():
    spark = get_spark("oulad-streaming")
    shutil.rmtree(CHECKPOINT, ignore_errors=True)
    shutil.rmtree(SORTIE, ignore_errors=True)
    shutil.rmtree(ENTREE, ignore_errors=True)   # on repart d'une simulation vide
    os.makedirs(ENTREE)
    os.makedirs(SORTIE)

    # Tables statiques (lues une fois) : étudiants de test et modèles de chaque horizon
    bases = {s: preparer_donnees(spark.read.parquet(f"{FEATURES_DIR}/S{s}")
                                 .filter(F.col("code_presentation").isin(TEST_PRESENTATIONS))
                                 .drop(*COLONNES_CLICS)).cache()
             for s in HORIZONS}
    modeles = {s: PipelineModel.load(f"{MODELES}/S{s}_regression_logistique") for s in HORIZONS}

    # Source en continu : chaque nouveau fichier JSON est un micro-batch (un jour de cours)
    flux = (spark.readStream.schema(SCHEMA).option("maxFilesPerTrigger", 1).json(ENTREE))
    # Agrégation avec état : Spark garde les clics cumulés par étudiant, jour et type d'activité
    etat = (flux.groupBy(*CLES, "date", "activity_type").agg(F.sum("sum_click").alias("clics")))

    def traiter(batch, numero):
        if batch.isEmpty():
            return
        limite = batch.agg(F.max("date")).first()[0] + 1        # jour courant
        s = horizon_atteint(limite)
        clics = indicateurs_clics(batch, limite)
        table = (bases[s].join(clics, CLES, "left")
                 .withColumn("jours_depuis_derniere_activite",
                             F.coalesce(F.lit(limite) - F.col("dernier_jour_actif"), F.lit(limite + 30)))
                 .fillna(0, subset=COLONNES_CLICS[:-1]))
        scores = (modeles[s].transform(table)
                  .select(F.lit(limite).alias("jour"), F.lit(s).alias("modele_semaines"), *CLES,
                          F.round(vector_to_array("probability")[1], 4).alias("probabilite_risque"),
                          "clics_total", "jours_actifs", "jours_depuis_derniere_activite")
                  .toPandas())
        # Écriture atomique pour que le tableau de bord ne lise jamais un fichier incomplet
        scores.to_csv(f"{SORTIE}/.scores.tmp", index=False)
        os.replace(f"{SORTIE}/.scores.tmp", f"{SORTIE}/scores_courants.csv")
        historique = f"{SORTIE}/historique.csv"
        scores.to_csv(historique, mode="a", header=not os.path.exists(historique), index=False)
        print(f"jour {limite:2d} (modèle S{s}) : {int((scores.probabilite_risque >= 0.5).sum())} "
              f"étudiants à risque sur {len(scores)}")

    requete = (etat.writeStream.outputMode("complete").foreachBatch(traiter)
               .option("checkpointLocation", CHECKPOINT).trigger(processingTime="2 seconds").start())
    print("Flux démarré : en attente des fichiers de data/flux/entree/ (Ctrl+C pour arrêter)")
    requete.awaitTermination()


if __name__ == "__main__":
    main()
