"""Étape 2 - Nettoyage et stockage Parquet."""
from pyspark.sql import functions as F

from config import PARQUET_DIR
from ingestion import lire_tout


def nettoyer(tables):
    t = dict(tables)

    # Doublons exacts éventuels. Pas pour studentVle : dans OULAD, deux lignes identiques
    # (même étudiant, ressource, jour et nombre de clics) sont deux sessions réelles ; les supprimer
    # ferait perdre des clics. Ses lignes sont additionnées plus bas.
    for nom in t:
        if nom != "studentVle":
            t[nom] = t[nom].dropDuplicates()

    # imd_band : harmoniser "10-20" en "10-20%" et marquer les manquants
    t["studentInfo"] = t["studentInfo"].withColumn(
        "imd_band",
        F.when(F.col("imd_band") == "10-20", "10-20%")
         .otherwise(F.coalesce(F.col("imd_band"), F.lit("Inconnu"))))

    # studentVle : agréger les lignes identiques (étudiant, ressource, jour)
    t["studentVle"] = (t["studentVle"]
                       .groupBy("code_module", "code_presentation", "id_student", "id_site", "date")
                       .agg(F.sum("sum_click").alias("sum_click")))
    return t


def ecrire_parquet(tables):
    for nom, df in tables.items():
        writer = df.write.mode("overwrite")
        if nom == "studentVle":
            writer = writer.partitionBy("code_presentation")
        writer.parquet(f"{PARQUET_DIR}/{nom}")


def lire_parquet(spark):
    from schemas import TABLES
    return {nom: spark.read.parquet(f"{PARQUET_DIR}/{nom}") for nom in TABLES}


if __name__ == "__main__":
    from spark_session import get_spark
    spark = get_spark("oulad-nettoyage")
    ecrire_parquet(nettoyer(lire_tout(spark)))
    spark.stop()
