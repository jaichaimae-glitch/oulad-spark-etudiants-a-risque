"""Étape 1 - Ingestion : lecture des 7 CSV OULAD avec des schémas explicites.

Dans les CSV OULAD, les valeurs manquantes sont notées '?' ou laissées vides.
"""
from config import RAW_DIR
from schemas import TABLES


def lire_table(spark, nom):
    return (spark.read
            .option("header", True)
            .option("nullValue", "?")
            .option("mode", "FAILFAST")
            .schema(TABLES[nom])
            .csv(f"{RAW_DIR}/{nom}.csv"))


def lire_tout(spark):
    """Retourne un dictionnaire {nom de table: DataFrame}."""
    return {nom: lire_table(spark, nom) for nom in TABLES}


if __name__ == "__main__":
    from spark_session import get_spark
    spark = get_spark("oulad-ingestion")
    for nom, df in lire_tout(spark).items():
        print(f"{nom}: {df.count()} lignes")
    spark.stop()
