"""Ingestion des CSV OULAD et écriture en Parquet.

Usage : spark-submit src/ingestion.py
Les valeurs manquantes sont notées '?' ou vides dans les CSV OULAD.
"""
from pyspark.sql import SparkSession
from schemas import TABLES

RAW, OUT = "data/raw", "data/parquet"


def main():
    spark = SparkSession.builder.appName("oulad-ingestion").getOrCreate()
    for name, schema in TABLES.items():
        df = (spark.read
              .option("header", True)
              .option("nullValue", "?")
              .option("mode", "FAILFAST")
              .schema(schema)
              .csv(f"{RAW}/{name}.csv"))
        df.write.mode("overwrite").parquet(f"{OUT}/{name}")
        print(f"{name}: {df.count()} lignes")
    spark.stop()


if __name__ == "__main__":
    main()
