"""Création de la session Spark en mode local."""
from pyspark.sql import SparkSession


def get_spark(app_name="oulad-etudiants-a-risque"):
    return (SparkSession.builder
            .appName(app_name)
            .master("local[*]")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.shuffle.partitions", "16")
            .getOrCreate())
