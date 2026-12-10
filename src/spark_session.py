"""Création de la session Spark en mode local."""
from pyspark.sql import SparkSession


def get_spark(app_name="oulad-etudiants-a-risque"):
    spark = (SparkSession.builder
             .appName(app_name)
             .master("local[*]")
             # Sans effet avec spark-submit (le driver est déjà lancé) : utiliser spark-submit --driver-memory 4g
             .config("spark.driver.memory", "4g")
             .config("spark.sql.shuffle.partitions", "16")
             .getOrCreate())
    # Comme dans le cours : n'afficher que les erreurs dans la console
    spark.sparkContext.setLogLevel("ERROR")
    # Pendant l'exécution, l'interface Spark UI (jobs, DAG, stages, shuffles) est sur http://localhost:4040
    return spark
