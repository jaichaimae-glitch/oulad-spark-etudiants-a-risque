"""Étape 4 - Modèles MLlib : régression logistique et Random Forest.

Entraînement sur 2013, test sur 2014, pour chaque horizon (S2, S4, S8).
"""
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import functions as F

from config import FEATURES_DIR, HORIZONS, SEED, TEST_PRESENTATIONS, TRAIN_PRESENTATIONS

CATEGORIELLES = ["code_module", "gender", "region", "highest_education",
                 "imd_band", "age_band", "disability"]
NUMERIQUES = ["num_of_prev_attempts", "studied_credits", "date_registration",
              "clics_total", "jours_actifs", "clics_derniere_semaine",
              "clics_forum", "clics_contenu", "clics_quiz", "clics_ressource", "clics_accueil",
              "jours_depuis_derniere_activite", "nb_devoirs_dus", "nb_devoirs_rendus",
              "nb_retards", "nb_devoirs_manquants", "note_moyenne", "a_une_note"]
A_IMPUTER = ["date_registration"]


def preparation():
    idx = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in CATEGORIELLES]
    ohe = OneHotEncoder(inputCols=[f"{c}_idx" for c in CATEGORIELLES],
                        outputCols=[f"{c}_ohe" for c in CATEGORIELLES], handleInvalid="keep")
    # Seule date_registration est complétée par la médiane ; note_moyenne est traitée dans preparer_donnees
    imp = Imputer(inputCols=A_IMPUTER, outputCols=[f"{c}_imp" for c in A_IMPUTER], strategy="median")
    autres = [c for c in NUMERIQUES if c not in A_IMPUTER]
    vec = VectorAssembler(inputCols=[f"{c}_ohe" for c in CATEGORIELLES] + [f"{c}_imp" for c in A_IMPUTER] + autres,
                          outputCol="features_brutes")
    return idx + [ohe, imp, vec]


def pipeline(algo):
    etapes = preparation()
    if algo == "regression_logistique":
        # withMean=True : chaque variable est centrée sur la moyenne d'entraînement, ce qui permet
        # d'expliquer une prédiction par rapport à un étudiant moyen (voir export.exporter_explications)
        etapes += [StandardScaler(inputCol="features_brutes", outputCol="features", withMean=True, withStd=True),
                   LogisticRegression(featuresCol="features", labelCol="label", maxIter=100, regParam=0.01)]
    else:
        etapes += [RandomForestClassifier(featuresCol="features_brutes", labelCol="label",
                                          numTrees=200, maxDepth=10, seed=SEED)]
    return Pipeline(stages=etapes)


def preparer_donnees(df):
    """note_moyenne est vide tant qu'aucun devoir n'est rendu (souvent le cas à S2) :
    on la met à 0 et on ajoute un indicateur a_une_note (1 si une note existe)."""
    return (df.withColumn("a_une_note", F.col("note_moyenne").isNotNull().cast("int"))
              .fillna({"note_moyenne": 0.0}))


def evaluer(pred):
    """Rappel, précision et F1 de la classe à risque, et AUC."""
    # Une seule action (first) calcule les trois compteurs en un passage sur les données
    m = pred.select(
        F.sum(F.when((F.col("prediction") == 1) & (F.col("label") == 1), 1).otherwise(0)).alias("vp"),
        F.sum(F.when((F.col("prediction") == 1) & (F.col("label") == 0), 1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col("prediction") == 0) & (F.col("label") == 1), 1).otherwise(0)).alias("fn"),
    ).first()
    precision = m.vp / (m.vp + m.fp) if (m.vp + m.fp) else 0.0
    rappel = m.vp / (m.vp + m.fn) if (m.vp + m.fn) else 0.0
    f1 = 2 * precision * rappel / (precision + rappel) if (precision + rappel) else 0.0
    auc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC").evaluate(pred)
    return {"rappel": rappel, "precision": precision, "f1": f1, "auc": auc}


def entrainer_et_evaluer(spark, semaines, algo):
    # Transformations (évaluation paresseuse) : rien n'est encore calculé
    df = preparer_donnees(spark.read.parquet(f"{FEATURES_DIR}/S{semaines}"))
    # cache() : train et test sont relus plusieurs fois (fit fait plusieurs passages, puis transform),
    # on les garde donc en mémoire, comme le recommande le cours (réutilisation des données)
    train = df.filter(F.col("code_presentation").isin(TRAIN_PRESENTATIONS)).cache()
    test = df.filter(F.col("code_presentation").isin(TEST_PRESENTATIONS)).cache()
    modele = pipeline(algo).fit(train)       # action : déclenche les calculs
    pred = modele.transform(test).cache()    # réutilisé par evaluer() puis par l'export
    return modele, pred, evaluer(pred)


if __name__ == "__main__":
    from spark_session import get_spark
    spark = get_spark("oulad-modeles")
    for semaines in HORIZONS:
        for algo in ["regression_logistique", "random_forest"]:
            _, _, m = entrainer_et_evaluer(spark, semaines, algo)
            print(f"S{semaines} {algo}: {m}")
    spark.stop()
