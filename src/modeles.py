"""Étape 4 - Modèles MLlib : comparaison de cinq algorithmes de classification.

  - régression logistique  : modèle de référence ;
  - arbre de décision      : classification par règles ;
  - Random Forest          : ensemble d'arbres (bagging) ;
  - Gradient-Boosted Trees : ensemble d'arbres appris l'un après l'autre (boosting) ;
  - SVM linéaire           : classification à marge maximale.

Entraînement sur 2013, test sur 2014, pour chaque horizon (S2, S4, S8).
Chaque appel mesure aussi le temps d'entraînement et le temps de prédiction.
Le déséquilibre des classes peut être traité par pondération ou par sous-échantillonnage.
"""
import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import (DecisionTreeClassifier, GBTClassifier, LinearSVC,
                                       LogisticRegression, RandomForestClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import functions as F

from config import FEATURES_DIR, SEED, TEST_PRESENTATIONS, TRAIN_PRESENTATIONS

CATEGORIELLES = ["code_module", "gender", "region", "highest_education",
                 "imd_band", "age_band", "disability"]
NUMERIQUES = ["num_of_prev_attempts", "studied_credits", "date_registration",
              "clics_total", "jours_actifs", "clics_derniere_semaine",
              "clics_forum", "clics_contenu", "clics_quiz", "clics_ressource", "clics_accueil",
              "jours_depuis_derniere_activite", "nb_devoirs_dus", "nb_devoirs_rendus",
              "nb_retards", "nb_devoirs_manquants", "note_moyenne", "a_une_note"]
A_IMPUTER = ["date_registration"]

# Les cinq algorithmes comparés (nom utilisé dans les fichiers de sortie)
ALGOS = ["regression_logistique", "arbre_decision", "random_forest", "gbt", "svm_lineaire"]
# Modèles linéaires : sensibles à l'échelle des variables, on les normalise (StandardScaler).
# Les arbres comparent des seuils variable par variable : la normalisation ne change rien pour eux.
NORMALISES = {"regression_logistique", "svm_lineaire"}

# Façons de traiter le déséquilibre des classes
DESEQUILIBRES = ["aucune", "ponderation", "sous_echantillonnage"]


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


def classifieur(algo, poids=False):
    """L'estimateur MLlib de chaque algorithme. poids=True : chaque ligne compte selon la colonne « poids »."""
    entree = "features" if algo in NORMALISES else "features_brutes"
    commun = {"featuresCol": entree, "labelCol": "label"}
    if poids:
        commun["weightCol"] = "poids"
    if algo == "regression_logistique":
        return LogisticRegression(maxIter=100, regParam=0.01, **commun)
    if algo == "arbre_decision":
        return DecisionTreeClassifier(maxDepth=8, minInstancesPerNode=20, seed=SEED, **commun)
    if algo == "random_forest":
        return RandomForestClassifier(numTrees=200, maxDepth=10, seed=SEED, **commun)
    if algo == "gbt":
        return GBTClassifier(maxIter=50, maxDepth=5, stepSize=0.1, seed=SEED, **commun)
    if algo == "svm_lineaire":
        return LinearSVC(maxIter=100, regParam=0.01, **commun)
    raise ValueError(f"Algorithme inconnu : {algo}")


def pipeline(algo, poids=False):
    etapes = preparation()
    if algo in NORMALISES:
        # withMean=True : chaque variable est centrée sur la moyenne d'entraînement, ce qui permet
        # d'expliquer une prédiction par rapport à un étudiant moyen (voir export.exporter_explications)
        etapes.append(StandardScaler(inputCol="features_brutes", outputCol="features", withMean=True, withStd=True))
    etapes.append(classifieur(algo, poids))
    return Pipeline(stages=etapes)


def preparer_donnees(df):
    """note_moyenne est vide tant qu'aucun devoir n'est rendu (souvent le cas à S2) :
    on la met à 0 et on ajoute un indicateur a_une_note (1 si une note existe)."""
    return (df.withColumn("a_une_note", F.col("note_moyenne").isNotNull().cast("int"))
              .fillna({"note_moyenne": 0.0}))


def reequilibrer(train, methode):
    """Traite le déséquilibre des classes sur l'entraînement seulement (le test garde sa distribution réelle).

    - aucune               : on garde les données telles quelles ;
    - ponderation          : chaque classe reçoit un poids n / (2 x n_classe), les deux classes pèsent autant ;
    - sous_echantillonnage : on tire au hasard dans la classe majoritaire autant de lignes que dans la minoritaire.
    """
    if methode == "aucune":
        return train
    effectifs = {r["label"]: r["count"] for r in train.groupBy("label").count().collect()}
    n = sum(effectifs.values())
    if methode == "ponderation":
        poids = {c: n / (2.0 * k) for c, k in effectifs.items()}
        return train.withColumn("poids", F.when(F.col("label") == 1, poids.get(1, 1.0)).otherwise(poids.get(0, 1.0)))
    if methode == "sous_echantillonnage":
        mino, majo = sorted(effectifs, key=effectifs.get)
        fractions = {mino: 1.0, majo: effectifs[mino] / effectifs[majo]}
        return train.sampleBy("label", fractions=fractions, seed=SEED)
    raise ValueError(f"Méthode inconnue : {methode}")


def evaluateur_auc(colonnes=("probability",)):
    """AUC calculée sur la probabilité quand le modèle en donne une. Pour un arbre de décision,
    rawPrediction contient le nombre d'étudiants de chaque classe dans la feuille, pas un score :
    l'AUC calculée dessus serait fausse. Le SVM linéaire n'a pas de probabilité : on prend sa marge."""
    score = "probability" if "probability" in colonnes else "rawPrediction"
    return BinaryClassificationEvaluator(labelCol="label", rawPredictionCol=score, metricName="areaUnderROC")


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
    auc = evaluateur_auc(pred.columns).evaluate(pred)
    return {"rappel": rappel, "precision": precision, "f1": f1, "auc": auc}


def charger_train_test(spark, semaines, fraction=1.0):
    """Train 2013 / test 2014. fraction < 1 : on ne garde qu'une partie de l'entraînement (passage à l'échelle)."""
    df = preparer_donnees(spark.read.parquet(f"{FEATURES_DIR}/S{semaines}"))
    train = df.filter(F.col("code_presentation").isin(TRAIN_PRESENTATIONS))
    if fraction < 1.0:
        train = train.sample(fraction=fraction, seed=SEED)
    test = df.filter(F.col("code_presentation").isin(TEST_PRESENTATIONS))
    return train, test


def entrainer_et_evaluer(spark, semaines, algo, desequilibre="aucune", fraction=1.0, estimateur=None):
    """Entraîne un modèle et renvoie (modèle, prédictions, métriques + temps en secondes).

    estimateur : pour passer un autre estimateur que pipeline(algo), par exemple un CrossValidator.
    """
    # Transformations (évaluation paresseuse) : rien n'est encore calculé
    train, test = charger_train_test(spark, semaines, fraction)
    # cache() : train et test sont relus plusieurs fois (fit fait plusieurs passages, puis transform),
    # on les garde donc en mémoire, comme le recommande le cours (réutilisation des données)
    train = reequilibrer(train, desequilibre).cache()
    test = test.cache()
    # count() remplit le cache avant de lancer les chronomètres : on mesure le modèle, pas la lecture du Parquet
    n_train, n_test = train.count(), test.count()
    if estimateur is None:
        estimateur = pipeline(algo, poids=(desequilibre == "ponderation"))

    debut = time.perf_counter()
    modele = estimateur.fit(train)           # action : déclenche les calculs
    temps_entrainement = time.perf_counter() - debut

    debut = time.perf_counter()
    pred = modele.transform(test).cache()    # réutilisé par evaluer() puis par l'export
    pred.count()                             # action : force le calcul des prédictions
    temps_prediction = time.perf_counter() - debut

    metriques = evaluer(pred)
    metriques.update({"temps_entrainement_s": round(temps_entrainement, 3),
                      "temps_prediction_s": round(temps_prediction, 3),
                      "n_train": n_train, "n_test": n_test})
    train.unpersist()
    test.unpersist()
    return modele, pred, metriques


if __name__ == "__main__":
    from config import HORIZONS
    from spark_session import get_spark
    spark = get_spark("oulad-modeles")
    for semaines in HORIZONS:
        for algo in ALGOS:
            _, _, m = entrainer_et_evaluer(spark, semaines, algo)
            print(f"S{semaines} {algo}: {m}")
    spark.stop()
