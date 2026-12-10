"""Étape 3 - Indicateurs à S2, S4, S8 en Spark SQL.

Règles anti-fuite :
- seules les lignes datées avant la date limite sont utilisées ;
- les étudiants déjà désinscrits à la date limite sont exclus ;
- final_result ne sert qu'à construire l'étiquette.
"""
from config import FEATURES_DIR, HORIZONS, RISQUE
from nettoyage import lire_parquet

REQUETE = """
WITH inscrits AS (
    SELECT i.code_module, i.code_presentation, i.id_student,
           i.gender, i.region, i.highest_education, i.imd_band, i.age_band,
           i.num_of_prev_attempts, i.studied_credits, i.disability,
           r.date_registration,
           CASE WHEN i.final_result IN ({risque}) THEN 1 ELSE 0 END AS label
    FROM studentInfo i
    JOIN studentRegistration r
      ON i.code_module = r.code_module
     AND i.code_presentation = r.code_presentation
     AND i.id_student = r.id_student
    WHERE r.date_unregistration IS NULL OR r.date_unregistration >= {limite}
),
clics AS (
    SELECT s.code_module, s.code_presentation, s.id_student,
           SUM(s.sum_click)                                         AS clics_total,
           COUNT(DISTINCT s.date)                                   AS jours_actifs,
           SUM(CASE WHEN s.date >= {limite} - 7 THEN s.sum_click ELSE 0 END) AS clics_derniere_semaine,
           SUM(CASE WHEN v.activity_type = 'forumng'  THEN s.sum_click ELSE 0 END) AS clics_forum,
           SUM(CASE WHEN v.activity_type = 'oucontent' THEN s.sum_click ELSE 0 END) AS clics_contenu,
           SUM(CASE WHEN v.activity_type = 'quiz'     THEN s.sum_click ELSE 0 END) AS clics_quiz,
           SUM(CASE WHEN v.activity_type = 'resource' THEN s.sum_click ELSE 0 END) AS clics_ressource,
           SUM(CASE WHEN v.activity_type = 'homepage' THEN s.sum_click ELSE 0 END) AS clics_accueil,
           MIN(s.date)                                              AS premier_jour_actif,
           MAX(s.date)                                              AS dernier_jour_actif
    FROM studentVle s
    JOIN vle v ON s.id_site = v.id_site
    WHERE s.date < {limite}
    GROUP BY s.code_module, s.code_presentation, s.id_student
),
devoirs_dus AS (
    SELECT code_module, code_presentation, COUNT(*) AS nb_devoirs_dus
    FROM assessments
    WHERE date IS NOT NULL AND date < {limite} AND assessment_type <> 'Exam'
    GROUP BY code_module, code_presentation
),
devoirs AS (
    SELECT a.code_module, a.code_presentation, sa.id_student,
           COUNT(*)                                                 AS nb_devoirs_rendus,
           SUM(CASE WHEN sa.date_submitted > a.date THEN 1 ELSE 0 END) AS nb_retards,
           AVG(sa.score)                                            AS note_moyenne
    FROM studentAssessment sa
    JOIN assessments a ON sa.id_assessment = a.id_assessment
    WHERE sa.date_submitted < {limite}
    GROUP BY a.code_module, a.code_presentation, sa.id_student
)
SELECT {semaines} AS horizon_semaines,
       ins.*,
       COALESCE(c.clics_total, 0)             AS clics_total,
       COALESCE(c.jours_actifs, 0)            AS jours_actifs,
       COALESCE(c.clics_derniere_semaine, 0)  AS clics_derniere_semaine,
       COALESCE(c.clics_forum, 0)             AS clics_forum,
       COALESCE(c.clics_contenu, 0)           AS clics_contenu,
       COALESCE(c.clics_quiz, 0)              AS clics_quiz,
       COALESCE(c.clics_ressource, 0)         AS clics_ressource,
       COALESCE(c.clics_accueil, 0)           AS clics_accueil,
       COALESCE({limite} - c.dernier_jour_actif, {limite} + 30) AS jours_depuis_derniere_activite,
       COALESCE(dd.nb_devoirs_dus, 0)         AS nb_devoirs_dus,
       COALESCE(d.nb_devoirs_rendus, 0)       AS nb_devoirs_rendus,
       COALESCE(d.nb_retards, 0)              AS nb_retards,
       COALESCE(dd.nb_devoirs_dus, 0) - LEAST(COALESCE(d.nb_devoirs_rendus, 0), COALESCE(dd.nb_devoirs_dus, 0)) AS nb_devoirs_manquants,
       d.note_moyenne                         AS note_moyenne
FROM inscrits ins
LEFT JOIN clics c
  ON ins.code_module = c.code_module AND ins.code_presentation = c.code_presentation AND ins.id_student = c.id_student
LEFT JOIN devoirs_dus dd
  ON ins.code_module = dd.code_module AND ins.code_presentation = dd.code_presentation
LEFT JOIN devoirs d
  ON ins.code_module = d.code_module AND ins.code_presentation = d.code_presentation AND ins.id_student = d.id_student
"""


def construire_indicateurs(spark, semaines):
    limite = HORIZONS[semaines]
    risque = ", ".join(f"'{r}'" for r in RISQUE)
    return spark.sql(REQUETE.format(limite=limite, semaines=semaines, risque=risque))


def enregistrer_vues(spark):
    for nom, df in lire_parquet(spark).items():
        df.createOrReplaceTempView(nom)


if __name__ == "__main__":
    from spark_session import get_spark
    spark = get_spark("oulad-indicateurs")
    enregistrer_vues(spark)
    for semaines in HORIZONS:
        df = construire_indicateurs(spark, semaines)
        df.write.mode("overwrite").parquet(f"{FEATURES_DIR}/S{semaines}")
        print(f"S{semaines}: {df.count()} inscriptions")
    spark.stop()
