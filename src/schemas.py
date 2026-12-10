"""Schémas explicites des 7 tables OULAD."""
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType

courses = StructType([
    StructField("code_module", StringType()),
    StructField("code_presentation", StringType()),
    StructField("module_presentation_length", IntegerType()),
])

assessments = StructType([
    StructField("code_module", StringType()),
    StructField("code_presentation", StringType()),
    StructField("id_assessment", IntegerType()),
    StructField("assessment_type", StringType()),
    StructField("date", IntegerType()),
    StructField("weight", DoubleType()),
])

vle = StructType([
    StructField("id_site", IntegerType()),
    StructField("code_module", StringType()),
    StructField("code_presentation", StringType()),
    StructField("activity_type", StringType()),
    StructField("week_from", IntegerType()),
    StructField("week_to", IntegerType()),
])

student_info = StructType([
    StructField("code_module", StringType()),
    StructField("code_presentation", StringType()),
    StructField("id_student", IntegerType()),
    StructField("gender", StringType()),
    StructField("region", StringType()),
    StructField("highest_education", StringType()),
    StructField("imd_band", StringType()),
    StructField("age_band", StringType()),
    StructField("num_of_prev_attempts", IntegerType()),
    StructField("studied_credits", IntegerType()),
    StructField("disability", StringType()),
    StructField("final_result", StringType()),
])

student_registration = StructType([
    StructField("code_module", StringType()),
    StructField("code_presentation", StringType()),
    StructField("id_student", IntegerType()),
    StructField("date_registration", IntegerType()),
    StructField("date_unregistration", IntegerType()),
])

student_assessment = StructType([
    StructField("id_assessment", IntegerType()),
    StructField("id_student", IntegerType()),
    StructField("date_submitted", IntegerType()),
    StructField("is_banked", IntegerType()),
    StructField("score", DoubleType()),
])

student_vle = StructType([
    StructField("code_module", StringType()),
    StructField("code_presentation", StringType()),
    StructField("id_student", IntegerType()),
    StructField("id_site", IntegerType()),
    StructField("date", IntegerType()),
    StructField("sum_click", IntegerType()),
])

TABLES = {
    "courses": courses,
    "assessments": assessments,
    "vle": vle,
    "studentInfo": student_info,
    "studentRegistration": student_registration,
    "studentAssessment": student_assessment,
    "studentVle": student_vle,
}
