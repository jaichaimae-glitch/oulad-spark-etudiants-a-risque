"""Tableau de bord Streamlit : étudiants à risque et comparaison des modèles.

Lit uniquement les CSV exportés par le pipeline (outputs/).
Lancement : streamlit run dashboard/app.py
"""
import glob
from pathlib import Path

import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parent.parent
PREDICTIONS = RACINE / "outputs" / "predictions"
METRIQUES = RACINE / "outputs" / "metriques.csv"

st.set_page_config(page_title="Étudiants à risque", layout="wide")
st.title("Détection précoce des étudiants à risque")
st.caption("Projet Spark · JAI Chaimae et BOUADOU Hasnaa")


@st.cache_data
def charger_predictions():
    fichiers = glob.glob(str(PREDICTIONS / "*" / "part-*.csv"))
    if not fichiers:
        return pd.DataFrame()
    return pd.concat((pd.read_csv(f) for f in fichiers), ignore_index=True)


onglet_liste, onglet_modeles = st.tabs(["Étudiants à risque", "Comparaison des modèles"])

with onglet_liste:
    df = charger_predictions()
    if df.empty:
        st.info("Aucune prédiction trouvée. Lancez d'abord `python src/pipeline.py`.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        horizon = c1.selectbox("Horizon (semaines)", sorted(df.horizon_semaines.unique()))
        modele = c2.selectbox("Modèle", sorted(df.modele.unique()))
        module = c3.selectbox("Module", ["Tous"] + sorted(df.code_module.unique()))
        seuil = c4.slider("Seuil de probabilité", 0.0, 1.0, 0.5, 0.05)

        vue = df[(df.horizon_semaines == horizon) & (df.modele == modele) & (df.probabilite_risque >= seuil)]
        if module != "Tous":
            vue = vue[vue.code_module == module]
        st.metric("Étudiants signalés", len(vue))
        st.dataframe(vue.sort_values("probabilite_risque", ascending=False), use_container_width=True)

with onglet_modeles:
    if METRIQUES.exists():
        m = pd.read_csv(METRIQUES)
        st.dataframe(m, use_container_width=True)
        st.line_chart(m.pivot(index="horizon_semaines", columns="modele", values="auc"))
    else:
        st.info("Les métriques apparaîtront après l'exécution du pipeline.")
