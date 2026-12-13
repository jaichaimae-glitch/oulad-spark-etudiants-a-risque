"""Tableau de bord Streamlit : étudiants à risque et comparaison des modèles.

Lit uniquement les CSV exportés par le pipeline (outputs/) : pas besoin de Spark.
Lancement : streamlit run dashboard/app.py
"""
import glob
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parent.parent
PREDICTIONS = RACINE / "outputs" / "predictions"
METRIQUES = RACINE / "outputs" / "metriques.csv"
VARIABLES = RACINE / "outputs" / "variables.csv"
EXPLICATIONS = RACINE / "outputs" / "explications"
FLUX = RACINE / "outputs" / "flux"
SURVIE = RACINE / "outputs" / "survie"
SURVIE_METRIQUES = RACINE / "outputs" / "survie_metriques.csv"
FIN_MODULE_SEMAINES = 39   # au-delà : pas de décrochage prévu avant la fin du module

# Amélioration 1 : traduire les variables du modèle en raisons lisibles et en actions pour le tuteur
LIBELLES = {
    "jours_actifs": ("Jours de connexion", "activite"),
    "clics_total": ("Clics sur la plateforme", "activite"),
    "clics_derniere_semaine": ("Activité de la dernière semaine", "activite"),
    "jours_depuis_derniere_activite": ("Jours depuis la dernière connexion", "activite"),
    "clics_contenu": ("Consultation des contenus du cours", "activite"),
    "clics_ressource": ("Ressources consultées", "activite"),
    "clics_accueil": ("Visites de la page d'accueil", "activite"),
    "clics_forum": ("Participation au forum", "forum"),
    "clics_quiz": ("Quiz réalisés", "devoirs"),
    "nb_devoirs_dus": ("Devoirs déjà dus", "devoirs"),
    "nb_devoirs_rendus": ("Devoirs rendus", "devoirs"),
    "nb_devoirs_manquants": ("Devoirs non rendus", "devoirs"),
    "nb_retards": ("Devoirs rendus en retard", "devoirs"),
    "note_moyenne": ("Note moyenne", "notes"),
    "a_une_note": ("Au moins une note obtenue", "notes"),
    "date_registration": ("Date d'inscription", "inscription"),
    "num_of_prev_attempts": ("Tentatives précédentes du module", "parcours"),
    "studied_credits": ("Crédits suivis en parallèle", "parcours"),
}
CATEGORIES = {
    "code_module": ("Module", "module"), "gender": ("Genre", "profil"), "region": ("Région", "profil"),
    "highest_education": ("Niveau d'études", "profil"), "imd_band": ("Indice de défavorisation", "profil"),
    "age_band": ("Tranche d'âge", "profil"), "disability": ("Handicap déclaré", "profil"),
}
ACTIONS = {
    "activite": "Contacter l'étudiant (message ou appel) pour comprendre la baisse d'activité",
    "devoirs": "Rappeler les échéances et proposer un accompagnement pour les devoirs",
    "notes": "Proposer du tutorat sur les notions des premiers devoirs",
    "forum": "Encourager la participation au forum ou à un groupe d'entraide",
    "inscription": "Proposer une séance d'accueil ou de rattrapage du début de module",
    "parcours": "Vérifier la charge de travail et orienter vers le conseil pédagogique",
    "module": "Signaler au responsable du module, où le risque est plus élevé",
    "profil": "Orienter vers les services d'accompagnement adaptés",
}


def traduire(variable, ecart):
    """Variable du modèle + écart à la moyenne -> (raison lisible, famille d'action)."""
    if variable in LIBELLES:
        libelle, famille = LIBELLES[variable]
        return f"{libelle} {'en dessous' if ecart < 0 else 'au-dessus'} de la moyenne", famille
    for prefixe, (libelle, famille) in CATEGORIES.items():
        if variable.startswith(prefixe + "_ohe_"):
            valeur = variable[len(prefixe) + 5:]
            return (f"{libelle} : {valeur}" if ecart > 0 else f"{libelle} autre que {valeur}"), famille
    return variable, "profil"

NOMS_MODELES = {"regression_logistique": "Régression logistique", "random_forest": "Random Forest"}
NOMS_METRIQUES = {"rappel": "Rappel", "precision": "Précision", "f1": "F1", "auc": "AUC"}
COULEURS = alt.Scale(domain=list(NOMS_MODELES.values()), range=["#2f6fb0", "#e07b39"])

st.set_page_config(page_title="Étudiants à risque", layout="wide")
st.title("Détection précoce des étudiants à risque")
st.caption("Projet Spark · JAI Chaimae et BOUADOU Hasnaa")


@st.cache_data
def charger_predictions():
    fichiers = glob.glob(str(PREDICTIONS / "*" / "part-*.csv"))
    if not fichiers:
        return pd.DataFrame()
    df = pd.concat((pd.read_csv(f) for f in fichiers), ignore_index=True)
    if "modele" in df.columns:
        df["nom_modele"] = df["modele"].map(NOMS_MODELES)
    return df


@st.cache_data
def charger_explications():
    fichiers = glob.glob(str(EXPLICATIONS / "*" / "part-*.csv"))
    if not fichiers:
        return pd.DataFrame()
    df = pd.concat((pd.read_csv(f) for f in fichiers), ignore_index=True)
    for k in (1, 2, 3):
        trad = [traduire(v, e) if isinstance(v, str) else (None, None)
                for v, e in zip(df[f"raison_{k}"], df[f"ecart_{k}"])]
        df[f"texte_{k}"] = [t for t, _ in trad]
        df[f"famille_{k}"] = [f for _, f in trad]
    df["raisons"] = df[["texte_1", "texte_2", "texte_3"]].apply(
        lambda r: " ; ".join(x for x in r if isinstance(x, str)), axis=1)
    # Action : celle de la première raison qui ne relève pas du profil (sur laquelle on peut agir)
    def action(r):
        familles = [r[f"famille_{k}"] for k in (1, 2, 3) if isinstance(r[f"famille_{k}"], str)]
        utiles = [f for f in familles if f != "profil"] or familles
        return ACTIONS.get(utiles[0], "") if utiles else ""
    df["action"] = df.apply(action, axis=1)
    return df


@st.cache_data
def charger_survie():
    fichiers = sorted(glob.glob(str(SURVIE / "S*.csv")))
    if not fichiers:
        return pd.DataFrame()
    df = pd.concat((pd.read_csv(f) for f in fichiers), ignore_index=True)
    for c in ["semaine_tot", "semaine_probable", "semaine_tard"]:
        df[c] = df[c].where(df[c] <= FIN_MODULE_SEMAINES)   # vide = après la fin du module
    return df


@st.cache_data
def charger_csv(chemin):
    if not Path(chemin).exists():
        return pd.DataFrame()
    df = pd.read_csv(chemin)
    if "modele" in df.columns:
        df["nom_modele"] = df["modele"].map(NOMS_MODELES)
    return df


def courbe_roc(label, proba):
    """Taux de faux positifs et de vrais positifs pour tous les seuils possibles."""
    ordre = np.argsort(-proba)
    y = np.asarray(label)[ordre]
    vp = np.concatenate([[0], np.cumsum(y)])
    fp = np.concatenate([[0], np.cumsum(1 - y)])
    tpr, fpr = vp / max(y.sum(), 1), fp / max((1 - y).sum(), 1)
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))  # aire par trapèzes
    # 200 points suffisent pour tracer la courbe
    idx = np.unique(np.linspace(0, len(tpr) - 1, 200).astype(int))
    return fpr[idx], tpr[idx], auc


preds = charger_predictions()
explications = charger_explications()
survie = charger_survie()
survie_metriques = charger_csv(SURVIE_METRIQUES)
metriques = charger_csv(METRIQUES)
variables = charger_csv(VARIABLES)

if preds.empty:
    st.info("Aucune prédiction trouvée. Lancez d'abord `spark-submit --driver-memory 4g src/entrainer_et_exporter.py` dans le conteneur.")
    st.stop()

horizons = sorted(preds.horizon_semaines.unique())
onglets = st.tabs(["Étudiants à risque", "Comparaison S2, S4, S8", "Courbes ROC", "Variables", "Quand ?", "Équité", "En direct"])

# ---------------------------------------------------------------- 1. Liste des étudiants
with onglets[0]:
    c1, c2, c3, c4 = st.columns(4)
    horizon = c1.selectbox("Horizon (semaines)", horizons, index=len(horizons) // 2)
    nom_modele = c2.selectbox("Modèle", list(NOMS_MODELES.values()))
    module = c3.selectbox("Module", ["Tous"] + sorted(preds.code_module.unique()))
    seuil = c4.slider("Seuil de probabilité", 0.05, 0.95, 0.5, 0.05)

    base = preds[(preds.horizon_semaines == horizon) & (preds.nom_modele == nom_modele)]
    if module != "Tous":
        base = base[base.code_module == module]
    signales = base[base.probabilite_risque >= seuil]

    # Le label réel est connu pour 2014 : on peut montrer l'effet du seuil
    vp = int((signales.label == 1).sum())
    rappel = vp / max(int((base.label == 1).sum()), 1)
    precision = vp / max(len(signales), 1)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Étudiants signalés", f"{len(signales)}")
    k2.metric("Part des inscrits", f"{len(signales) / max(len(base), 1):.0%}")
    k3.metric("Rappel à ce seuil", f"{rappel:.0%}", help="Part des étudiants réellement à risque qui sont signalés.")
    k4.metric("Précision à ce seuil", f"{precision:.0%}", help="Part des étudiants signalés qui sont réellement à risque.")

    cles = ["horizon_semaines", "code_module", "code_presentation", "id_student"]
    colonnes = ["id_student", "code_module", "code_presentation", "probabilite_risque"]
    if not explications.empty:
        signales = signales.merge(explications[cles + ["raisons", "action"]], on=cles, how="left")
        colonnes += ["raisons", "action"]
    if not survie.empty:
        signales = signales.merge(survie[cles + ["semaine_tot", "semaine_probable"]], on=cles, how="left")
        colonnes += ["semaine_tot", "semaine_probable"]
    colonnes += ["clics_total", "jours_actifs", "nb_devoirs_rendus", "note_moyenne"]
    signales = signales.sort_values("probabilite_risque", ascending=False)
    st.dataframe(
        signales[colonnes], use_container_width=True, hide_index=True,
        column_config={"probabilite_risque": st.column_config.ProgressColumn(
                           "Probabilité de risque", min_value=0.0, max_value=1.0, format="%.2f"),
                       "raisons": st.column_config.TextColumn("Raisons principales", width="large"),
                       "action": st.column_config.TextColumn("Action suggérée", width="large"),
                       "semaine_tot": st.column_config.NumberColumn(
                           "Agir avant la semaine", help="25 % de risque d'avoir décroché à cette semaine (analyse de survie)."),
                       "semaine_probable": st.column_config.NumberColumn(
                           "Décrochage probable (semaine)", help="Semaine médiane prédite si l'étudiant abandonne ; vide = après la fin du module.")})

    # Fiche d'un étudiant : ses trois raisons, avec leur poids dans la décision
    if not explications.empty and not signales.empty:
        st.subheader("Fiche étudiant")
        st.caption("Raisons calculées avec la régression logistique : contribution de chaque variable au score "
                   "de risque, par rapport à un étudiant moyen.")
        choix = st.selectbox("Étudiant signalé", signales.id_student.tolist()[:500])
        ligne = explications[(explications.horizon_semaines == horizon) & (explications.id_student == choix)]
        if not ligne.empty:
            e = ligne.iloc[0]
            detail = pd.DataFrame([{"raison": e[f"texte_{k}"], "contribution": e[f"contribution_{k}"],
                                    "action": ACTIONS.get(e[f"famille_{k}"], "")}
                                   for k in (1, 2, 3) if isinstance(e[f"texte_{k}"], str)])
            g, d = st.columns([3, 2])
            g.altair_chart(alt.Chart(detail).mark_bar(color="#c0392b").encode(
                x=alt.X("contribution:Q", title="Contribution au risque"),
                y=alt.Y("raison:N", sort="-x", title=None),
                tooltip=["raison", alt.Tooltip("contribution:Q", format=".2f")]).properties(height=160),
                use_container_width=True)
            d.markdown("**Actions suggérées**")
            for a in dict.fromkeys(detail.action):
                d.markdown(f"- {a}")

# ---------------------------------------------------------------- 2. Comparaison des horizons
with onglets[1]:
    if metriques.empty:
        st.info("outputs/metriques.csv est absent.")
    else:
        st.markdown("Chaque graphique suit une métrique quand on attend 2, 4 puis 8 semaines avant de prédire.")
        long = metriques.melt(id_vars=["horizon_semaines", "nom_modele"],
                              value_vars=list(NOMS_METRIQUES), var_name="metrique", value_name="valeur")
        long["metrique"] = long["metrique"].map(NOMS_METRIQUES)
        graphique = (alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("horizon_semaines:O", title="Horizon (semaines)"),
            y=alt.Y("valeur:Q", title=None, scale=alt.Scale(zero=False)),
            color=alt.Color("nom_modele:N", title="Modèle", scale=COULEURS),
            tooltip=["nom_modele", "horizon_semaines", alt.Tooltip("valeur:Q", format=".3f")])
            .properties(width=220, height=220)
            .facet(column=alt.Column("metrique:N", title=None, sort=list(NOMS_METRIQUES.values()))))
        st.altair_chart(graphique)
        tableau = metriques.drop(columns="modele").set_index(["horizon_semaines", "nom_modele"])
        st.dataframe(tableau.style.format("{:.3f}"), use_container_width=True)

# ---------------------------------------------------------------- 3. Courbes ROC
with onglets[2]:
    st.markdown("La courbe ROC montre, pour chaque seuil, la part des étudiants à risque repérés (axe vertical) "
                "contre la part des étudiants qui réussissent signalés à tort (axe horizontal). "
                "Plus la courbe monte vite vers le coin en haut à gauche, meilleur est le modèle ; l'AUC est l'aire sous la courbe.")
    horizon_roc = st.radio("Horizon", horizons, horizontal=True, format_func=lambda h: f"S{h}")
    points = []
    for nom in NOMS_MODELES.values():
        d = preds[(preds.horizon_semaines == horizon_roc) & (preds.nom_modele == nom)]
        if d.empty:
            continue
        fpr, tpr, auc = courbe_roc(d.label.values, d.probabilite_risque.values)
        points.append(pd.DataFrame({"fpr": fpr, "tpr": tpr, "modele": f"{nom} (AUC {auc:.3f})"}))
    roc = pd.concat(points)
    diagonale = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
        strokeDash=[4, 4], color="gray").encode(x="x", y="y")
    courbes = alt.Chart(roc).mark_line().encode(
        x=alt.X("fpr:Q", title="Faux positifs (part des réussites signalées)"),
        y=alt.Y("tpr:Q", title="Rappel (part des étudiants à risque repérés)"),
        color=alt.Color("modele:N", title="Modèle"))
    st.altair_chart((diagonale + courbes).properties(height=420), use_container_width=True)
    st.caption("La diagonale en pointillés correspond à un tirage au hasard (AUC = 0,5).")

# ---------------------------------------------------------------- 4. Variables
with onglets[3]:
    if variables.empty:
        st.info("outputs/variables.csv est absent. Relancez `spark-submit --driver-memory 4g src/entrainer_et_exporter.py`.")
    else:
        horizon_var = st.radio("Horizon ", horizons, horizontal=True, format_func=lambda h: f"S{h}")
        n = st.slider("Nombre de variables affichées", 5, 30, 15)
        g, d = st.columns(2)

        poids = variables[(variables.horizon_semaines == horizon_var) & (variables.mesure == "poids")].copy()
        poids["sens"] = np.where(poids.valeur > 0, "augmente le risque", "diminue le risque")
        poids = poids.reindex(poids.valeur.abs().sort_values(ascending=False).index).head(n)
        g.subheader("Régression logistique : poids")
        g.caption("Variables mises à la même échelle : on peut comparer les poids entre eux.")
        g.altair_chart(alt.Chart(poids).mark_bar().encode(
            x=alt.X("valeur:Q", title="Poids"),
            y=alt.Y("variable:N", sort="-x", title=None),
            color=alt.Color("sens:N", title=None,
                            scale=alt.Scale(domain=["augmente le risque", "diminue le risque"],
                                            range=["#c0392b", "#2f8f5b"])),
            tooltip=["variable", alt.Tooltip("valeur:Q", format="+.3f")]), use_container_width=True)

        imp = variables[(variables.horizon_semaines == horizon_var) & (variables.mesure == "importance")]
        imp = imp.sort_values("valeur", ascending=False).head(n)
        d.subheader("Random Forest : importance")
        d.caption("Part de l'aide apportée par chaque variable (total = 1), sans indiquer le sens.")
        d.altair_chart(alt.Chart(imp).mark_bar(color="#e07b39").encode(
            x=alt.X("valeur:Q", title="Importance"),
            y=alt.Y("variable:N", sort="-x", title=None),
            tooltip=["variable", alt.Tooltip("valeur:Q", format=".3f")]), use_container_width=True)


# ---------------------------------------------------------------- 5. Semaine de décrochage (amélioration 3)
with onglets[4]:
    if survie.empty:
        st.info("Lancez `spark-submit --driver-memory 4g src/survie.py` dans le conteneur pour estimer "
                "la semaine de décrochage.")
    else:
        st.markdown("Le classifieur dit **qui** est à risque ; une régression de survie AFT (MLlib) estime "
                    "**quand** il risque de se désinscrire, s'il abandonne. Elle apprend sur les étudiants de 2013 "
                    "qui se sont désinscrits, et elle est comparée à une référence naïve : annoncer à tous la "
                    "semaine médiane d'abandon de 2013.")
        if not survie_metriques.empty:
            hs = st.radio("Horizon", sorted(survie_metriques.horizon_semaines.unique()), horizontal=True,
                          format_func=lambda h: f"S{h}", key="horizon_survie")
            m = survie_metriques[survie_metriques.horizon_semaines == hs].iloc[0]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Indice de concordance", f"{m.c_index:.2f}",
                      help="Probabilité que, de deux étudiants, celui qui décroche le premier ait la semaine "
                           "prédite la plus tôt (0,5 = hasard, 1 = parfait).")
            reference = m.get("erreur_mediane_reference")
            k2.metric("Erreur médiane", f"{m.erreur_mediane_semaines:.0f} sem.",
                      delta=(f"{m.erreur_mediane_semaines - reference:+.0f} sem. vs référence"
                             if pd.notna(reference) else None), delta_color="inverse",
                      help="Écart entre semaine prédite et semaine réelle, pour ceux qui ont décroché.")
            k3.metric("À 2 semaines près", f"{m.part_a_2_semaines_pres:.0%}")
            k4.metric("Alerte à temps", f"{m.part_alerte_a_temps:.0%}",
                      help="Part des abandons survenus après la semaine « Agir avant la semaine ».")
            if m.donnees == "factices":
                st.warning("Durées factices : ces chiffres montrent que la chaîne fonctionne, pas des résultats réels.")
            abandons = survie[(survie.horizon_semaines == hs) & (survie.evenement == 1)]
            comp = pd.concat([
                pd.DataFrame({"semaine": abandons.semaine_reelle, "serie": "Semaine réelle"}),
                pd.DataFrame({"semaine": abandons.semaine_probable.dropna(), "serie": "Semaine prédite"})])
            st.altair_chart(alt.Chart(comp).mark_bar(opacity=0.6).encode(
                x=alt.X("semaine:Q", bin=alt.Bin(step=1), title="Semaine du module"),
                y=alt.Y("count():Q", title="Étudiants", stack=None),
                color=alt.Color("serie:N", title=None,
                                scale=alt.Scale(range=["#c0392b", "#4c78a8"]))).properties(height=260),
                use_container_width=True)
            st.caption("Étudiants de 2014 qui se sont réellement désinscrits : répartition des semaines réelles "
                       "et prédites. Les prédictions au-delà de la fin du module ne sont pas affichées.")


# ---------------------------------------------------------------- 6. Équité (amélioration 4)
ATTRIBUTS = {"gender": "Genre", "age_band": "Tranche d'âge", "disability": "Handicap", "imd_band": "Indice IMD"}
with onglets[5]:
    if not set(ATTRIBUTS) <= set(preds.columns):
        st.info("Relancez `entrainer_et_exporter.py` : les prédictions doivent contenir les colonnes de profil.")
    else:
        st.markdown("Le modèle se trompe-t-il plus pour certains profils ? On compare, groupe par groupe, le "
                    "**rappel** (étudiants à risque repérés), la **précision** (signalements justes) et les "
                    "**faux négatifs** (étudiants à risque laissés sans aide).")
        c1, c2, c3 = st.columns(3)
        he = c1.selectbox("Horizon", horizons, index=len(horizons) - 1, format_func=lambda h: f"S{h}", key="h_eq")
        me = c2.selectbox("Modèle", list(NOMS_MODELES), format_func=NOMS_MODELES.get, key="m_eq")
        se = c3.slider("Seuil", 0.05, 0.95, 0.5, 0.05, key="s_eq")
        p = preds[(preds.horizon_semaines == he) & (preds.modele == me)].copy()
        p["signale"] = p.probabilite_risque >= se
        lignes = []
        for col, nom in ATTRIBUTS.items():
            for groupe, g in p.fillna({col: "Inconnu"}).groupby(col):
                risque, signale = g.label == 1, g.signale
                vp, fn = int((risque & signale).sum()), int((risque & ~signale).sum())
                fp = int((~risque & signale).sum())
                lignes.append({"attribut": nom, "groupe": str(groupe), "effectif": len(g), "a_risque": int(risque.sum()),
                               "rappel": vp / max(vp + fn, 1), "precision": vp / max(vp + fp, 1),
                               "faux_negatifs": fn, "taux_faux_negatifs": fn / max(vp + fn, 1)})
        eq = pd.DataFrame(lignes)
        ecarts = (eq[eq.a_risque >= 30].groupby("attribut")
                  .agg(ecart=("rappel", lambda r: r.max() - r.min())).reset_index())
        cols = st.columns(len(ecarts))
        for col, e in zip(cols, ecarts.itertuples()):
            col.metric(f"Écart de rappel : {e.attribut}", f"{e.ecart:.0%}".replace("%", " pts"),
                       help="Différence entre le groupe le mieux et le moins bien repéré (groupes de 30 étudiants à risque ou plus).")
        long = eq.melt(id_vars=["attribut", "groupe"], value_vars=["rappel", "precision"],
                       var_name="mesure", value_name="valeur")
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("groupe:N", title=None, axis=alt.Axis(labelAngle=-30)),
            xOffset="mesure:N",
            y=alt.Y("valeur:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            color=alt.Color("mesure:N", title=None, scale=alt.Scale(domain=["rappel", "precision"],
                                                                    range=["#c0392b", "#4c78a8"])),
            tooltip=["attribut", "groupe", "mesure", alt.Tooltip("valeur:Q", format=".1%")])
            .properties(width=220, height=220)
            .facet(facet=alt.Facet("attribut:N", title=None), columns=2)
            .resolve_scale(x="independent", xOffset="independent"))
        st.dataframe(eq, use_container_width=True, hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.2f")
                                    for c in ["rappel", "precision", "taux_faux_negatifs"]})
        st.caption("Un groupe avec un rappel plus faible a plus d'étudiants à risque non repérés. "
                   "Les petits groupes (moins de 30 étudiants à risque) varient beaucoup par hasard : "
                   "à interpréter avec prudence.")


# ---------------------------------------------------------------- 7. Score en direct (amélioration 2)
@st.fragment(run_every=3)
def vue_en_direct():
    """Relue toutes les 3 secondes : affiche les scores écrits par src/streaming_score.py."""
    historique = FLUX / "historique.csv"
    if not historique.exists():
        st.info("Aucun flux en cours. Dans le conteneur, lancez `spark-submit --driver-memory 4g "
                "src/streaming_score.py`, puis dans un 2e terminal `spark-submit --driver-memory 2g "
                "src/streaming_simulateur.py`.")
        return
    try:
        h = pd.read_csv(historique)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):   # fichier en cours d'écriture
        return
    if h.empty:
        return
    jour = int(h.jour.max())
    courant = h[h.jour == jour]
    seuil = 0.5
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Jour de cours", jour)
    k2.metric("Modèle utilisé", f"S{int(courant.modele_semaines.iloc[0])}")
    signales = int((courant.probabilite_risque >= seuil).sum())
    avant = h[h.jour == jour - 1]
    k3.metric("Étudiants à risque", signales,
              delta=signales - int((avant.probabilite_risque >= seuil).sum()) if not avant.empty else None,
              delta_color="inverse")
    k4.metric("Étudiants suivis", len(courant))
    st.caption("Le score est recalculé à chaque nouveau jour de clics. Avant le jour 14 on applique déjà le "
               "modèle S2 à une activité incomplète : les scores du début sont donc pessimistes. Le modèle "
               "change aux jours 28 et 56, ce qui crée un saut dans la courbe.")

    par_jour = (h.assign(a_risque=h.probabilite_risque >= seuil)
                .groupby("jour", as_index=False).agg(a_risque=("a_risque", "sum")))
    st.altair_chart(alt.Chart(par_jour).mark_line(point=True, color="#c0392b").encode(
        x=alt.X("jour:Q", title="Jour de cours"),
        y=alt.Y("a_risque:Q", title="Étudiants à risque"),
        tooltip=["jour", "a_risque"]).properties(height=220), use_container_width=True)

    # Étudiants dont le risque a le plus augmenté en 7 jours : ceux à contacter en priorité
    cles = ["code_module", "code_presentation", "id_student"]
    il_y_a_7 = h[h.jour == max(jour - 7, int(h.jour.min()))][cles + ["probabilite_risque"]]
    hausse = courant.merge(il_y_a_7, on=cles, suffixes=("", "_7j"), how="left")
    hausse["hausse_7j"] = (hausse.probabilite_risque - hausse.probabilite_risque_7j).round(3)
    hausse = hausse[hausse.probabilite_risque >= seuil].sort_values("hausse_7j", ascending=False).head(20)
    g, d = st.columns([3, 2])
    g.subheader("Plus fortes hausses sur 7 jours")
    g.dataframe(hausse[cles + ["probabilite_risque", "hausse_7j", "jours_actifs",
                               "jours_depuis_derniere_activite"]],
                use_container_width=True, hide_index=True,
                column_config={"probabilite_risque": st.column_config.ProgressColumn(
                    "Risque", min_value=0.0, max_value=1.0, format="%.2f")})
    if not hausse.empty:
        etudiant = hausse.id_student.iloc[0]
        d.subheader(f"Évolution de l'étudiant {etudiant}")
        suivi = h[h.id_student == etudiant]
        d.altair_chart(alt.Chart(suivi).mark_line(point=True).encode(
            x=alt.X("jour:Q", title="Jour"),
            y=alt.Y("probabilite_risque:Q", title="Risque", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("code_module:N", title="Module"),
            tooltip=["jour", "probabilite_risque", "clics_total"]).properties(height=220),
            use_container_width=True)


with onglets[6]:
    vue_en_direct()
