"""Assistant d'analyse des appels d'offres — version autonome pour Streamlit Cloud.

Toute la logique RAG (index, recherche, prompt, génération) est dans rag_core.py.
Les passages et vecteurs sont pré-calculés dans data/chunks.json.
Le LLM est appelé via son endpoint compatible OpenAI (Gemini par défaut) ;
la clé API se configure dans Settings → Secrets : GEMINI_API_KEY.
"""
from __future__ import annotations

import os

import streamlit as st

import rag_core

st.set_page_config(page_title="Assistant appels d'offres", page_icon="📑")

# Secrets Streamlit Cloud → variables d'environnement lues par rag_core.client()
try:
    secrets = dict(st.secrets)
except FileNotFoundError:
    secrets = {}
os.environ["LLM_API_KEY"] = secrets.get("GEMINI_API_KEY", os.environ.get("LLM_API_KEY", ""))
os.environ["LLM_BASE_URL"] = secrets.get("LLM_BASE_URL", os.environ.get("LLM_BASE_URL", ""))
os.environ["LLM_MODEL"] = secrets.get("LLM_MODEL", os.environ.get("LLM_MODEL", ""))

st.title("Assistant d'analyse des appels d'offres")
st.caption("Dossier 02/F/2023 — hébergement et infogérance des systèmes d'information. "
           "Pose une question : l'assistant répond en citant ses sources.")


@st.cache_resource
def charger_index():
    """Charge les passages et le modèle d'embedding une seule fois."""
    passages, matrice = rag_core.charger_passages()
    with st.spinner("Chargement du modèle d'embedding E5 (premier appel uniquement)…"):
        rag_core.encodeur()
    return passages, matrice


passages, _ = charger_index()
st.sidebar.markdown(f"**{len(passages)} passages** indexés "
                    "(avis, règlement de consultation, 2 éclaircissements).")
methode = st.sidebar.selectbox(
    "Méthode de recherche",
    ["hybride", "dense", "plein_texte"],
    index=0,
    help="hybride : combine la recherche vectorielle et plein texte (défaut du projet).",
)

choix = st.radio("Question à vérifier", ["Q01", "Q15", "Autre question"], horizontal=True)
questions = {"Q01": "Quelle est la date d'ouverture des plis ?",
             "Q15": "Quel niveau de disponibilité (SLA) est exigé pour l'hébergement ?"}
question = st.text_input("Question", value=questions.get(choix, ""), key=choix)

if st.button("Demander", type="primary") and question:
    if not os.environ.get("LLM_API_KEY"):
        st.warning("Clé API manquante : ajoutez **GEMINI_API_KEY** dans "
                   "Settings → Secrets (clé gratuite sur https://aistudio.google.com/apikey).")
        st.stop()

    with st.spinner("Recherche dans le dossier puis génération de la réponse…"):
        try:
            reponse = rag_core.repondre(question, methode=methode)
        except Exception as e:
            st.error(f"Erreur lors de l'appel au modèle : {e}")
            st.stop()

    data = reponse.model_dump()
    statut = data.get("statut", "repondu")
    if statut == "repondu":
        st.success(data["reponse"])
    else:
        st.warning(f"**{statut.replace('_', ' ')}** — {data['reponse']}")

    st.markdown(f"**Confiance :** {data.get('confiance', '?')}")
    st.caption(f"Modèle : {data.get('modele', '?')} · {data.get('latence_s') or 0:.1f} s · "
               f"{data.get('tokens_entree') or 0} tokens en entrée")

    if data.get("sources"):
        st.markdown("**Sources :**")
        for s in data["sources"]:
            st.markdown(f"- {s['fichier']}, page(s) {', '.join(map(str, s['pages']))}")

    with st.expander("Passages utilisés par la recherche"):
        extraits = rag_core.rechercher(rag_core.masquer_donnees_personnelles(question)[0],
                                       methode=methode)
        for i, e in enumerate(extraits, start=1):
            pages_txt = ", ".join(map(str, e.pages))
            st.markdown(f"**Extrait {i}** — `{e.fichier}` p. {pages_txt} · "
                        f"{e.type_document}, version {e.version} · score {e.score:.3f}")
            st.text(e.texte[:600] + ("…" if len(e.texte) > 600 else ""))


with st.expander("Évaluation de la recherche (14 questions, sans LLM)"):
    st.caption("Hit@1 / Hit@5 / MRR@5 pour chaque méthode, calculés en direct sur le dossier.")
    if st.button("Lancer l'évaluation"):
        with st.spinner("Évaluation en cours (encodage des questions)…"):
            try:
                resultats = rag_core.evaluer_recherche(rag_core.charger_questions())
            except Exception as e:
                st.error(f"Erreur lors de l'évaluation : {e}")
                st.stop()
        st.markdown("| Méthode | Hit@1 | Hit@5 | MRR@5 |")
        st.markdown("|---|---|---|---|")
        for methode_nom, r in resultats.items():
            st.markdown(f"| {methode_nom} | {r['hit@1']:.2f} | {r['hit@5']:.2f} | {r['mrr@5']:.2f} |")
