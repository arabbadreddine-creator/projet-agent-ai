import os
import sqlite3
import uuid
from pathlib import Path
import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage
from agent_langgraph import DB_PATH, creer_agent

st.set_page_config(
    page_title="Agent Data & DevOps (SQL + RAG)",
    page_icon="🤖",
    layout="wide",
)


# Mise en cache pour éviter de recharger ChromaDB et effacer la mémoire à chaque message
@st.cache_resource
def charger_agent():
    return creer_agent()


def extraire_texte(contenu) -> str:
    if isinstance(contenu, str):
        return contenu
    if isinstance(contenu, list):
        return "".join(
            bloc.get("text", "") if isinstance(bloc, dict) else str(bloc)
            for bloc in contenu
        )
    return str(contenu)


# Initialisation de l'état de session Streamlit
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "historique_ui" not in st.session_state:
    st.session_state.historique_ui = []

agent = charger_agent()

# --- BARRE LATÉRALE : État du système et aperçu des données ---
with st.sidebar:
    st.header("Configuration & Sources")

    cle_active = bool(os.environ.get("GEMINI_API_KEY"))
    st.write(f"**Modèle principal :** Gemini 2.5 Flash ({'Clé OK' if cle_active else 'Clé absente'})")
    st.write("**Fallback local :** Ollama (`llama3.2`)")

    if st.button("Nouvelle conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.historique_ui = []
        st.rerun()

    st.divider()
    st.subheader("Base SQLite (`pipelines_data.db`)")
    if Path(DB_PATH).exists():
        conn = sqlite3.connect(DB_PATH)
        curseur = conn.cursor()
        curseur.execute("SELECT pipeline_nom, technologie, statut, duree_secondes FROM executions_pipelines")
        lignes = curseur.fetchall()
        colonnes = [desc[0] for desc in curseur.description]
        conn.close()
        st.dataframe(
            [dict(zip(colonnes, ligne)) for ligne in lignes],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Documents PDF indexés (`./docs`)")
    fichiers_pdf = [f.name for f in Path("./docs").glob("*.pdf")]
    if fichiers_pdf:
        for nom in fichiers_pdf:
            st.markdown(f"- `{nom}`")
    else:
        st.caption("Aucun PDF détecté dans ./docs")

# --- ZONE PRINCIPALE : Chat interactif ---
st.title("Assistant Autonome Data & DevOps")
st.caption("Interroge simultanément la base SQLite des pipelines et la documentation PDF Docker/Kubernetes.")

# Affichage des messages précédents
for msg in st.session_state.historique_ui:
    with st.chat_message(msg["role"]):
        if msg.get("etapes"):
            with st.status("Outils exécutés par l'agent", state="complete", expanded=False):
                for etape in msg["etapes"]:
                    st.markdown(f"**Outil :** `{etape['outil']}`")
                    st.code(etape["entree"], language="json")
                    st.text(etape["sortie"][:500])
        st.markdown(msg["content"])

# Saisie d'une nouvelle question
if question := st.chat_input("Ex : Quels pipelines sont en échec et comment voir les logs d'un conteneur Docker ?"):
    st.session_state.historique_ui.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        etat_avant = agent.get_state(config)
        nb_messages_avant = len(etat_avant.values.get("messages", [])) if etat_avant.values else 0

        with st.status("Analyse et appel des outils en cours...", expanded=True) as statut:
            resultat = agent.invoke({"messages": [("user", question)]}, config=config)
            nouveaux_messages = resultat["messages"][nb_messages_avant:]

            etapes_tour = []
            appels_en_cours = {}

            for m in nouveaux_messages:
                if isinstance(m, AIMessage) and m.tool_calls:
                    for tc in m.tool_calls:
                        appels_en_cours[tc["id"]] = {
                            "outil": tc["name"],
                            "entree": str(tc["args"]),
                            "sortie": "",
                        }
                        st.markdown(f"**Action :** `{tc['name']}`")
                        st.code(str(tc["args"]), language="json")
                elif isinstance(m, ToolMessage):
                    if m.tool_call_id in appels_en_cours:
                        appels_en_cours[m.tool_call_id]["sortie"] = str(m.content)
                        etapes_tour.append(appels_en_cours[m.tool_call_id])

            statut.update(label="Traitement terminé", state="complete", expanded=False)

        reponse_finale = extraire_texte(resultat["messages"][-1].content)
        st.markdown(reponse_finale)

    st.session_state.historique_ui.append(
        {
            "role": "assistant",
            "content": reponse_finale,
            "etapes": etapes_tour,
        }
    )