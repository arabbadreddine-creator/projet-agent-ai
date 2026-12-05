import json
import os
import sqlite3
import time

# Force l'utilisation du cache local Hugging Face pour éviter les attentes réseau
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import chromadb
from chromadb.utils import embedding_functions
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

DB_PATH = "pipelines_data.db"


@tool
def obtenir_schema_bdd() -> str:
    """Récupère la liste des tables et colonnes de la base SQLite des pipelines Data."""
    print("[Outil SQL] Lecture du schéma...")
    conn = sqlite3.connect(DB_PATH)
    curseur = conn.cursor()
    curseur.execute("SELECT name, sql FROM sqlite_master WHERE type='table';")
    tables = curseur.fetchall()
    conn.close()
    return json.dumps([{"table": t[0], "schema": t[1]} for t in tables], ensure_ascii=False)


@tool
def executer_requete_sql(requete_sql: str) -> str:
    """Exécute une requête SQL SELECT en lecture seule sur la base SQLite."""
    print(f"[Outil SQL] Exécution : {requete_sql}")
    if not requete_sql.strip().upper().startswith("SELECT"):
        return "Erreur de sécurité : seules les requêtes SELECT sont autorisées."
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        curseur = conn.cursor()
        curseur.execute(requete_sql)
        lignes = [dict(row) for row in curseur.fetchall()]
        conn.close()
        return json.dumps(lignes, ensure_ascii=False)
    except sqlite3.Error as e:
        return f"Erreur SQL : {e}"


def creer_agent():
    """Initialise et retourne l'agent LangGraph hybride (SQL + RAG + Mémoire)."""
    print("[Init] Chargement du modèle d'embedding local...")
    try:
        embedding_multilingue = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="paraphrase-multilingual-MiniLM-L12-v2"
        )
    except Exception:
        # Réactive le téléchargement uniquement si le modèle n'est pas encore en cache
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        embedding_multilingue = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="paraphrase-multilingual-MiniLM-L12-v2"
        )

    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    collection_docs = chroma_client.get_or_create_collection(
        name="mes_documents_v2",
        embedding_function=embedding_multilingue,
    )
    print(f"[Init] ChromaDB prêt ({collection_docs.count()} chunks indexés).")

    @tool
    def chercher_dans_docs(requete: str) -> str:
        """Recherche des commandes ou définitions techniques dans les PDF Docker et Kubernetes."""
        debut = time.time()
        print(f"[Outil RAG] Recherche en cours pour : '{requete}'...")

        if collection_docs.count() == 0:
            return "Base documentaire vide. Exécute d'abord 'python rag_pdf.py' pour indexer les PDF."

        # Limité à 3 passages pour accélérer la synthèse par le LLM
        resultats = collection_docs.query(query_texts=[requete], n_results=3)
        passages = resultats["documents"][0]
        sources = resultats["metadatas"][0]

        print(f"[Outil RAG] Terminé en {time.time() - debut:.2f}s.")
        return "\n---\n".join(
            f"[{meta['source']}, Page {meta['page']}] :\n{texte[:700]}"
            for texte, meta in zip(passages, sources)
        )

    # Timeout court (15s) pour basculer rapidement sur Ollama si Gemini ne répond pas
    llm_gemini = ChatOpenAI(
        model="gemini-2.5-flash",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=os.environ.get("GEMINI_API_KEY"),
        temperature=0,
        timeout=15,
        max_retries=1,
    )

    llm_ollama = ChatOpenAI(
        model="llama3.2",
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        temperature=0,
        timeout=60,
    )

    llm_resilient = llm_gemini.with_fallbacks([llm_ollama])
    outils = [obtenir_schema_bdd, executer_requete_sql, chercher_dans_docs]

    return create_react_agent(
        model=llm_resilient,
        tools=outils,
        checkpointer=MemorySaver(),
        prompt=(
            "Tu es un ingénieur Data & DevOps autonome. Utilise les outils SQL pour les statistiques "
            "des pipelines et 'chercher_dans_docs' pour les questions Docker/Kubernetes. "
            "Cite toujours les fichiers et numéros de pages PDF utilisés."
        ),
    )