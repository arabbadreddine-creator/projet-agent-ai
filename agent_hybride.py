import json
import os
import sqlite3
import chromadb
from chromadb.utils import embedding_functions
from openai import InternalServerError, OpenAI, RateLimitError

# 1. Clients LLM (Cloud Gemini + Fallback Local Ollama)
client_gemini = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.environ.get("GEMINI_API_KEY"),
    max_retries=2,
)

client_ollama = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

DB_PATH = "pipelines_data.db"

# 2. Connexion à la base vectorielle RAG existante
embedding_multilingue = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"
)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection_docs = chroma_client.get_or_create_collection(
    name="mes_documents_v2",
    embedding_function=embedding_multilingue,
)


# 3. Définition des 3 outils de l'Agent (2 outils SQL + 1 outil RAG)
def obtenir_schema_bdd() -> str:
    """Retourne la structure des tables SQLite."""
    conn = sqlite3.connect(DB_PATH)
    curseur = conn.cursor()
    curseur.execute("SELECT name, sql FROM sqlite_master WHERE type='table';")
    tables = curseur.fetchall()
    conn.close()
    return json.dumps([{"table": t[0], "schema": t[1]} for t in tables], ensure_ascii=False)


def executer_requete_sql(requete_sql: str) -> str:
    """Exécute une requête SQL SELECT en lecture seule."""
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


def chercher_dans_docs(requete: str) -> str:
    """Recherche des commandes ou définitions techniques dans les PDF Docker et Kubernetes."""
    if collection_docs.count() == 0:
        return "La base documentaire est vide. Lance d'abord 'rag_pdf.py' pour indexer les PDF."

    resultats = collection_docs.query(query_texts=[requete], n_results=4)
    passages = resultats["documents"][0]
    sources = resultats["metadatas"][0]

    extraits = [
        f"[{meta['source']}, Page {meta['page']}] :\n{texte}"
        for texte, meta in zip(passages, sources)
    ]
    return "\n---\n".join(extraits)


OUTILS_DISPONIBLES = [
    {
        "type": "function",
        "function": {
            "name": "obtenir_schema_bdd",
            "description": "Récupère la liste des tables et colonnes de la base SQLite des pipelines Data.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "executer_requete_sql",
            "description": "Exécute une requête SQL SELECT sur la base des pipelines Data.",
            "parameters": {
                "type": "object",
                "properties": {
                    "requete_sql": {
                        "type": "string",
                        "description": "Requête SQL SELECT valide pour SQLite.",
                    }
                },
                "required": ["requete_sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "chercher_dans_docs",
            "description": "Recherche des commandes, architectures ou procédures dans la documentation PDF Docker et Kubernetes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "requete": {
                        "type": "string",
                        "description": "Mots-clés ou question technique à rechercher dans les PDF.",
                    }
                },
                "required": ["requete"],
            },
        },
    },
]

FONCTIONS_PYTHON = {
    "obtenir_schema_bdd": obtenir_schema_bdd,
    "executer_requete_sql": executer_requete_sql,
    "chercher_dans_docs": chercher_dans_docs,
}


# 4. Appel LLM avec bascule automatique
def appeler_llm(messages: list[dict]):
    try:
        return client_gemini.chat.completions.create(
            model="gemini-2.5-flash",
            messages=messages,
            tools=OUTILS_DISPONIBLES,
            temperature=0,
        )
    except (InternalServerError, RateLimitError):
        print("[Fallback] Bascule vers Ollama local (llama3.2)...")
        return client_ollama.chat.completions.create(
            model="llama3.2",
            messages=messages,
            tools=OUTILS_DISPONIBLES,
            temperature=0,
        )


# 5. Boucle autonome avec mémoire conversationnelle persistante sur la session
def traiter_tour_conversation(messages: list[dict], question: str, max_etapes: int = 6) -> str:
    messages.append({"role": "user", "content": question})

    for etape in range(1, max_etapes + 1):
        reponse = appeler_llm(messages)
        message_assistant = reponse.choices[0].message

        entree_assistant = message_assistant.model_dump(exclude_none=True)
        if entree_assistant.get("tool_calls") and not entree_assistant.get("content"):
            entree_assistant.pop("content", None)
        messages.append(entree_assistant)

        if not message_assistant.tool_calls:
            return message_assistant.content

        for tool_call in message_assistant.tool_calls:
            nom_outil = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments or "{}")
            print(f"  [Étape {etape} - Outil] {nom_outil}({arguments})")

            fonction = FONCTIONS_PYTHON.get(nom_outil)
            resultat = fonction(**arguments) if fonction else f"Outil inconnu : {nom_outil}"

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(resultat),
                }
            )

    return "Nombre maximum d'étapes atteint sans réponse finale."


if __name__ == "__main__":
    historique_session = [
        {
            "role": "system",
            "content": (
                "Tu es un ingénieur Data & DevOps autonome. Tu disposes d'une base SQLite "
                "(pour les statistiques et statuts des pipelines) et d'une base documentaire PDF "
                "(pour Docker et Kubernetes). Choisis les bons outils selon la question, "
                "combine-les si nécessaire, et cite toujours les fichiers et pages PDF utilisés."
            ),
        }
    ]

    print("Agent Hybride (SQL + RAG + Mémoire) prêt. Tape 'quit' pour quitter :")
    while True:
        q = input("\nToi > ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            break
        if q:
            reponse = traiter_tour_conversation(historique_session, q)
            print("\nAgent >\n" + reponse)