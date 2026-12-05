import json
import os
import sqlite3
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


# 2. Création et remplissage d'une base SQLite de démonstration
def initialiser_bdd() -> None:
    conn = sqlite3.connect(DB_PATH)
    curseur = conn.cursor()
    curseur.execute("""
        CREATE TABLE IF NOT EXISTS executions_pipelines (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pipeline_nom TEXT NOT NULL,
            technologie TEXT NOT NULL,
            statut TEXT NOT NULL,
            duree_secondes INTEGER NOT NULL,
            lignes_traitees INTEGER NOT NULL,
            date_execution TEXT NOT NULL
        )
    """)

    curseur.execute("SELECT COUNT(*) FROM executions_pipelines")
    if curseur.fetchone()[0] == 0:
        donnees = [
            ("ingestion_transactions", "Apache Kafka", "SUCCES", 45, 125000, "2026-12-01"),
            ("ingestion_transactions", "Apache Kafka", "ECHEC", 300, 12000, "2026-12-02"),
            ("nettoyage_archives", "Apache Spark", "SUCCES", 420, 3500000, "2026-12-02"),
            ("agregation_ventes", "Apache Spark", "SUCCES", 180, 980000, "2026-12-03"),
            ("sync_entrepot", "Airflow", "ECHEC", 95, 0, "2026-12-03"),
            ("indexation_rag", "Python", "SUCCES", 32, 4500, "2026-12-04"),
        ]
        curseur.executemany(
            """
            INSERT INTO executions_pipelines
            (pipeline_nom, technologie, statut, duree_secondes, lignes_traitees, date_execution)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            donnees,
        )
        conn.commit()
    conn.close()


# 3. Définition des outils Python que l'Agent peut appeler
def obtenir_schema_bdd() -> str:
    """Retourne la structure des tables et colonnes de la base SQLite."""
    conn = sqlite3.connect(DB_PATH)
    curseur = conn.cursor()
    curseur.execute("SELECT name, sql FROM sqlite_master WHERE type='table';")
    tables = curseur.fetchall()
    conn.close()
    return json.dumps([{"table": t[0], "schema": t[1]} for t in tables], ensure_ascii=False)


def executer_requete_sql(requete_sql: str) -> str:
    """Exécute une requête SQL SELECT en lecture seule et renvoie le résultat."""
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


# Catalogue des outils au format JSON Schema attendu par le LLM
OUTILS_DISPONIBLES = [
    {
        "type": "function",
        "function": {
            "name": "obtenir_schema_bdd",
            "description": "Récupère la liste des tables et leurs colonnes. Toujours appeler cet outil en premier avant d'écrire une requête SQL.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "executer_requete_sql",
            "description": "Exécute une requête SQL SELECT sur la base SQLite et retourne les résultats.",
            "parameters": {
                "type": "object",
                "properties": {
                    "requete_sql": {
                        "type": "string",
                        "description": "La requête SQL SELECT valide pour SQLite.",
                    }
                },
                "required": ["requete_sql"],
            },
        },
    },
]

FONCTIONS_PYTHON = {
    "obtenir_schema_bdd": obtenir_schema_bdd,
    "executer_requete_sql": executer_requete_sql,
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


# 5. Boucle autonome de l'Agent (ReAct)
def lancer_agent(question: str, max_etapes: int = 5) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "Tu es un Data Analyst autonome. Pour répondre aux questions sur les données, "
                "commence par inspecter le schéma de la base avec 'obtenir_schema_bdd', puis exécute "
                "une requête SQL précise avec 'executer_requete_sql'. "
                "Ne devine jamais les chiffres : base-toi uniquement sur les résultats SQL."
            ),
        },
        {"role": "user", "content": question},
    ]

    for etape in range(1, max_etapes + 1):
        reponse = appeler_llm(messages)
        message_assistant = reponse.choices[0].message

        # Enregistrement complet de la réponse du modèle (préserve extra_content / thought_signature)
        entree_assistant = message_assistant.model_dump(exclude_none=True)
        if entree_assistant.get("tool_calls") and not entree_assistant.get("content"):
            entree_assistant.pop("content", None)
        messages.append(entree_assistant)
        
        # Si aucun outil n'est demandé, l'agent a terminé sa réflexion
        if not message_assistant.tool_calls:
            return message_assistant.content

        # Exécution de chaque outil demandé par le modèle
        for tool_call in message_assistant.tool_calls:
            nom_outil = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments or "{}")
            print(f"  [Étape {etape} - Action] Appel de '{nom_outil}' avec {arguments}")

            fonction = FONCTIONS_PYTHON.get(nom_outil)
            resultat = fonction(**arguments) if fonction else f"Outil inconnu : {nom_outil}"
            print(f"  [Étape {etape} - Observation] {resultat}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(resultat),
                }
            )

    return "Nombre maximum d'étapes atteint sans réponse finale."


if __name__ == "__main__":
    initialiser_bdd()
    print("Base 'pipelines_data.db' prête. Pose tes questions analytiques (tape 'quit' pour quitter) :")

    while True:
        q = input("\nTa question > ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            break
        if q:
            print("\nRéponse finale :\n" + lancer_agent(q))