import os
import chromadb
from openai import OpenAI

# 1. Initialisation de la base vectorielle locale (persistante sur disque)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="runbooks_data")

# 2. Documents sources (simule des extraits de documentation interne)
documents = [
    "Procédure Kafka : En cas d'erreur TimeoutException sur le topic 'transactions_live', vérifier d'abord l'état des brokers Zookeeper/KRaft puis augmenter le paramètre session.timeout.ms à 30000.",
    "Procédure Spark : Le job batch nocturne de nettoyage des archives s'exécute à 02h00. Une lenteur inférieure à 20 minutes est normale lors des pics de volume en fin de mois.",
    "Architecture RAG : Le RAG combine une recherche sémantique dans une base vectorielle (comme ChromaDB ou Qdrant) et la génération de texte par un LLM pour éliminer les hallucinations sur des données privées.",
]

metadatas = [
    {"source": "runbook_kafka.pdf", "page": 4},
    {"source": "runbook_spark.pdf", "page": 12},
    {"source": "guide_ia.pdf", "page": 1},
]

ids = ["doc_1", "doc_2", "doc_3"]

# Upsert : insère ou met à jour sans erreur si tu relances le script plusieurs fois
collection.upsert(documents=documents, metadatas=metadatas, ids=ids)

# 3. Initialisation du client LLM (Gemini ou Ollama)
client_llm = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.environ.get("GEMINI_API_KEY"),
)

def poser_question_rag(question: str) -> str:
    # A. Recherche des 2 passages les plus pertinents
    resultats = collection.query(
        query_texts=[question],
        n_results=2,
    )

    passages = resultats["documents"][0]
    sources = resultats["metadatas"][0]

    # B. Construction du contexte enrichi avec les métadonnées
    contexte_formate = ""
    for texte, meta in zip(passages, sources):
        contexte_formate += f"Source : {meta['source']}, Page {meta['page']} : {texte}\n"

    # C. Génération ancrée uniquement sur le contexte retrouvé
    reponse = client_llm.chat.completions.create(
        model="gemini-2.5-flash",
        messages=[
            {
                "role": "system",
                "content": (
                    "Tu es un assistant technique. Réponds UNIQUEMENT à partir du contexte fourni ci-dessous. "
                    "Cite obligatoirement le nom du fichier source et la page à la fin de ta réponse. "
                    "Si la réponse n'est pas dans le contexte, dis : 'Information absente de la base documentaire.'"
                ),
            },
            {
                "role": "user",
                "content": f"Contexte :\n{contexte_formate}\nQuestion : {question}",
            },
        ],
        temperature=0,
    )
    return reponse.choices[0].message.content

if __name__ == "__main__":
    print("--- Test 1 : Question couverte par les documents ---")
    print(poser_question_rag("Que faire si le topic transactions_live renvoie un TimeoutException ?"))

    print("\n--- Test 2 : Test anti-hallucination (hors sujet) ---")
    print(poser_question_rag("Quelle est la configuration réseau du cluster Hadoop ?"))