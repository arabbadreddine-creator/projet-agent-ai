import os
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from openai import InternalServerError, OpenAI, RateLimitError
from pypdf import PdfReader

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

# 2. Embedding multilingue (français/anglais) + Nouvelle collection ChromaDB
embedding_multilingue = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"
)

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="mes_documents_v2",
    embedding_function=embedding_multilingue,
)


def decouper_texte(texte: str, taille_chunk: int = 800, overlap: int = 150) -> list[str]:
    chunks = []
    debut = 0
    while debut < len(texte):
        fin = debut + taille_chunk
        morceau = texte[debut:fin].strip()
        if morceau:
            chunks.append(morceau)
        debut += taille_chunk - overlap
    return chunks


def indexer_dossier_pdf(dossier: str = "./docs") -> None:
    fichiers_pdf = list(Path(dossier).glob("*.pdf"))
    if not fichiers_pdf:
        print(f"Aucun fichier PDF trouvé dans '{dossier}'.")
        return

    documents, metadatas, ids = [], [], []

    for chemin_pdf in fichiers_pdf:
        lecteur = PdfReader(chemin_pdf)
        print(f"Indexation de '{chemin_pdf.name}' ({len(lecteur.pages)} pages)...")

        for num_page, page in enumerate(lecteur.pages, start=1):
            texte_page = page.extract_text() or ""
            chunks = decouper_texte(texte_page)

            for idx, chunk in enumerate(chunks):
                # Ajout du nom du document dans le texte vectorisé pour améliorer le retrieval
                chunk_enrichi = f"Document : {chemin_pdf.name} (Page {num_page})\n{chunk}"
                documents.append(chunk_enrichi)
                metadatas.append({"source": chemin_pdf.name, "page": num_page})
                ids.append(f"{chemin_pdf.stem}_p{num_page}_c{idx}")

    if documents:
        # Insertion par lots de 200 chunks pour éviter toute limite de taille de batch
        for i in range(0, len(documents), 200):
            collection.upsert(
                documents=documents[i : i + 200],
                metadatas=metadatas[i : i + 200],
                ids=ids[i : i + 200],
            )
        print(f"Indexation terminée : {len(documents)} chunks enregistrés.\n")


def interroger_rag(question: str) -> str:
    # Élargissement à 6 passages pour couvrir à la fois les fiches et le cours
    resultats = collection.query(query_texts=[question], n_results=6)
    passages = resultats["documents"][0]
    sources = resultats["metadatas"][0]

    contexte = "\n---\n".join(
        f"[{meta['source']}, Page {meta['page']}] :\n{texte}"
        for texte, meta in zip(passages, sources)
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Tu es un assistant technique précis. Réponds uniquement à partir du contexte fourni. "
                "Cite systématiquement le fichier et le numéro de page utilisés. "
                "Si l'information ne figure pas dans le contexte, indique-le clairement."
            ),
        },
        {
            "role": "user",
            "content": f"Contexte extrait des PDF :\n{contexte}\n\nQuestion : {question}",
        },
    ]

    try:
        reponse = client_gemini.chat.completions.create(
            model="gemini-2.5-flash",
            messages=messages,
            temperature=0,
        )
        return reponse.choices[0].message.content
    except (InternalServerError, RateLimitError):
        print("[Fallback] Bascule vers Ollama local...")
        reponse = client_ollama.chat.completions.create(
            model="llama3.2",
            messages=messages,
            temperature=0,
        )
        return reponse.choices[0].message.content


if __name__ == "__main__":
    indexer_dossier_pdf("./docs")

    print("Pose tes questions sur tes PDF (tape 'quit' pour quitter) :")
    while True:
        q = input("\nTa question > ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            break
        if q:
            print("\nRéponse :\n" + interroger_rag(q))