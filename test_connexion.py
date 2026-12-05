import os
from openai import OpenAI

# 1. Client local (Ollama)
client_ollama = OpenAI(
    base_url="http://host.docker.internal:11434/v1",
    api_key="ollama",
)

# 2. Client Cloud (Google AI Studio / Gemini)
client_gemini = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.environ.get("GEMINI_API_KEY"),
)

def tester_modele(client, nom_modele, fournisseur):
    try:
        reponse = client.chat.completions.create(
            model=nom_modele,
            messages=[
                {"role": "system", "content": "Réponds en une phrase courte en français."},
                {"role": "user", "content": "Donne un avantage d'Apache Spark en Big Data."},
            ],
            temperature=0.2,
        )
        print(f"[{fournisseur} - OK] {reponse.choices[0].message.content}\n")
    except Exception as e:
        print(f"[{fournisseur} - ERREUR] {e}\n")

if __name__ == "__main__":
    tester_modele(client_ollama, "llama3.2", "OLLAMA")
    tester_modele(client_gemini, "gemini-2.5-flash", "GEMINI")