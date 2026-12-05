import json
import os
from typing import Literal, Optional
from openai import OpenAI
from pydantic import BaseModel, Field

# 1. Définition du schéma de sortie attendu (contrat de données)
class RapportIncident(BaseModel):
    service_affecte: str = Field(description="Nom du composant technique concerné (ex: Kafka, Spark, API, Base de données)")
    severite: Literal["faible", "moyenne", "critique"] = Field(description="Niveau d'urgence de l'incident")
    resume_technique: str = Field(description="Synthèse factuelle du problème en une phrase")
    code_erreur: Optional[str] = Field(default=None, description="Code d'erreur explicite s'il est mentionné, sinon null")
    impact_production: bool = Field(description="True si le service en production est interrompu ou fortement ralenti")

# 2. Initialisation des clients (Cloud Gemini et Local Ollama)
client_gemini = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.environ.get("GEMINI_API_KEY"),
)

client_ollama = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

def extraire_donnees(texte_brut: str, client: OpenAI, modele: str) -> RapportIncident:
    completion = client.beta.chat.completions.parse(
        model=modele,
        messages=[
            {
                "role": "system",
                "content": (
                    "Tu es un analyseur de logs Data Engineering. "
                    "Extrais uniquement les faits présents dans le texte fourni sans inventer d'informations."
                ),
            },
            {"role": "user", "content": texte_brut},
        ],
        response_format=RapportIncident,
        temperature=0,  # Déterminisme maximal pour l'extraction de données
    )
    return completion.choices[0].message.parsed

if __name__ == "__main__":
    tickets_bruts = [
        "Urgent : le consumer Apache Kafka sur le topic 'transactions_live' est bloqué depuis 14h05 avec une erreur TimeoutException. Les dashboards temps réel ne se mettent plus à jour en prod.",
        "Note interne : légère lenteur observée ce matin sur le job batch nocturne Spark de nettoyage des archives, rien de bloquant pour les utilisateurs.",
    ]

    resultats = []
    for ticket in tickets_bruts:
        donnee_structuree = extraire_donnees(ticket, client_gemini, "gemini-2.5-flash")
        print(f"Service : {donnee_structuree.service_affecte} | Sévérité : {donnee_structuree.severite}")
        resultats.append(donnee_structuree.model_dump())

    # Sauvegarde en JSON propre prêt pour un pipeline Data
    with open("incidents_propres.json", "w", encoding="utf-8") as f:
        json.dump(resultats, f, ensure_ascii=False, indent=2)

    print("\nFichier 'incidents_propres.json' généré avec succès.")