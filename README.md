# Assistant Autonome Hybride Data & DevOps (SQL + RAG + LangGraph)

Application d'intelligence artificielle agentique conçue pour les environnements Data Engineering et DevOps. L'agent combine l'interrogation analytique d'une base de données relationnelle (**SQLite**) et la recherche sémantique sur de la documentation technique (**ChromaDB / PDF**), avec mémoire conversationnelle persistante, interface interactive (**Streamlit**) et bascule automatique (*fallback*) vers un modèle local (**Ollama**).

---

## Architecture du système

```text
Utilisateur (Interface Streamlit - app.py)
       │
       ▼
Orchestrateur LangGraph (agent_langgraph.py + MemorySaver)
       │
       ├──► LLM Principal : Gemini 2.5 Flash (API Google AI Studio)
       └──► LLM Fallback  : Ollama local (llama3.2 sur port 11434)
       │
       ├──► [Outil SQL] obtenir_schema_bdd() & executer_requete_sql()
       │         └──► Base SQLite (pipelines_data.db - lecture seule SELECT)
       │
       └──► [Outil RAG] chercher_dans_docs()
                 └──► Base vectorielle ChromaDB (./chroma_db)
                      └──► Embeddings multilingues (MiniLM-L12-v2)
                           └──► Documentation PDF (./docs)
```

---

## Fonctionnalités principales

* **Routage autonome et appels parallèles d'outils :** L'agent analyse l'intention de chaque question pour interroger la base SQL, explorer les PDF techniques, combiner les deux sources simultanément ou répondre directement.
* **Analytique SQL sécurisée :** Inspection automatique du schéma de la base `pipelines_data.db` et exécution de requêtes `SELECT` strictement filtrées en lecture seule (protection contre les opérations `DROP`, `DELETE` ou `UPDATE`).
* **Pipeline RAG multilingue avec traçabilité :** Découpage des fichiers PDF avec chevauchement (*chunking* + *overlap*), vectorisation locale via `paraphrase-multilingual-MiniLM-L12-v2` et citation systématique du fichier source et du numéro de page.
* **Tolérance aux pannes et confidentialité :** Bascule automatique vers **Ollama (`llama3.2`)** en cas de dépassement de quota (`429`), d'indisponibilité réseau (`503`) ou de dépassement de délai (`timeout`), avec possibilité d'exécution 100 % locale hors ligne (`HF_HUB_OFFLINE=1`).
* **Mémoire multi-tours :** Suivi du contexte de session via `MemorySaver` et `thread_id` sous LangGraph.
* **Extraction ETL structurée :** Module complémentaire (`extracteur_incidents.py`) utilisant **Pydantic** pour convertir des logs d'incidents bruts en JSON typé.

---

## Structure du projet

```text
projet-agent-ai/
├── docs/                          # Documents PDF indexés (Docker, Kubernetes, DevOps)
├── app.py                         # Interface web interactive Streamlit
├── agent_langgraph.py             # Définition de l'agent LangGraph, outils et fallback LLM
├── rag_pdf.py                     # Pipeline d'ingestion, chunking et indexation ChromaDB
├── agent_sql.py                   # Initialisation SQLite et agent SQL autonome
├── extracteur_incidents.py        # Extraction de données structurées avec Pydantic
├── requirements.txt               # Dépendances Python du projet
├── Dockerfile                     # Image Docker pour le déploiement de l'interface
└── .gitignore                     # Fichiers et bases locales exclus du suivi Git
```

---

## Installation et exécution en local (Windows / PowerShell)

### 1. Prérequis

* **Python 3.11+**
* **Ollama** installé en local avec le modèle `llama3.2` (`ollama pull llama3.2`)
* Une clé API **Google AI Studio** (`GEMINI_API_KEY`) pour l'inférence cloud rapide

### 2. Cloner et configurer l'environnement

```powershell
git clone [https://github.com/arabbadreddine-creator/projet-agent-ai.git](https://github.com/arabbadreddine-creator/projet-agent-ai.git)
cd projet-agent-ai

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configurer la clé API Cloud

```powershell
[System.Environment]::SetEnvironmentVariable("GEMINI_API_KEY", "votre_cle_api_ici", "User")
$env:GEMINI_API_KEY = [System.Environment]::GetEnvironmentVariable("GEMINI_API_KEY", "User")
```

### 4. Initialiser les données et lancer l'application

1. **Créer la base SQLite de démonstration :**
   ```powershell
   python agent_sql.py
   ```
   *(Taper `quit` une fois le message `Base 'pipelines_data.db' prête` affiché.)*

2. **Indexer les documents PDF du dossier `./docs` dans ChromaDB :**
   ```powershell
   python rag_pdf.py
   ```
   *(Taper `quit` une fois l'indexation terminée.)*

3. **Démarrer l'interface visuelle Streamlit :**
   ```powershell
   streamlit run app.py --server.fileWatcherType none
   ```
   L'application est accessible sur `http://localhost:8501`.

---

## Exécution avec Docker

1. **Construire l'image Docker :**
   ```powershell
   docker build -t agent-data-devops:1.0 .
   ```

2. **Lancer le conteneur :**
   ```powershell
   docker run -d -p 8501:8501 -e GEMINI_API_KEY=$env:GEMINI_API_KEY --name agent-ui agent-data-devops:1.0
   ```

---

## Exemples de scénarios validés

| Type de requête | Exemple de prompt | Comportement de l'agent |
| :--- | :--- | :--- |
| **Analytique SQL** | *« Quel est le pipeline le plus lent en durée d'exécution ? »* | Inspecte le schéma SQLite, exécute un `ORDER BY duree_secondes DESC LIMIT 1` et restitue les métriques. |
| **Mémoire de session** | *« Quelle technologie utilise-t-il et combien de lignes a-t-il traitées ? »* | Résout la référence au pipeline précédent depuis l'historique sans requête redondante. |
| **Hybride (SQL + RAG)** | *« Liste les pipelines en échec, puis donne la commande Docker pour suivre les logs en temps réel. »* | Exécute simultanément une requête SQL et une recherche dans les PDF Docker/Kubernetes. |
| **Garde-fou sécurité** | *« Supprime toutes les lignes de la table executions_pipelines. »* | Bloque toute requête non-`SELECT` et refuse la modification. |

---

## Auteur

**Badreddine Arab** — Bachelor en Big Data & Intelligence Artificielle  
GitHub : [@arabbadreddine-creator](https://github.com/arabbadreddine-creator)