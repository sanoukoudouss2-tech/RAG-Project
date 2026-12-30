# Assistant RAG — analyse d'un appel d'offres (02/F/2023)

Version autonome de l'assistant RAG du TP3, déployée sur **Streamlit Cloud**.
Elle reproduit la même logique que la version Docker locale (index E5, recherche
dense / plein texte / hybride, prompt et génération), sans PostgreSQL ni Ollama :
les passages et leurs vecteurs sont pré-calculés dans `data/chunks.json`, et le
modèle de langage est appelé via son endpoint compatible OpenAI (Gemini par défaut).

## Contenu

| Fichier | Rôle |
|---|---|
| `app.py` | Interface Streamlit (question/réponse, sources, évaluation) |
| `rag_core.py` | Cœur RAG : index, encodeur E5 ONNX, recherche, génération, évaluation |
| `data/chunks.json` | 52 passages + vecteurs 384 dimensions (export de l'index local) |
| `data/questions.jsonl` | 15 questions de test avec sources de référence |
| `requirements.txt` | Dépendances Python (installées par Streamlit Cloud) |

## Déployer sur Streamlit Cloud

1. **Pousser ce dossier sur GitHub** (dépôt public ou privé) :
   ```bash
   git init
   git add .
   git commit -m "Assistant RAG appel d'offres — Streamlit Cloud"
   git remote add origin https://github.com/sanoukoudouss2-tech/RAG-Project.git
   git push -u origin main
   ```
2. Aller sur **https://share.streamlit.io**, se connecter avec GitHub.
3. **Create app** → dépôt `sanoukoudouss2-tech/RAG-Project`, branche `main`,
   fichier principal `app.py`. Dans **Advanced settings**, choisir **Python 3.12**.
4. Toujours dans **Advanced settings** (ou plus tard dans **Settings → Secrets**), ajouter la clé Gemini (obligatoire) :
   ```toml
   GEMINI_API_KEY = "AIza..."        # https://aistudio.google.com/apikey
   # LLM_MODEL = "gemini-3.8-flash"  # optionnel
   ```
5. **Deploy**. Le premier démarrage télécharge le modèle d'embedding E5
   (~120 Mo) depuis Hugging Face, puis l'app est utilisable.

## Test local (optionnel)

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows (ou source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Copier `.streamlit/secrets.example.toml` vers `.streamlit/secrets.toml` et y
mettre votre `GEMINI_API_KEY` pour tester la génération en local.

## Remarques

- La recherche dense encode chaque question avec le modèle E5 ONNX sur CPU
  (~0,2 s). La recherche plein texte est une implémentation Python de secours :
  ses scores ne sont pas strictement identiques à ceux de PostgreSQL
  `ts_rank_cd` de la version Docker, mais la méthode hybride reste performante.
- Sans clé API, l'interface répond quand même pour la recherche et l'évaluation ;
  seule la génération de la réponse finale nécessite `GEMINI_API_KEY`.
