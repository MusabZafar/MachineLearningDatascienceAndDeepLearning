# LangChain components

Create a Python 3.13 environment and install `requirements.txt`. Copy `.env.example` to `.env` and fill only the provider keys and active model IDs used by the selected lesson. Do not commit credentials. Tracing is disabled by default; enabling it sends prompts and responses to LangSmith and requires a tracking key.

Run notebooks from their own directories. Provider examples need network access and may incur costs. Google chat and embedding model IDs are separate settings. `ollama/Simpleapp.ipynb` is historically named but uses OpenAI for RAG. Model availability is provider-dependent; verify the ID in your account before running.

For the local Streamlit app, start Ollama, pull the configured OLLAMA_MODEL, then run `streamlit run Langchain/ollama/app.py`. Local inference does not require Google, OpenAI or LangSmith credentials.

Embedding lessons may download Hugging Face weights. PDF loaders need pypdf or PyMuPDF as declared. Website examples depend on public page structure and access; inspect loaded text before treating retrieval output as valid evidence.
