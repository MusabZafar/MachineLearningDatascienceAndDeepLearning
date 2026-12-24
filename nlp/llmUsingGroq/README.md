# Groq translation, chat and retrieval

Use Python 3.13 and install `requirements.txt` in a dedicated environment. Copy `.env.example` to `.env` and supply GROQ_API_KEY and an active GROQ_MODEL ID from your account. No key is required for offline tests. HF_TOKEN is optional for public embedding models. Provider calls may incur charges.

Run notebooks from their own folders. Package installation is handled by requirements, not notebook cells. The chatbot keeps separate session histories, retains the current user message and passes the requested language to the prompt. History is in memory only.

From `langchain/`, run `uvicorn serve:create_app --factory --host 127.0.0.1 --port 8000`, or run `python serve.py`. Visit `/docs`; `/chain/invoke` accepts `{"input": {"language": "French", "text": "Hello"}}`. The app factory validates configuration before creating a provider client. It supports a fake model for offline tests.

From this folder run `python -m pytest tests -q`. Live provider access, rate limits, embedding downloads and model quality must be checked separately. Do not expose this unauthenticated educational API on a public interface.
