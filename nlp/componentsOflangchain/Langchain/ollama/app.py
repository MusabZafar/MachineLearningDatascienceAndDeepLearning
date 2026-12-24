"""Streamlit UI for a locally running Ollama server."""
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import streamlit as st

load_dotenv(Path(__file__).resolve().parents[2] / '.env')
if os.getenv('LANGCHAIN_TRACING_V2', 'false').lower() == 'true' and not os.getenv('LANGCHAIN_API_KEY'):
    st.error('Configure LANGCHAIN_API_KEY or disable tracing.')
    st.stop()
st.title('Chat with a local Ollama model')
model_name = os.getenv('OLLAMA_MODEL') or 'gemma:2b'
question = st.text_input('What would you like to ask?')
if question:
    chain = ChatPromptTemplate.from_messages([
        ('system', 'Answer the question clearly.'), ('human', '{question}')
    ]) | ChatOllama(model=model_name, base_url=os.getenv('OLLAMA_BASE_URL') or 'http://localhost:11434') | StrOutputParser()
    try:
        st.write(chain.invoke({'question': question}))
    except Exception:
        st.error('Could not reach the configured model. Start Ollama and pull the model shown in your configuration.')
