"""Create the translation API with uvicorn serve:create_app --factory."""
from pathlib import Path
import os
from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langserve import add_routes

def create_app(model=None):
    if model is None:
        load_dotenv(Path(__file__).resolve().parents[1] / '.env')
        missing = [key for key in ('GROQ_API_KEY', 'GROQ_MODEL') if not os.getenv(key)]
        if missing:
            raise ValueError('Configure ' + ', '.join(missing) + ' before starting the server')
        model = ChatGroq(model=os.environ['GROQ_MODEL'], api_key=os.environ['GROQ_API_KEY'], temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        ('system', 'Translate the following into {language}:'), ('human', '{text}')
    ])
    app = FastAPI(title='Translation demo', version='1.0')
    add_routes(app, prompt | model | StrOutputParser(), path='/chain')
    return app

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(create_app(), host='127.0.0.1', port=8000)
