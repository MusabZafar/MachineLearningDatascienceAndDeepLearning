import ast
import importlib.util
import json
from pathlib import Path
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]

def test_actual_notebook_history_wrapper_keeps_current_message():
    notebook = json.loads((ROOT / 'chatbot/chatbot.ipynb').read_text(encoding='utf-8'))
    wrappers = []
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if '# 2. Wrap your existing chain' in source:
            tree = ast.parse(source)
            wrappers = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'with_message_history' for t in n.targets)]
    assert len(wrappers) == 1
    histories = {}
    observed = []
    def get_history(session_id):
        return histories.setdefault(session_id, InMemoryChatMessageHistory())
    def fake(inp):
        observed.append(inp['messages'])
        return AIMessage(content='reply')
    scope = dict(chain=RunnableLambda(fake), get_session_history=get_history, RunnableWithMessageHistory=RunnableWithMessageHistory)
    exec(compile(ast.Module(body=wrappers, type_ignores=[]), '<notebook wrapper>', 'exec'), scope)
    wrapper = scope['with_message_history']
    for message in ['My name is Test', 'What is my name?']:
        wrapper.invoke({'messages':[HumanMessage(content=message)], 'language':'English'}, config={'configurable':{'session_id':'a'}})
    assert observed[0][-1].content == 'My name is Test'
    assert observed[1][-1].content == 'What is my name?'
    assert observed[1][0].content == 'My name is Test'
    wrapper.invoke({'messages':[HumanMessage(content='New session')]}, config={'configurable':{'session_id':'b'}})
    assert len(observed[2]) == 1

def test_server_routes_with_fake_model():
    spec = importlib.util.spec_from_file_location('translation_server', ROOT / 'langchain/serve.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seen = []
    def fake(prompt):
        seen.append(prompt.to_messages())
        return AIMessage(content='Bonjour')
    with TestClient(module.create_app(RunnableLambda(fake))) as client:
        response = client.post('/chain/invoke', json={'input':{'language':'French','text':'Hello'}})
        assert response.status_code == 200, response.text
        assert response.json()['output'] == 'Bonjour'
        assert 'French' in seen[0][0].content
        assert seen[0][-1].content == 'Hello'
