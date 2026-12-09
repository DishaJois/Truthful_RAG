import hashlib, os, sqlite3
import ollama

MODEL = os.environ.get('TRUTHFULRAG_MODEL', 'llama3.2:3b')
# TRUTHFULRAG_LLM_CACHE lets a run start from an empty (cold) cache file.
CACHE_PATH = os.environ.get('TRUTHFULRAG_LLM_CACHE', 'results/llm_cache.sqlite')
os.makedirs(os.path.dirname(CACHE_PATH) or '.', exist_ok=True)
_db = sqlite3.connect(CACHE_PATH, check_same_thread=False)
_db.execute('CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)')
# A call that hangs (e.g. the Ollama server stopped) raises after this many seconds.
_client = ollama.Client(timeout=float(os.environ.get('TRUTHFULRAG_LLM_TIMEOUT', 900)))

def chat(prompt, system=None, temperature=0.0):
    key = hashlib.sha256(f'{MODEL}|{system}|{temperature}|{prompt}'.encode()).hexdigest()
    row = _db.execute('SELECT v FROM cache WHERE k=?', (key,)).fetchone()
    if row:
        return row[0]
    messages = []
    if system:
        messages.append({'role': 'system', 'content': system})
    messages.append({'role': 'user', 'content': prompt})
    out = _client.chat(model=MODEL, messages=messages, options={'temperature': temperature})['message']['content']
    _db.execute('INSERT OR REPLACE INTO cache VALUES (?,?)', (key, out))
    _db.commit()
    return out
