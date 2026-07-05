import urllib.request
from langchain_ollama import ChatOllama, OllamaEmbeddings

# Configuration Constants
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "llama3"
EMBEDDINGS_MODEL = "nomic-embed-text"

def check_ollama_status() -> bool:
    """Helper to check if the local Ollama service is running."""
    try:
        urllib.request.urlopen(OLLAMA_BASE_URL, timeout=2)
        return True
    except Exception:
        return False

# Initialize clients
if not check_ollama_status():
    print(f"Warning: Could not connect to Ollama at {OLLAMA_BASE_URL}.")
    print("Please make sure Ollama is running ('ollama serve').")

# Instantiated clients for reuse across modules
llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0,  # Zero temperature for consistent routing and evaluation
    base_url=OLLAMA_BASE_URL
)

embeddings = OllamaEmbeddings(
    model=EMBEDDINGS_MODEL,
    base_url=OLLAMA_BASE_URL
)
