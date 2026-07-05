# Smart Router Agentic RAG

A 100% local, private, and free Agentic RAG system that uses an LLM (Ollama / Llama-3) to route queries and self-correct if local files do not contain the answer, falling back to a web search.

## Features
- **Smart Query Routing**: The local LLM evaluates queries and automatically routes them to either Direct Response, Local Document search, or Web Search.
- **Grounding Evaluation & Self-Correction**: If the query goes to local documents, a strict grading step evaluates whether the retrieved content contains the answer. If the context is graded as insufficient, it automatically triggers a web search fallback.
- **100% Free and Private**: No external SaaS API keys (like OpenAI or Tavily) are used. It runs completely locally using Ollama and scrapes DuckDuckGo.

## Prerequisites
1. **Ollama**: Download and install from [ollama.com](https://ollama.com).
2. **Pull Local Models**:
   ```bash
   ollama pull llama3
   ollama pull nomic-embed-text
   ```
3. Make sure the Ollama application is running.

## Installation & Setup

1. Create a Python virtual environment and activate it:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   source .venv/bin/activate  # macOS/Linux
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Place your own custom `.txt` files in the `data/` folder (the system creates sample files if the folder is empty).

## Running the Application

Start the interactive CLI:
```bash
python main.py
```

### Commands in CLI:
- **`rebuild`**: Re-index the files in the `data/` folder if you add or modify documents.
- **`exit`** or **`quit`**: Exit the program.
