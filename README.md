# Smart Router: Local Self-Corrective Agentic RAG System

A 100% local, private, and free **Agentic Retrieval-Augmented Generation (RAG)** system that uses a local LLM to dynamically route user queries and self-correct if local documents do not contain the answer, falling back to a real-time web search.

Built using **LangGraph**, **LangChain**, and **Ollama**, this project demonstrates how to move beyond basic, linear RAG pipelines toward **Corrective RAG (CRAG)** systems that evaluate their own performance and use tools when necessary.

---

## 📖 Table of Contents
1. [The Problem with Naive RAG](#-the-problem-with-naive-rag)
2. [Key Features](#-key-features)
3. [Architecture & Workflow](#-architecture--workflow)
4. [Tech Stack](#%EF%B8%8F-tech-stack)
5. [Project Structure](#-project-structure)
6. [Prerequisites & Installation](#-prerequisites--installation)
7. [Running the Application](#-running-the-application)
8. [Example Execution Paths](#-example-execution-paths)

---

## ⚠️ The Problem with Naive RAG
Traditional (naive) RAG applications follow a rigid, linear pipeline:
$$\text{Query} \rightarrow \text{Semantic Search on Vector DB} \rightarrow \text{Generate Answer with LLM}$$

This setup has two critical points of failure:
1. **Irrelevant Retrieval**: If your local database doesn't contain the answer, the system retrieves irrelevant text, forcing the LLM to hallucinate or generate a useless response.
2. **Inflexibility**: A greeting (like "Hi") or a general query (like "Who won the match last night?") is needlessly routed through a vector store, wasting compute and producing poor answers.

**Smart Router** solves this by adding an **Agentic Router** and a **Grounding Grader** state machine.

---

## ✨ Key Features
- **Smart Query Routing**: The local LLM evaluates the incoming query and automatically routes it to either `Direct Response` (for chit-chat/math), `Local Document RAG` (for internal database queries), or `Web Search` (for current events/general knowledge).
- **Active Grounding Check (Self-Correction)**: If a query is routed to local documents, a strict grading step evaluates whether the retrieved text chunks contain the facts needed to answer. If graded as insufficient, it automatically triggers a web search fallback.
- **100% Local & Private**: No external SaaS API keys (like OpenAI, Tavily, or Pinecone) are used. The embedding generation, vector similarity search, and LLM reasoning run completely offline on your own machine.
- **Visual Decision Paths**: The interactive CLI prints the exact sequence of thoughts and actions the agent took (e.g., `Route classified -> local_docs` $\rightarrow$ `Grounding check: NO` $\rightarrow$ `Queried DuckDuckGo Search` $\rightarrow$ `Generated answer using web search`).

---

## 🏗️ Architecture & Workflow

The system is built as a state machine using a compiled **LangGraph** workflow:

```mermaid
graph TD
    User([User Input Query]) --> RouterNode[1. Query Router Node]
    
    %% Routing Decision
    RouterNode -->|_route_after_router| RouteDecide{Route Decision?}
    RouteDecide -->|direct_response| DirectNode[Direct Response Node]
    RouteDecide -->|web_search| WebNode[Web Search Node]
    RouteDecide -->|local_docs| RetrieveNode[2. Retrieve Node]
    
    %% Local Docs Path
    RetrieveNode --> GraderNode[3. Grounding Grader Node]
    GraderNode -->|_route_after_grading| GradeDecide{Has Grounding?}
    GradeDecide -->|yes| GenDocsNode[Generate from Docs Node]
    GradeDecide -->|no| WebNode
    
    %% Generation & End
    WebNode --> GenWebNode[Generate from Web Node]
    
    DirectNode --> EndNode([End & Print Answer])
    GenDocsNode --> EndNode
    GenWebNode --> EndNode
    
    style RouterNode fill:#f9f,stroke:#333,stroke-width:2px
    style GraderNode fill:#ff9,stroke:#333,stroke-width:2px
    style WebNode fill:#9cf,stroke:#333,stroke-width:2px
```

### Deep Dive into the Nodes:
1. **Query Router (`router.py`)**: Classifies the query using a highly optimized, zero-temperature prompt. The LLM must output exactly `'direct_response'`, `'local_docs'`, or `'web_search'`.
2. **Local Retriever (`retriever.py`)**: Performs similarity search over a ChromaDB collection. Your custom documents inside the `data/` folder are split into semantic chunks and embedded using local vector embeddings.
3. **Grounding Grader (`evaluator.py`)**: A strict binary classifier evaluating if the retrieved chunks contain the specific facts to construct an answer. If yes, it continues to local generation. If no, it acts as a **self-corrective trigger** and redirects to web search.
4. **Web Search Fallback (`search.py`)**: Uses DuckDuckGo search to scrape real-time context.
5. **Generation Nodes**: Final LLM chains that synthesize structured prompts (containing either local doc context or web search context) into clear, conversational answers.

---

## 🛠️ Tech Stack
- **Language**: Python 3.10+
- **Agent Orchestrator**: LangGraph (StateGraph, conditional edges, node mapping)
- **Framework**: LangChain / LangChain Community
- **Local Inference Engine**: Ollama
  - **Reasoning LLM**: `llama3` (8B parameters)
  - **Embeddings**: `nomic-embed-text`
- **Vector Database**: ChromaDB (locally persisted)
- **Web Search**: DuckDuckGo Search API

---

## 📂 Project Structure
```text
SmartRouter/
├── data/                  # Store your raw local text (.txt) files here
│   ├── project_phoenix.txt
│   └── remote_work_policy.txt
├── chroma_db/             # Auto-generated SQLite/ChromaDB vector store
├── src/
│   ├── __init__.py
│   ├── agent.py          # Orchestrates nodes, edges, state dictionary, and LangGraph
│   ├── config.py         # Configures Ollama base URL, LLM, and embedding clients
│   ├── evaluator.py      # Binary grounding check chain (Yes/No evaluator)
│   ├── retriever.py      # ChromaDB document embedding, indexing, and retrieval
│   ├── router.py         # 3-way LLM query classifier
│   └── search.py         # DuckDuckGo fallback query runner
├── .gitignore             # Excludes virtual environments, cache, and db directories
├── requirements.txt       # Project dependencies
├── README.md              # Project documentation
└── main.py               # Entry CLI program to interact with the agent
```

---

## 💾 Prerequisites & Installation

### 1. Install Ollama
Download and install Ollama from [ollama.com](https://ollama.com).

### 2. Pull the Models
Open your terminal and pull the LLM and Embedding models:
```bash
ollama pull llama3
ollama pull nomic-embed-text
```
Ensure Ollama is running in the background (`ollama serve` or run the Ollama application).

### 3. Clone and Setup the Project
Navigate to your project directory and create a virtual environment:
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Running the Application

### 1. Indexing Your Data
Place your custom `.txt` files in the `data/` directory. By default, the system will auto-populate this directory with two sample files (`project_phoenix.txt` and `remote_work_policy.txt`) if it is empty.

### 2. Start the Interactive CLI
Run the main program:
```bash
python main.py
```

### 3. CLI Commands
- Type your question/query directly to get an answer.
- **`rebuild`**: Forces the system to re-index all files in the `data/` folder (useful if you add or modify `.txt` files).
- **`exit`** or **`quit`**: Exits the CLI.

---

## 🔍 Example Execution Paths

Here is what the **Agent Decision Path** outputs in the CLI depending on your query:

### Example 1: Chit-chat Query (Direct Response)
```text
Query -> Hi, who are you?
[Agent] Routing and answering...

----------------------------------------
=== AGENT DECISION PATH ===
   1. Route classified -> direct_response
   2. Generated direct response
----------------------------------------

=== ANSWER ===
Hello! I am a friendly AI assistant here to help you. How can I assist you today?
```

### Example 2: Local Doc Query (Grounded)
```text
Query -> What is the main objective of Project Phoenix?
[Agent] Routing and answering...

----------------------------------------
=== AGENT DECISION PATH ===
   1. Route classified -> local_docs
   2. Retrieved 3 chunks from local DB
   3. Grounding check: YES
   4. Generated answer using local docs
----------------------------------------

=== ANSWER ===
The main objective of Project Phoenix is to reduce commercial rocket emission rates by 80%.
```

### Example 3: Local Doc Query with Web Fallback (Self-Correction)
```text
Query -> Who is the current lead of Project Phoenix, and who won the soccer match last night?
[Agent] Routing and answering...

----------------------------------------
=== AGENT DECISION PATH ===
   1. Route classified -> local_docs
   2. Retrieved 3 chunks from local DB
   3. Grounding check: NO
   4. Queried DuckDuckGo Search
   5. Generated answer using web search
----------------------------------------

=== ANSWER ===
Project Phoenix is led by Dr. Elena Rostova, a senior propulsion scientist. Regarding the soccer match last night... [Generates web results summary]
```
