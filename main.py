import os
import sys

# Add the workspace root to sys.path
workspace_root = os.path.dirname(os.path.abspath(__file__))
if workspace_root not in sys.path:
    sys.path.append(workspace_root)

from src.agent import SmartRouterAgent

def print_banner():
    print("=" * 70)
    print("       [SMART ROUTER AGENTIC RAG SYSTEM - 100% LOCAL & FREE]       ")
    print("=" * 70)
    print("  This agent dynamically analyzes your queries and routes them to:")
    print("  1. Direct Response   (for chit-chat, greetings, simple math)")
    print("  2. Local Docs RAG     (queries matching local files in 'data/')")
    print("     -> Grounding Check: If details are missing, it auto-searches the web!")
    print("  3. Web Search RAG    (real-time queries & current events)")
    print("-" * 70)
    print("  Special Commands:")
    print("    * 'rebuild' : Re-indexes any files currently in the 'data/' folder.")
    print("    * 'exit'    : Closes the application.")
    print("=" * 70)

def main():
    print("[System Info] Initializing local RAG components and models...")
    try:
        agent = SmartRouterAgent()
    except Exception as e:
        print(f"\n[System Error] Initialization failed: {e}")
        print("Please verify that:")
        print("  1. Ollama is running in the background ('ollama serve').")
        print("  2. Both 'llama3' and 'nomic-embed-text' are pulled.")
        sys.exit(1)

    # Check if a query was passed as command line arguments
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print(f"\nQuery -> {query}")
        print("\n[Agent] Routing and answering...")
        try:
            result = agent.run(query)
            print("\n" + "-" * 40)
            print("=== AGENT DECISION PATH ===")
            for idx, step in enumerate(result["path_taken"], 1):
                print(f"   {idx}. {step}")
            print("-" * 40)
            print("\n=== ANSWER ===")
            print(result["generation"])
            print("=" * 70)
        except Exception as e:
            print(f"\n[Agent Error] Failed to process query: {e}")
        return

    print_banner()

    while True:
        try:
            query = input("\nQuery -> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting. Goodbye!")
            break

        if not query:
            continue

        if query.lower() in ["exit", "quit"]:
            print("Exiting. Goodbye!")
            break

        if query.lower() == "rebuild":
            print("\n[System Info] Re-indexing documents in 'data/' folder...")
            agent.retriever.rebuild_db()
            continue

        print("\n[Agent] Routing and answering...")
        try:
            result = agent.run(query)
            
            # Print execution path details
            print("\n" + "-" * 40)
            print("=== AGENT DECISION PATH ===")
            for idx, step in enumerate(result["path_taken"], 1):
                print(f"   {idx}. {step}")
            print("-" * 40)
            
            # Print answer
            print("\n=== ANSWER ===")
            print(result["generation"])
            print("=" * 70)
        except Exception as e:
            print(f"\n[Agent Error] Failed to process query: {e}")

if __name__ == "__main__":
    main()
