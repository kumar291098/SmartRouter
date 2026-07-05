from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import llm

class QueryRouter:
    def __init__(self):
        # System prompt designed to force llama3 to output exactly the classification word.
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert query router for an Agentic RAG system.
Your job is to analyze the user's query and classify it into one of three destinations:

1. 'direct_response':
   - For greetings, general conversation, introductions, jokes, chit-chat, or basic math.
   - Examples: "Hi", "Who are you?", "Tell me a joke", "What is 2 + 2?".

2. 'local_docs':
   - For questions about specialized domain knowledge, internal projects, company documents, or specific technical files.
   - Examples: "Project Phoenix", "company policy", "onboarding manual", "internal specs", "HR benefits".
   - Use this if the query relates to specific documents the user might have loaded locally.

3. 'web_search':
   - For general knowledge questions, live news, real-time facts, or queries about recent/current events.
   - Examples: "What was the weather in NY yesterday?", "Who won the match last night?", "Latest news on AI", "Who is the current prime minister of India?".

Analyze the query and respond with EXACTLY one of these words: 'direct_response', 'local_docs', or 'web_search'.
Do NOT include any introduction, explanations, punctuation, or extra characters. Just output the classification word.

Query to classify: {query}
Destination:"""),
        ])
        self.chain = self.prompt | llm | StrOutputParser()

    def route(self, query: str) -> str:
        """Routes the query to 'direct_response', 'local_docs', or 'web_search'."""
        raw_decision = self.chain.invoke({"query": query}).strip().lower()
        
        # Clean response from any markdown wrappers, quotes, or trailing periods
        decision = raw_decision.replace("'", "").replace('"', "").replace(".", "").strip()
        
        # Exact or substring match validation
        if "local_docs" in decision:
            return "local_docs"
        elif "web_search" in decision:
            return "web_search"
        elif "direct_response" in decision:
            return "direct_response"
        else:
            # Fallback if the local model returns an unexpected description
            print(f"[Router Info] Ambiguous routing decision: '{raw_decision}'. Defaulting to 'local_docs'.")
            return "local_docs"
