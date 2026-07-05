from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.config import llm
from src.router import QueryRouter
from src.retriever import LocalRetriever
from src.search import WebSearch
from src.evaluator import GroundingGrader

# Define the State of our Agent
class AgentState(TypedDict):
    query: str
    route_decision: str
    documents: str
    has_grounding: str
    search_results: str
    generation: str
    path_taken: List[str]

class SmartRouterAgent:
    def __init__(self):
        self.router = QueryRouter()
        self.retriever = LocalRetriever()
        self.web_search = WebSearch()
        self.grader = GroundingGrader()
        
        # Generation Prompt Templates
        self.direct_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful, friendly AI assistant. Answer the user query directly and conversationally. Do not mention searching files or the web."),
            ("user", "{query}")
        ])
        
        self.local_rag_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a precise technical support assistant. Answer the user's query using ONLY the provided local document context.
If you cannot answer the query based strictly on the context, say that the information is not present in the local documents.
Do not make up facts or use external knowledge outside the provided context.

Local Document Context:
{context}"""),
            ("user", "{query}")
        ])
        
        self.web_search_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful, factual AI assistant. Answer the user's query based on the following web search results.
Provide a clear, cohesive summary answering the query. Keep it factual and directly based on the search results.

Web Search Results:
{context}"""),
            ("user", "{query}")
        ])
        
        self.graph = self._build_graph()

    # --- Node Implementations ---

    def router_node(self, state: AgentState) -> dict:
        print("[Agent Node] Routing query...")
        decision = self.router.route(state["query"])
        return {
            "route_decision": decision,
            "path_taken": state["path_taken"] + [f"Route classified -> {decision}"]
        }

    def retrieve_node(self, state: AgentState) -> dict:
        print("[Agent Node] Retrieving local documents...")
        docs = self.retriever.retrieve(state["query"])
        docs_str = "\n\n".join([
            f"Source: {d.metadata.get('source', 'unknown')}\nContent: {d.page_content}"
            for d in docs
        ])
        return {
            "documents": docs_str,
            "path_taken": state["path_taken"] + [f"Retrieved {len(docs)} chunks from local DB"]
        }

    def grader_node(self, state: AgentState) -> dict:
        print("[Agent Node] Running grounding check...")
        if not state["documents"].strip():
            grade = "no"
        else:
            grade = self.grader.grade(state["query"], state["documents"])
            
        return {
            "has_grounding": grade,
            "path_taken": state["path_taken"] + [f"Grounding check: {grade.upper()}"]
        }

    def web_search_node(self, state: AgentState) -> dict:
        print("[Agent Node] Querying web search fallback...")
        results = self.web_search.query(state["query"])
        return {
            "search_results": results,
            "path_taken": state["path_taken"] + ["Queried DuckDuckGo Search"]
        }

    def direct_response_node(self, state: AgentState) -> dict:
        print("[Agent Node] Generating direct response...")
        chain = self.direct_prompt | llm | StrOutputParser()
        response = chain.invoke({"query": state["query"]})
        return {
            "generation": response,
            "path_taken": state["path_taken"] + ["Generated direct response"]
        }

    def generate_from_docs_node(self, state: AgentState) -> dict:
        print("[Agent Node] Generating answer from local documents...")
        chain = self.local_rag_prompt | llm | StrOutputParser()
        response = chain.invoke({
            "query": state["query"],
            "context": state["documents"]
        })
        return {
            "generation": response,
            "path_taken": state["path_taken"] + ["Generated answer using local docs"]
        }

    def generate_from_web_node(self, state: AgentState) -> dict:
        print("[Agent Node] Generating answer from web search...")
        chain = self.web_search_prompt | llm | StrOutputParser()
        response = chain.invoke({
            "query": state["query"],
            "context": state["search_results"]
        })
        return {
            "generation": response,
            "path_taken": state["path_taken"] + ["Generated answer using web search"]
        }

    # --- Router/Grader Edges ---

    def _route_after_router(self, state: AgentState) -> str:
        return state["route_decision"]

    def _route_after_grading(self, state: AgentState) -> str:
        return state["has_grounding"]

    # --- Graph Compilation ---

    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(AgentState)
        
        # Add all nodes
        workflow.add_node("router", self.router_node)
        workflow.add_node("retrieve", self.retrieve_node)
        workflow.add_node("grader", self.grader_node)
        workflow.add_node("web_search", self.web_search_node)
        workflow.add_node("direct_response", self.direct_response_node)
        workflow.add_node("generate_from_docs", self.generate_from_docs_node)
        workflow.add_node("generate_from_web", self.generate_from_web_node)
        
        # Set start node
        workflow.set_entry_point("router")
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "router",
            self._route_after_router,
            {
                "direct_response": "direct_response",
                "web_search": "web_search",
                "local_docs": "retrieve"
            }
        )
        
        workflow.add_conditional_edges(
            "grader",
            self._route_after_grading,
            {
                "yes": "generate_from_docs",
                "no": "web_search"
            }
        )
        
        # Add normal edges
        workflow.add_edge("direct_response", END)
        workflow.add_edge("retrieve", "grader")
        workflow.add_edge("web_search", "generate_from_web")
        workflow.add_edge("generate_from_docs", END)
        workflow.add_edge("generate_from_web", END)
        
        return workflow.compile()

    def run(self, query: str) -> dict:
        """Executes the agent state graph with the given input query."""
        initial_state = {
            "query": query,
            "route_decision": "",
            "documents": "",
            "has_grounding": "",
            "search_results": "",
            "generation": "",
            "path_taken": []
        }
        return self.graph.invoke(initial_state)
