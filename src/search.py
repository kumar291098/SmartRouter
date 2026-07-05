from langchain_community.tools import DuckDuckGoSearchRun

class WebSearch:
    def __init__(self):
        # LangChain wrapper around the free DuckDuckGo search service
        self.search_tool = DuckDuckGoSearchRun()

    def query(self, query: str) -> str:
        """Runs the search query and returns a consolidated text result."""
        try:
            print(f"[Web Search Info] Querying DuckDuckGo: '{query}'...")
            result = self.search_tool.run(query)
            return result
        except Exception as e:
            print(f"[Web Search Error] Search failed: {e}")
            return f"Web search could not retrieve results. Error: {e}"
