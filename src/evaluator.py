from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import llm

class GroundingGrader:
    def __init__(self):
        # Prompt to grade local context relevance strictly
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a strict evaluator assessing if a set of retrieved documents contains the answer to a user query.
Your goal is to perform a grounding check: Does the retrieved text actually contain the specific facts, answers, or information required to answer the query?

Guidelines:
1. If the retrieved documents contain the direct answer, or enough specific context to fully and accurately construct the answer, respond with 'yes'.
2. If the retrieved documents do NOT contain the answer, or only contain irrelevant information, or are missing the key details required, respond with 'no'.
3. Be conservative. If the documents only mention the topic briefly but lack the specific answer, respond with 'no'.

Analyze the query and the documents carefully. Respond with EXACTLY 'yes' or 'no'. Do not write any other explanation or words.

Retrieved Documents:
{documents}

User Query:
{query}

Decision (yes/no):"""),
        ])
        self.chain = self.prompt | llm | StrOutputParser()

    def grade(self, query: str, documents: str) -> str:
        """Evaluates if the documents contain the answer to the query. Returns 'yes' or 'no'."""
        raw_decision = self.chain.invoke({
            "query": query,
            "documents": documents
        }).strip().lower()
        
        # Clean response from formatting, quotes, or trailing punctuation
        decision = raw_decision.replace("'", "").replace('"', "").replace(".", "").strip()
        
        if "yes" in decision:
            return "yes"
        elif "no" in decision:
            return "no"
        else:
            # Default fallback if LLM starts explaining
            print(f"[Grader Info] Ambiguous grading decision: '{raw_decision}'. Defaulting to 'no' (requires fallback).")
            return "no"
