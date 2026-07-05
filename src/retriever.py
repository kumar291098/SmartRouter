import os
import shutil
from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import embeddings

DB_DIR = "chroma_db"
DATA_DIR = "data"

def create_sample_docs():
    """Creates sample documents if the data directory is empty."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.listdir(DATA_DIR):
        print(f"[Retriever Info] No documents found in '{DATA_DIR}'. Creating sample files...")
        
        # Sample Document 1: Project Phoenix Overview
        with open(os.path.join(DATA_DIR, "project_phoenix.txt"), "w", encoding="utf-8") as f:
            f.write(
                "Project Phoenix is an advanced clean-energy propulsion system developed by AeroSpaceX.\n"
                "The project is currently scheduled to launch in November 2026.\n"
                "The main objective of Project Phoenix is to reduce commercial rocket emission rates by 80%.\n"
                "The project lead is Dr. Elena Rostova, a senior propulsion scientist.\n"
            )
            
        # Sample Document 2: Company Remote Work Policy
        with open(os.path.join(DATA_DIR, "remote_work_policy.txt"), "w", encoding="utf-8") as f:
            f.write(
                "AeroSpaceX Remote Work Policy guidelines:\n"
                "Employees are allowed to work remotely up to 3 days per week with manager approval.\n"
                "Core collaboration hours are set between 10:00 AM and 3:00 PM EST.\n"
                "A home office equipment stipend of $500 is provided to all full-time employees upon onboarding.\n"
            )
        print("[Retriever Info] Sample files created in 'data/' folder.")

class LocalRetriever:
    def __init__(self):
        self.db = None
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=50
        )
        self._init_db()

    def _init_db(self, force_rebuild: bool = False):
        """Initializes or loads the local vector store."""
        create_sample_docs()
        
        db_exists = os.path.exists(DB_DIR) and len(os.listdir(DB_DIR)) > 0
        
        if db_exists:
            print(f"[Retriever Info] Loading existing ChromaDB from '{DB_DIR}'...")
            self.db = Chroma(
                persist_directory=DB_DIR,
                embedding_function=embeddings
            )
        else:
            print(f"[Retriever Info] Initializing new ChromaDB at '{DB_DIR}'...")
            self.db = Chroma(
                persist_directory=DB_DIR,
                embedding_function=embeddings
            )

        if force_rebuild:
            print("[Retriever Info] Clearing existing documents for rebuild...")
            try:
                all_docs = self.db.get()
                if all_docs and "ids" in all_docs and all_docs["ids"]:
                    self.db.delete(ids=all_docs["ids"])
                    print("[Retriever Info] Existing documents cleared.")
            except Exception as e:
                print(f"[Retriever Warning] Could not clear documents: {e}")

        # Check if the DB is currently empty
        is_empty = True
        try:
            all_docs = self.db.get()
            if all_docs and "ids" in all_docs and all_docs["ids"]:
                is_empty = False
        except Exception:
            pass

        if force_rebuild or is_empty:
            print(f"[Retriever Info] Reading and indexing files from '{DATA_DIR}'...")
            documents = []
            
            # Read files from data directory
            for filename in os.listdir(DATA_DIR):
                filepath = os.path.join(DATA_DIR, filename)
                if os.path.isfile(filepath) and filename.endswith(".txt"):
                    try:
                        with open(filepath, "r", encoding="utf-8") as f:
                            text = f.read()
                            documents.append(Document(
                                page_content=text,
                                metadata={"source": filename}
                            ))
                    except Exception as e:
                        print(f"Error reading {filename}: {e}")
            
            if not documents:
                print("[Retriever Warning] No documents found to index.")
                return
            
            # Split and load
            chunks = self.splitter.split_documents(documents)
            print(f"[Retriever Info] Split {len(documents)} documents into {len(chunks)} chunks.")
            self.db.add_documents(chunks)
            print("[Retriever Info] ChromaDB indexing complete.")

    def retrieve(self, query: str, k: int = 3) -> List[Document]:
        """Retrieves k most similar chunks for a given query."""
        if not self.db:
            return []
        # Similarity search
        return self.db.similarity_search(query, k=k)

    def rebuild_db(self):
        """Re-indexes files in the data directory."""
        self._init_db(force_rebuild=True)
