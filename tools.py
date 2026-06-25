import json
import os
import openai
import chromadb
from typing import List
from langchain.tools import tool

CHROMA_PATH = "./chroma_faq"

@tool
def search_course_docs(query: str, k: int = 3) -> List[str]:
    """
    Search the local ChromaDB for relevant course documents.
    Returns a list of the top-k documents as strings.
    """
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY environment variable not set.")

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(name="faq")

    # Embed the query
    embedding_response = openai.Embedding.create(
        input=[query],
        model="text-embedding-ada-002"
    )
    query_embedding = embedding_response["data"][0]["embedding"]

    # Query the collection
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k
    )

    # Return the documents
    return results["documents"][0]

@tool
def fetch_course_meta(query: str) -> str:
    """
    Fetch course metadata from a local mock JSON file.
    Returns a JSON string of the matching entry or a not found message.
    """
    meta_file = "mock_meta.json"
    if not os.path.exists(meta_file):
        return "Metadata file not found."

    with open(meta_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    query_lower = query.lower()
    for entry in data:
        if query_lower in entry["title"].lower() or query_lower in entry["description"].lower():
            return json.dumps(entry, indent=2)

    return "No matching course metadata found."
