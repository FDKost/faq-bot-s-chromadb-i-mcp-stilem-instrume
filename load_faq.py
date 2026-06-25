import os
import glob
import json
import openai
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
import chromadb

CHROMA_PATH = "./chroma_faq"
DATA_DIR = "./data"

def load_faq_to_chroma(data_dir: str = DATA_DIR, chroma_path: str = CHROMA_PATH):
    """
    Load markdown files from data_dir, chunk them, embed, and store in ChromaDB.
    """
    # Ensure OpenAI API key is set
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY environment variable not set.")

    # Create ChromaDB client
    client = chromadb.PersistentClient(path=chroma_path)
    collection = client.get_or_create_collection(name="faq")

    # Clear existing collection
    collection.delete(where={})

    # Process each markdown file
    for md_file in glob.glob(os.path.join(data_dir, "*.md")):
        with open(md_file, "r", encoding="utf-8") as f:
            text = f.read()

        # Split text into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_text(text)

        # Embed chunks
        embeddings_response = openai.Embedding.create(
            input=chunks,
            model="text-embedding-ada-002"
        )
        embeddings = [e["embedding"] for e in embeddings_response["data"]]

        # Prepare IDs
        base_name = Path(md_file).stem
        ids = [f"{base_name}_{i}" for i in range(len(chunks))]

        # Add to collection
        collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings
        )
    print(f"Loaded {len(collection.get(where={}))} documents into ChromaDB at {chroma_path}")

if __name__ == "__main__":
    load_faq_to_chroma()
