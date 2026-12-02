import chromadb

from src.config import CHROMA_DB_PATH, COLLECTION_NAME
from src.embeddings import generate_embedding

client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)

def store_chunks(chunks, filename):

    for i, chunk in enumerate(chunks):

        vector = generate_embedding(chunk)

        collection.add(
            ids=[f"{filename}_{i}"],
            documents=[chunk],
            embeddings=[vector],
            metadatas=[{
                "filename": filename,
                "chunk_number": i
            }]
        )

    return len(chunks)


def search_chunks(query, n_results=3):

    query_vector = generate_embedding(query)

    total = collection.count()

    if total == 0:
        return []

    n_results = min(n_results, total)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results
    )

    documents = results["documents"][0]

    return documents