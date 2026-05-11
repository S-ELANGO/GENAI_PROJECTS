from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

def get_answer(query):

    # Load FAISS
    index = faiss.read_index("vectors.index")

    # Load chunks
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    # Embed query
    query_embedding = model.encode([query])

    query_embedding = np.array(query_embedding).astype("float32")

    # Search
    distances, indices = index.search(query_embedding, k=3)

    results = []

    for idx in indices[0]:
        results.append(chunks[idx])

    return "\n".join(results)

if __name__ == "__main__":

    context = get_answer("Who is the author?")

    print(context)