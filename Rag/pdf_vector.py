from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import faiss
import numpy as np
import pickle
from pathlib import Path

# Load local embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

def pdf_to_vectors(pdf_path):

    print(f"Reading PDF: {pdf_path}")

    reader = PdfReader(pdf_path)

    full_text = ""

    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"

    # Chunking
    chunk_size = 500
    overlap = 100

    chunks = []

    for i in range(0, len(full_text), chunk_size - overlap):
        chunk = full_text[i:i + chunk_size]

        if chunk.strip():
            chunks.append(chunk)

    print(f"Total Chunks: {len(chunks)}")

    # Create embeddings
    embeddings = model.encode(chunks)

    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]

    # FAISS Index
    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    # Save
    faiss.write_index(index, "vectors.index")

    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print("Vector DB Created Successfully!")

if __name__ == "__main__":
    pdf_path = Path(__file__).parent / "College_Rules_and_Regulations_Handbook.pdf"
    pdf_to_vectors(pdf_path)
