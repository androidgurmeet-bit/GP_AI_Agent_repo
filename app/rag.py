import numpy as np
import faiss
print("rag.py loaded")
def create_index(embeddings):
    dimension = len(embeddings[0])
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype("float32"))
    return index

def rag_tool(query, model, index, chunks, ask_llm):
    query_vector = model.encode([query])

    D, I = index.search(
        np.array(query_vector).astype("float32"),
        k=3
    )

    relevant_chunks = [chunks[i] for i in I[0]]
    context = "\n".join(relevant_chunks)

    return ask_llm(context, query)