import numpy as np
import faiss
print("rag.py loaded")
def create_index(embeddings):
    dimension = len(embeddings[0])
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype("float32"))
    return index

def rag_tool(query, model, index, chunks, ask_llm, memory):
    query_vector = model.encode([query])

    D, I = index.search(
        np.array(query_vector).astype("float32"),
        k=5
    )

    relevant_chunks = [chunks[i] for i in I[0]]
    context = "\n".join(relevant_chunks)

       # 🔥 Add memory context
    memory_text = "\n".join(memory[-6:])  # last 3 interactions

    full_context = f"""
Conversation History (use this to resolve references like 'there', 'that role'):
{memory_text}

Document Context:
{context}
"""
    return ask_llm(full_context, query)