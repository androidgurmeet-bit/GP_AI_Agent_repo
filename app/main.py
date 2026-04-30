from app.embeddings import load_pdf, clean_text, chunk_text, create_embeddings
from app.rag import create_index, rag_tool
from app.calculator import calculator_tool
from app.llm import ask_llm
memory = []
def agent(query, model, index, chunks, memory):
    if any(op in query for op in ["+", "-", "*", "/"]):
        return calculator_tool(query)
    return rag_tool(query, model, index, chunks, ask_llm, memory)

if __name__ == "__main__":
    text = load_pdf("data/AI_Engineer_Resume_Sample.pdf")
    text = clean_text(text)
    chunks = chunk_text(text)

    model, embeddings = create_embeddings(chunks)
    index = create_index(embeddings)

    while True:
        query = input("\nAsk something: ")
        response = agent(query, model, index, chunks, memory)
        print("Answer:", response)
        memory.append(f"User: {query}\nAssistant: {response}")