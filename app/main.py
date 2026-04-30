from app.embeddings import load_pdf, clean_text, chunk_text, create_embeddings
from app.rag import create_index
from app.agents import CalculatorAgent, RAGAgent, MultiAgent

memory = []

if __name__ == "__main__":
    text = load_pdf("data/AI_Engineer_Resume_Sample.pdf")
    text = clean_text(text)
    chunks = chunk_text(text)

    model, embeddings = create_embeddings(chunks)
    index = create_index(embeddings)

    rag_agent = RAGAgent(model, index, chunks, memory)
    calculator_agent = CalculatorAgent()
    multi_agent = MultiAgent([calculator_agent, rag_agent])

    print("Multi-agent demo started. Type 'exit' or 'quit' to stop.")
    while True:
        query = input("\nAsk something: ")
        if query.strip().lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        response = multi_agent.dispatch(query)
        print("Answer:", response)
        memory.append(f"User: {query}\nAssistant: {response}")