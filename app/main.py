from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.embeddings import load_json, clean_text, chunk_text, create_embeddings
from app.rag import create_index
from app.agents import CalculatorAgent, RAGAgent, MultiAgent

# Initialize FastAPI app
app = FastAPI(title="Multi-Agent RAG API", version="1.0.0")

# Global state
memory = []
multi_agent = None


# Pydantic models
class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    query: str
    answer: str


@app.on_event("startup")
def startup_event():
    """Initialize the multi-agent system on startup."""
    global multi_agent
    
    print("Initializing multi-agent system...")
    text = load_json("data/response.json")
    text = clean_text(text)
    chunks = chunk_text(text)

    model, embeddings = create_embeddings(chunks)
    index = create_index(embeddings)

    rag_agent = RAGAgent(model, index, chunks, memory)
    calculator_agent = CalculatorAgent()
    multi_agent = MultiAgent([calculator_agent, rag_agent])
    
    print("Multi-agent system ready!")


@app.get("/")
def read_root():
    """Health check endpoint."""
    return {"message": "Multi-Agent RAG API is running"}


@app.post("/query", response_model=QueryResponse)
def process_query(request: QueryRequest):
    """Process a query using the multi-agent system."""
    if multi_agent is None:
        raise HTTPException(
            status_code=500,
            detail="Multi-agent system not initialized"
        )
    
    query = request.query.strip()
    if not query:
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty"
        )
    
    response = multi_agent.dispatch(query)
    memory.append(f"User: {query}\nAssistant: {response}")
    
    return QueryResponse(query=query, answer=response)


@app.get("/memory")
def get_memory():
    """Retrieve conversation memory."""
    return {"memory": memory}


@app.delete("/memory")
def clear_memory():
    """Clear conversation memory."""
    global memory
    memory = []
    return {"message": "Memory cleared"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)