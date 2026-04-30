import requests

def ask_llm(context, query):
    prompt = f"""
You are a strict AI assistant.

Rules:
- Answer ONLY from the context
- If answer is not explicitly present, say: "Not found in context"
- Do NOT infer, assume, or guess
- Do NOT add external knowledge

Context:
{context}

Question: {query}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "phi3",
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json().get("response", "")