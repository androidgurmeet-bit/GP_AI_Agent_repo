import re
import json
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
print("embeddings.py loaded")

def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def load_json(path):
    with open(path, 'r') as f:
        data = json.load(f)
    
    # Convert JSON to text format
    text = ""
    if isinstance(data, list):
        for item in data:
            text += json.dumps(item) + "\n"
    else:
        text += json.dumps(data)
    return text

def clean_text(text):
    return re.sub(r'\s+', ' ', text).strip()

def chunk_text(text, size=500, overlap=100):
    chunks = []
    for i in range(0, len(text), size - overlap):
        chunks.append(text[i:i+size])
    return chunks

def create_embeddings(chunks):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(chunks)
    return model, embeddings