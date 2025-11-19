############################################################
## Use Cases: Load data from PDF files to vector Database
##   1. Chat with PDFs
##   2. Search compliance documents, Compliance Intelligence
##   3. Build internal knowledge bots
##   4. Power customer service tools
##   5. Document Search System
##   6. Question-Answering System
## Additional Dependency to Install for Reading PDFs i.e. pypdf
############################################################

from pinecone import Pinecone
import os
import time
from dotenv import load_dotenv
from pypdf import PdfReader
from uuid import uuid4
from pathlib import Path

# Load .env
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Pinecone setup
pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "tutorial"
namespace = "ns3"
embedding_model_name = "multilingual-e5-large"

# Connect to existing index
index = pc.Index(index_name)

# === Function to extract and chunk text ===
def extract_chunks_from_pdf(pdf_path, chunk_size=300, overlap=50):
    reader = PdfReader(pdf_path)
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    words = full_text.split()

    print(words)  # 2500

    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        print(chunk)
        if len(chunk.strip()) > 20:
            chunks.append(chunk.strip())
    return chunks

# === Process PDF file ===
# pdf_file = Path(Path.cwd(), "Risk_Compliance_Application_Design_Docs", "RegTech_SaaS_Platform_Brainstorming_101.pdf")  # Replace with your PDF
pdf_file = Path(Path.cwd(), "Risk_Compliance_Application_Design_Docs", "RegTech_SaaS_Platform_understanding.pdf")
chunks = extract_chunks_from_pdf(pdf_file)

print(chunks)

# === Embed the chunks ===
try:
    embeddings = pc.inference.embed(
        model=embedding_model_name,
        inputs=chunks,
        parameters={"input_type": "passage", "truncate": "END"}
    )
except Exception as err:
    print(f"Embedding failed: {err}")
    exit()

# === Prepare vectors for upsert ===
vectors = []
for chunk, embedding in zip(chunks, embeddings):
    vectors.append({
        "id": str(uuid4()),  # Unique ID per chunk
        "values": embedding["values"],
        "metadata": {
            "text": chunk,
            "source": os.path.basename(pdf_file),
            "category": "document",
            "type": "pdf"
        }
    })

print(index.describe_index_stats())

# === Upload to Pinecone ===
try:
    index.upsert(
        vectors=vectors,
        namespace=namespace
    )
    print(f"✅ Uploaded {len(vectors)} vectors to '{index_name}' in namespace '{namespace}'")
except Exception as err:
    print(f"Failed to upsert vectors: {err}")

time.sleep(5)
print(index.describe_index_stats())