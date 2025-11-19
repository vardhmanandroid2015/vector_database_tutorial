from pinecone import Pinecone, ServerlessSpec
import os
import time
from dotenv import load_dotenv
from pypdf import PdfReader
from uuid import uuid4
import spacy
import json
from pathlib import Path

# Load env variables
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Pinecone setup
pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "tutorial"
namespace = "ns3"
embedding_model_name = "multilingual-e5-large"
dimension  = 1024
metric     = "cosine" # dotproduct normalized vector, eucliedean
cloud      = "aws"
region     = "us-east-1"

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Create Index in case it is not present
existing_indexes = pc.list_indexes()
if index_name in [idx.name for idx in existing_indexes]:
    print(f"✅ Index '{index_name}' already exists.")
else:
    try:
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(cloud=cloud, region=region)
        )

        # Wait until it's ready
        while True:
            status = pc.describe_index(index_name).status
            if status.get("ready"):
                print(f"✅ Index '{index_name}' created successfully and is ready to use!")
                break
            else:
                print("⌛ Waiting for index to become ready...")
                time.sleep(2)

    except Exception as err:
        print(f"❌ Failed to create index '{index_name}': {err}")


# === Extract text from PDF and chunk into sentence-based groups ===
def extract_chunks_from_pdf_spacy(pdf_path, max_tokens=300):
    reader = PdfReader(pdf_path)
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)

    doc = nlp(full_text)
    sentences = [sent.text.strip().replace('\n', ' ') for sent in doc.sents if sent.text.strip()]

    chunks = []
    current_chunk = []
    current_length = 0

    for sent in sentences:
        token_len = len(nlp(sent))
        if current_length + token_len > max_tokens:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sent]
            current_length = token_len
        else:
            current_chunk.append(sent)
            current_length += token_len

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# === Main Logic ===
# pdf_file = Path(Path.cwd(), "Risk_Compliance_Application_Design_Docs", "RegTech_SaaS_Platform_Brainstorming_101.pdf")
pdf_file = Path(Path.cwd(), "Risk_Compliance_Application_Design_Docs", "RegTech_SaaS_Platform_understanding.pdf")  # Replace with your PDF
chunks = extract_chunks_from_pdf_spacy(pdf_file)

# Embed the chunks
try:
    embeddings = pc.inference.embed(
        model=embedding_model_name,
        inputs=chunks,
        parameters={"input_type": "passage", "truncate": "END"}
    )
except Exception as err:
    print(f"❌ Embedding failed: {err}")
    exit()

# Build and store vector list
vectors = []
log_data = []

for chunk, embedding in zip(chunks, embeddings):
    vector_id = str(uuid4())
    vector = {
        "id": vector_id,
        "values": embedding["values"],
        "metadata": {
            "text": chunk,
            "source": os.path.basename(pdf_file),
            "category": "document",
            "type": "pdf"
        }
    }
    vectors.append(vector)

    # Save for logging
    log_data.append({
        "id": vector_id,
        "source": vector["metadata"]["source"],
        "category": vector["metadata"]["category"],
        "type": vector["metadata"]["type"]
    })

index = pc.Index(index_name)

# Upsert to Pinecone
try:
    index.upsert(vectors=vectors, namespace=namespace)
    print(f"✅ Uploaded {len(vectors)} vectors from {pdf_file}")
except Exception as err:
    print(f"❌ Failed to upsert vectors: {err}")

# Log vector IDs and metadata to file
log_file = Path(Path.cwd(), "Internal_data_logging_to_vector_db", f"vector_log_{os.path.splitext(os.path.basename(pdf_file))[0]}.json")
with open(log_file, "w") as f:
    json.dump(log_data, f, indent=2)

print(f"📝 Vector ID log written to {log_file}")
