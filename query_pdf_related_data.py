from pinecone import Pinecone
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Pinecone setup
pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "tutorial"
namespace = "ns3"
embedding_model_name = "multilingual-e5-large"

# Connect to Pinecone index
index = pc.Index(index_name)

# === Ask a question ===
question = "What are the key components of the RegTech SaaS platform architecture?"

# === Convert question to embedding ===
try:
    query_embedding = pc.inference.embed(
        model=embedding_model_name,
        inputs=[question],
        parameters={"input_type": "query"}
    )[0]["values"]
except Exception as err:
    print(f"❌ Failed to embed query: {err}")
    exit()

# === Perform semantic similarity search ===
try:
    results = index.query(
        namespace=namespace,
        vector=query_embedding,
        top_k=2,
        include_metadata=True
    )
except Exception as err:
    print(f"❌ Query failed: {err}")
    exit()

# === Display top results ===
print("\n🔍 Top matches:\n" + "-" * 50)
for match in results["matches"]:
    score = match["score"]
    metadata = match["metadata"]
    print(f"📄 Source: {metadata.get('source', 'N/A')}")
    print(f"🔢 Score: {score:.4f}")
    print(f"📝 Chunk: {metadata.get('text', '[No Text]')}\n{'-'*50}")
