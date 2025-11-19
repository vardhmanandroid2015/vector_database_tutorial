from pinecone import Pinecone, ServerlessSpec
import os
import time
from dotenv import load_dotenv

# Load variables from .env file
load_dotenv()

# Get a variable from the environment
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Initialize a client: Using your API key, initialize your client connection to Pinecone:
pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "tutorial"
dimension  = 1024
metric     = "cosine" # dotproduct normalized vector, eucliedean
cloud      = "aws"
region     = "us-east-1"
namespace  = "ns3"

print(pc.list_indexes())

# Check if index already exists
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

# Create vector embeddings : A vector embedding is a series of numerical values that represent the meaning and
# relationships of words, sentences, and other data. Use Pinecone Inference to generate embeddings from sentences
# related to the word "apple":

data = [
{"id": "vec1", "text": "Artificial Intelligence enables machines to mimic human intelligence."},
{"id": "vec2", "text": "Pinecone is a vector database designed to manage AI-generated embeddings efficiently."},
{"id": "vec3", "text": "AI is widely used in applications such as image recognition, natural language processing, and robotics."},
{"id": "vec4", "text": "Pinecone allows fast similarity searches on vector embeddings produced by AI models."},
{"id": "vec5", "text": "Neural networks are a key component of many AI systems, particularly in deep learning."},
{"id": "vec6", "text": "Using Pinecone, developers can scale their semantic search solutions with low-latency performance."},
{"id": "vec7", "text": "Reinforcement learning is a type of machine learning where an agent learns by interacting with an environment."},
{"id": "vec8", "text": "Pinecone indexes store high-dimensional vectors to power recommendation engines and AI assistants."},
{"id": "vec9", "text": "AI systems learn from data to make predictions or decisions without being explicitly programmed."},
{"id": "vec10", "text": "Pinecone supports vector search using metrics like cosine similarity, dot product, and Euclidean distance."},
{"id": "vec11", "text": "LangChain is a framework that lets developers build applications using large language models by chaining together components like memory, prompts, and agents."},
{"id": "vec12", "text": "LangChain supports integration with tools like Pinecone, OpenAI, and Google Search APIs to build powerful LLM-powered applications."},
{"id": "vec13", "text": "Using LangChain, developers can build conversational agents, document Q&A systems, and data-aware chatbots with ease."},
{"id": "vec14", "text": "Retrieval-Augmented Generation (RAG) combines language models with external knowledge sources for more accurate responses."},
{"id": "vec15", "text": "In a RAG system, relevant documents are retrieved from a vector store and used as context for the language model to generate answers."},
{"id": "vec16", "text": "RAG architectures are useful when models need access to up-to-date or domain-specific knowledge without retraining."},
{"id": "vec17", "text": "Fine-tuning is the process of adapting a pre-trained language model to a specific dataset or task using supervised training."},
{"id": "vec18", "text": "Unlike RAG, fine-tuning changes the model’s internal weights to better suit new data, often used in sentiment analysis or classification tasks."},
{"id": "vec19", "text": "Fine-tuned models require more compute but can perform well on niche domains with fewer hallucinations."}
]

# Embedding Configuration
embedding_model_name = "multilingual-e5-large"
embedding_parameters = {"input_type": "passage", "truncate": "END"}
embedding_inputs = [d['text'] for d in data]

# Create vector embeddings : A vector embedding is a series of numerical values that represent the meaning and
# relationships of words, sentences, and other data.
try:
    embeddings = pc.inference.embed(
        model=embedding_model_name,
        inputs=embedding_inputs,
        parameters=embedding_parameters
    )
    for embedding in embeddings:
        print(embedding)
except Exception as err:
    print(f"Failed to create vector embedding due to exception {err}")

# Making connection to index based on index_name
index = pc.Index(index_name)

# Creating list of vectors wit metadata that requires to store in index with expected dimension
vectors = []
for d, e in zip(data, embeddings):
    vectors.append({
        "id": d['id'],
        "values": e['values'],
        "metadata": {'text': d['text'], 'topic': 'AI', 'category': 'LLM'}
    })

# Upsert generated vectors embeddings into a new ns3 namespace with expected dimension
# configuration

try:
    index.upsert(
        vectors=vectors,
        namespace=namespace
    )
except Exception as err:
    print(f"Failed to upsert generated vector embeddings to new namespace ns1 due to exception {err}")

print(index.describe_index_stats())
