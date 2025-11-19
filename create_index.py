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

# try:
#     pc.create_index(
#         name=index_name,
#         dimension=dimension,
#         metric=metric,
#         spec=ServerlessSpec(cloud=cloud, region=region)
#     )
#
#     # Wait until it's ready
#     while True:
#         status = pc.describe_index(index_name).status
#         if status.get("ready"):
#             print(f"✅ Index '{index_name}' created successfully and is ready to use!")
#             break
#         else:
#             print("⌛ Waiting for index to become ready...")
#             time.sleep(2)
#
# except Exception as err:
#     print(f"❌ Failed to create index '{index_name}': {err}")

# pc_conenction = pc.Index(index_name)
# pc_conenction.upsert([]) # insert & delete
# pc_connection.query()
# pc_connection.fetch()
# pc_connection.delete()

for index_name in  pc.list_indexes():
    print(index_name)

pc.delete_index("tutorial")

for index_name in  pc.list_indexes():
    print(index_name)



