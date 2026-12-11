import time
from os import getenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

PINECONE_API_KEY = getenv("PINECONE_API_KEY")


def create_vector_index():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
        encode_kwargs={"normalize_embeddings": True},
    )

    pc = Pinecone(api_key=PINECONE_API_KEY)
    index_name = "rag-practice"

    existing_indexes = [index_info["name"] for index_info in pc.list_indexes()]

    if index_name not in existing_indexes:
        pc.create_index(
            name=index_name,
            dimension=768,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)

    pinecone_index = pc.Index(index_name)

    vector_store = PineconeVectorStore(embedding=embeddings, index=pinecone_index)

    return vector_store
