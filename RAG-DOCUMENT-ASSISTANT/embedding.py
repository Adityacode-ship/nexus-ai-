
import json
import torch
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Check GPU
print("CUDA Available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

# 2. Load chunks
with open("chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Total Chunks:", len(chunks))

# 3. Load embedding model on GPU
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cuda"},
    encode_kwargs={"batch_size": 32}
)

# 4. Create ChromaDB vector store
vectorstore = Chroma.from_texts(
    texts=chunks,
    embedding=embedding_model,
    persist_directory="vectorstore",
    collection_name="rag_documents",
    collection_metadata={"hnsw:space": "cosine"}
)

print("All embeddings stored successfully!")
print("Total documents:", vectorstore._collection.count())
