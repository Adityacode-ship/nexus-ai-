
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Load the same embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cuda"}
)

# 2. Load existing ChromaDB
vectorstore = Chroma(
    persist_directory="vectorstore",
    embedding_function=embedding_model,
    collection_name="rag_documents"
)
# 3. Ask a question
query = input("Enter your question: ")

# 4. Search relevant chunks
results = vectorstore.similarity_search(
    query,
    k=5
)

# 5. Display results
print("\nRelevant Information:\n")

for i, doc in enumerate(results):
    print(f"\nResult {i+1}:")
    print(doc.page_content)
    print("-" * 50)
