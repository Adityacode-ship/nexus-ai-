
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
# results = vectorstore.similarity_search(
#     query,
#     k=5
# )
# 4. Search relevant chunks
results_with_scores = vectorstore.similarity_search_with_relevance_scores(query, k=5)

# Keep only (doc, score) pairs that meet the similarity threshold
valid_results = [(doc, score) for doc, score in results_with_scores if score >= 0.5]

# 5. Display results
if not valid_results:
    print("Answer not found in the uploaded document.")
else:
    context = "\n\n".join([doc.page_content for doc, _ in valid_results])

    print("\nRelevant Information:\n")
    for i, (doc, score) in enumerate(valid_results):
        print(f"\nResult {i+1} (Score: {score:.4f}):")
        print(doc.page_content)
        print("-" * 50)
# Debug: inspect raw scores
for doc, score in results_with_scores:
    print(f"Score: {score:.4f} | Preview: {doc.page_content[:80]}...")

# Lower the threshold based on your model's score range
valid_results = [(doc, score) for doc, score in results_with_scores if score >= 0.35]