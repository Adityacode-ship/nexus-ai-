import os
import torch
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

# 1. Load API key
load_dotenv()

# 2. Initialize embedding model
device = "cuda" if torch.cuda.is_available() else "cpu"
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": device}
)

# 3. Load ChromaDB
vectorstore = Chroma(
    persist_directory="vectorstore",
    embedding_function=embedding_model,
    collection_name="rag_documents"
)

# 4. Initialize Groq LLM (keep only one model)
# 4. Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",  # or "llama-3.3-70b-versatile"
    temperature=0
)

# 5. Create strict grounding prompt
prompt = ChatPromptTemplate.from_template("""
You are NEXUS AI, a friendly and clear document assistant.

Answer the user's question using ONLY the facts provided in the context below.

Rules:
1. Explain the answer in simple, easy-to-understand language, breaking down any complex technical terms so a beginner can grasp them easily.
2. Use bullet points or short paragraphs for readability.
3. Do NOT invent facts, outside examples, or assumptions that are not supported by the context.
4. If the information is not available in the documents, clearly say that it could not be found in the available documents.

Context:
{context}

Question:
{question}
S
Simple, clear answer:
""")

# 6. Ask question
question = input("Ask your question: ")

# 7. Retrieve relevant chunks with similarity threshold
results_with_scores = vectorstore.similarity_search_with_relevance_scores(question, k=5)
valid_docs = [doc for doc, score in results_with_scores if score >= 0.3]

if not valid_docs:
    print("\nAI Answer:\n")
    print("I could not find this information in the document.")
else:
    context = "\n\n".join(doc.page_content for doc in valid_docs)

    # 8. Generate answer
    chain = prompt | llm
    response = chain.invoke({
        "context": context,
        "question": question
    })

    print("\nAI Answer:\n")
    print(response.content)


