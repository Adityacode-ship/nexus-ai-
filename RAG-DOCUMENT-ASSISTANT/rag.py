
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
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cuda"}
)

# 3. Load ChromaDB
vectorstore = Chroma(
    persist_directory="vectorstore",
    embedding_function=embedding_model,
    collection_name="rag_documents"
)

# 4. Initialize Groq LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
    api_key=os.getenv("GROQ_API_KEY")
)

# 5. Create prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question using only the context below.

If the answer is not available in the context,
say: I could not find this information in the document.

Context:
{context}

Question:
{question}

Answer:
""")

# 6. Ask question
question = input("Ask your question: ")

# 7. Retrieve relevant chunks
docs = vectorstore.similarity_search(question, k=5)

context = "\n\n".join(
    doc.page_content for doc in docs
)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# 8. Generate answer
chain = prompt | llm

response = chain.invoke({
    "context": context,
    "question": question
})

print("\nAI Answer:\n")
print(response.content)


