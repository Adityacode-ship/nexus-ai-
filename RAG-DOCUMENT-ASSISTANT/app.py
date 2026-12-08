
import os
import json
import uuid
import hashlib
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NEXUS AI | Document Intelligence",
    page_icon="✦",
    layout="wide"
)

load_dotenv()

VECTOR_DIR = "vectorstore"
REGISTRY_FILE = "documents.json"

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ==========================================
# 2. DOCUMENT REGISTRY
# ==========================================

def load_registry():

    if not os.path.exists(REGISTRY_FILE):
        return []

    try:
        with open(REGISTRY_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return []


def save_registry(documents):

    with open(REGISTRY_FILE, "w", encoding="utf-8") as file:
        json.dump(
            documents,
            file,
            indent=4,
            ensure_ascii=False
        )


# ==========================================
# 3. LOAD RAG SYSTEM
# ==========================================

@st.cache_resource
def load_rag_system():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cuda"},
        encode_kwargs={"batch_size": 32}
    )

    vectorstore = Chroma(
        persist_directory=VECTOR_DIR,
        embedding_function=embedding_model,
        collection_name="rag_documents"
    )

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0
    )

    return vectorstore, llm


# ==========================================
# 4. PDF INGESTION
# ==========================================

def process_pdf(uploaded_file, vectorstore):

    file_bytes = uploaded_file.getvalue()

    file_hash = hashlib.sha256(file_bytes).hexdigest()

    documents = load_registry()

    # Duplicate check
    if any(
        doc.get("file_hash") == file_hash
        for doc in documents
    ):
        return False, "This PDF is already uploaded."

    # Extract PDF text
    reader = PdfReader(BytesIO(file_bytes))

    extracted_text = []

    for page in reader.pages:

        page_text = page.extract_text() or ""

        if page_text.strip():
            extracted_text.append(page_text)

    full_text = "\n\n".join(extracted_text)

    if not full_text.strip():
        return False, "No readable text found in this PDF."

    # Text chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_text(full_text)

    if not chunks:
        return False, "Could not create text chunks."

    document_id = uuid.uuid4().hex

    chunk_ids = [
        f"{document_id}_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "source": uploaded_file.name,
            "document_id": document_id,
            "chunk_number": i + 1
        }
        for i in range(len(chunks))
    ]

    # Store embeddings in ChromaDB
    vectorstore.add_texts(
        texts=chunks,
        metadatas=metadatas,
        ids=chunk_ids
    )

    documents.append({
        "document_id": document_id,
        "file_name": uploaded_file.name,
        "file_hash": file_hash,
        "chunk_ids": chunk_ids,
        "total_chunks": len(chunks)
    })

    save_registry(documents)

    return True, f"Successfully indexed {len(chunks)} chunks."


# ==========================================
# 5. DELETE DOCUMENT
# ==========================================

def delete_document(document_id, vectorstore):

    documents = load_registry()

    selected_document = next(
        (
            doc for doc in documents
            if doc["document_id"] == document_id
        ),
        None
    )

    if selected_document is None:
        return False

    vectorstore.delete(
        ids=selected_document["chunk_ids"]
    )

    documents = [
        doc for doc in documents
        if doc["document_id"] != document_id
    ]

    save_registry(documents)

    return True


# ==========================================
# 6. CUSTOM UI DESIGN
# ==========================================


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #ffffff;
    color: #202124;
}

[data-testid="stHeader"] {
    background: #ffffff;
}

[data-testid="stSidebar"] {
    background: #f8f9fb;
    border-right: 1px solid #e5e7eb;
}

[data-testid="stSidebar"] * {
    color: #202124;
}

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #172554;
    letter-spacing: -1px;
}

.brand span {
    color: #2563eb;
}

.tagline {
    font-size: 10px;
    color: #64748b;
    letter-spacing: 2px;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #111827;
}

.subtitle {
    color: #64748b;
    font-size: 14px;
}

.status {
    display: inline-block;
    background: #ecfdf5;
    color: #047857;
    border: 1px solid #a7f3d0;
    border-radius: 20px;
    padding: 6px 12px;
    font-size: 12px;
}

.info-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 18px;
}

.info-label {
    color: #64748b;
    font-size: 12px;
}

.info-value {
    color: #111827;
    font-size: 23px;
    font-weight: 700;
}

div[data-testid="stChatMessage"] {
    background: #f8fafc;
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 16px;
    margin-bottom: 14px;
    color: #202124;
}

.stMarkdown, .stMarkdown p, .stMarkdown li {
    color: #202124;
}

.stButton > button,
.stFormSubmitButton > button {
    background: #2563eb;
    color: #ffffff;
    border: 1px solid #2563eb;
    border-radius: 9px;
    min-height: 42px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #1d4ed8;
    color: #ffffff;
    border-color: #1d4ed8;
}

[data-testid="stForm"] {
    background: #ffffff;
    border: 1px solid #d1d5db;
    border-radius: 12px;
    padding: 12px;
}

input, textarea {
    background: #ffffff !important;
    color: #111827 !important;
}

.welcome-panel {
    text-align: center;
    padding: 45px 15px 30px;
}

.welcome-icon {
    font-size: 42px;
    color: #2563eb;
}

.welcome-panel h2 {
    color: #111827;
    font-size: 27px;
}

.welcome-panel p {
    color: #64748b;
    font-size: 14px;
}

hr {
    border-color: #e5e7eb;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)



# ==========================================
# 7. CHECK API KEY AND LOAD SYSTEM
# ==========================================

if not os.getenv("GROQ_API_KEY"):

    st.error("Groq API key missing. Please check your .env file.")
    st.stop()

try:

    vectorstore, llm = load_rag_system()

except Exception as error:

    st.error(f"Unable to load RAG system: {error}")
    st.stop()


# ==========================================
# 8. RAG PROMPT
# ==========================================

prompt = ChatPromptTemplate.from_template("""
You are NEXUS AI, a professional document assistant.

Answer the user's question using only the provided context.

Do not invent facts.

If the information is not available in the documents,
clearly say that it could not be found in the available documents.

Context:
{context}

Question:
{question}

Give a clear, helpful and well-structured answer.
""")

chain = prompt | llm


# ==========================================
# 9. SIDEBAR
# ==========================================


# ==========================================
# 9. MINIMAL SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        '<div class="brand">NEXUS<span>.</span> AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="tagline">DOCUMENT INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("＋ Add Documents", use_container_width=True):

        if not uploaded_files:
            st.warning("Please select PDF files.")

        else:
            for uploaded_file in uploaded_files:

                try:
                    with st.spinner(f"Processing {uploaded_file.name}..."):
                        success, message = process_pdf(
                            uploaded_file,
                            vectorstore
                        )

                    if success:
                        st.success(message)
                    else:
                        st.warning(message)

                except Exception as error:
                    st.error(str(error))

            st.rerun()

    st.markdown("---")

    st.markdown("### Your Documents")

    documents = load_registry()

    if documents:
        for doc in documents:
            st.markdown(f"📄 **{doc['file_name']}**")
            st.caption(f"{doc['total_chunks']} chunks")

        st.markdown("---")

        document_options = {
            f"{doc['file_name']}": doc["document_id"]
            for doc in documents
        }

        selected_label = st.selectbox(
            "Select PDF to delete",
            list(document_options.keys())
        )

        confirm_delete = st.checkbox("Confirm deletion")

        if st.button("Delete Document", use_container_width=True):

            if confirm_delete:
                success = delete_document(
                    document_options[selected_label],
                    vectorstore
                )

                if success:
                    st.success("Document deleted.")
                    st.rerun()
            else:
                st.warning("Please confirm deletion.")

    else:
        st.caption("No documents uploaded yet.")

    st.markdown("---")

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()


# ==========================================
# 10. MAIN DASHBOARD
# ==========================================

st.markdown(
    '<div class="status">● SYSTEM ONLINE | RAG ENGINE ACTIVE</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-title">Your knowledge, amplified.</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Chat with multiple documents. '
    'Discover information with AI-powered semantic search.</div>',
    unsafe_allow_html=True
)

st.write("")

# Dashboard metrics
col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(f"""
    <div class="info-card">
        <div class="info-label">INDEXED DOCUMENTS</div>
        <div class="info-value">{len(load_registry())}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown(f"""
    <div class="info-card">
        <div class="info-label">TOTAL VECTOR CHUNKS</div>
        <div class="info-value">{vectorstore._collection.count():,}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown("""
    <div class="info-card">
        <div class="info-label">RETRIEVAL MODE</div>
        <div class="info-value">Semantic Search</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")


# ==========================================
# 11. CHAT INTERFACE
# ==========================================

st.markdown("### ✦ Chat with your Documents")

# Welcome screen
if not st.session_state.messages:

    st.markdown("""
    <div class="welcome-panel">
        <div class="welcome-icon">✦</div>
        <h2>Welcome to NEXUS AI</h2>
        <p>
        Your documents are ready.
        Ask a question below to get started.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Try asking something:**")

    suggestions = [
        "What is Amazon EC2?",
        "Explain IAM users.",
        "What is a security group?"
    ]

    suggestion_cols = st.columns(3)

    for i, suggestion in enumerate(suggestions):

        with suggestion_cols[i]:

            if st.button(
                suggestion,
                key=f"suggestion_{i}",
                use_container_width=True
            ):

                st.session_state.pending_question = suggestion
                st.rerun()


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("📚 View source documents"):

                for source in message["sources"]:

                    st.markdown(f"**{source['file']}**")
                    st.write(source["text"])


# Chat input form
with st.form("chat_form", clear_on_submit=True):

    input_col, send_col = st.columns([8, 1])

    with input_col:

        question = st.text_input(
            "Message",
            placeholder="Ask anything about your documents...",
            label_visibility="collapsed"
        )

    with send_col:

        submitted = st.form_submit_button(
            "Send ➤",
            use_container_width=True
        )


if submitted and question.strip():

    st.session_state.pending_question = question.strip()


# ==========================================
# 12. GENERATE AI RESPONSE
# ==========================================

if st.session_state.pending_question:

    user_question = st.session_state.pending_question

    st.session_state.pending_question = None

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):

        st.markdown(user_question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching your knowledge base..."
        ):

            try:

                # Retrieve relevant chunks
                # Retrieve relevant chunks with similarity threshold
                results_with_scores = vectorstore.similarity_search_with_relevance_scores(
                    user_question,
                    k=5
                )
                docs = [doc for doc, score in results_with_scores if score >= 0.3]

                if not docs:

                    answer = (
                        "I couldn't find relevant information "
                        "in the knowledge base."
                    )

                    sources = []

                else:

                    # Prepare context
                    context = "\n\n".join(
                        doc.page_content
                        for doc in docs
                    )

                    # Generate answer
                    response = chain.invoke({
                        "context": context,
                        "question": user_question
                    })

                    answer = response.content

                    # Collect sources
                    sources = []

                    seen_sources = set()

                    for doc in docs:

                        source_name = doc.metadata.get(
                            "source",
                            "Original knowledge base (source not tracked)"
                        )

                        source_key = (
                            source_name,
                            doc.page_content
                        )

                        if source_key not in seen_sources:

                            sources.append({
                                "file": source_name,
                                "text": doc.page_content
                            })

                            seen_sources.add(source_key)

                st.markdown(answer)

                if sources:

                    with st.expander("📚 View source documents"):

                        for source in sources:

                            st.markdown(f"**{source['file']}**")
                            st.write(source["text"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:

                error_message = f"Something went wrong: {error}"

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })

    st.rerun()
