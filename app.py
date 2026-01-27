import streamlit as st
from pypdf import PdfReader
from dotenv import load_dotenv
import os

# Langchain imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# =============================
# CONFIG
# =============================
load_dotenv()  # Load .env file

IS_STREAMLIT_CLOUD = os.environ.get("STREAMLIT_CLOUD") == "true"

st.set_page_config(
    page_title="Chat with Multiple PDFs",
    layout="wide"
)

st.title("📄 Chat with Multiple PDFs")

# =============================
# LLM SETUP
# =============================
llm = None
if IS_STREAMLIT_CLOUD:
    # Use OpenAI on Streamlit Cloud
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(
        model_name="gpt-3.5-turbo",
        temperature=0
    )
else:
    # Use Ollama locally
    from langchain_ollama import ChatOllama
    llm = ChatOllama(
        model="llama3",
        temperature=0.2
    )

# =============================
# UPLOAD PDFs
# =============================
uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    # -----------------------------
    # READ PDFs
    # -----------------------------
    text = ""
    for uploaded_file in uploaded_files:
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    st.success("✅ PDFs loaded successfully")

    # -----------------------------
    # SPLIT TEXT
    # -----------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)
    st.write(f"🔹 Chunks created: {len(chunks)}")

    # -----------------------------
    # EMBEDDINGS + FAISS
    # -----------------------------
    embeddings = HuggingFaceEmbeddings()
    vector_store = FAISS.from_texts(chunks, embeddings)

    st.success("✅ Vector store created")

    # -----------------------------
    # ASK QUESTIONS
    # -----------------------------
    st.subheader("Ask a question from the PDFs")
    user_question = st.text_input("Enter your question")

    if user_question:
        if llm is None:
            st.warning(
                "⚠️ LLM is not available in this environment.\n"
                "Run this app locally to use Ollama."
            )
        else:
            docs = vector_store.similarity_search(user_question, k=3)
            context = "\n\n".join(doc.page_content for doc in docs)

            prompt = f"""
Answer the question ONLY using the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{user_question}
"""

            response = llm.invoke(prompt)
            st.subheader("Answer")
            st.write(response.content)
