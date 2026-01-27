import streamlit as st
from pypdf import PdfReader
from dotenv import load_dotenv
import os

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI

# =============================
# LOAD ENV (Streamlit Cloud safe)
# =============================
load_dotenv()

# =============================
# STREAMLIT CONFIG
# =============================
st.set_page_config(
    page_title="Chat with Multiple PDFs",
    layout="wide"
)

st.title("📄 Chat with Multiple PDFs")

# =============================
# OPENAI LLM (CLOUD)
# =============================
llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0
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
