import streamlit as st
from pypdf import PdfReader
from dotenv import load_dotenv
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# =============================
# CONFIG
# =============================
USE_OLLAMA = False  # True = Local Ollama | False = OpenAI (for deployment)

# Load environment variables
load_dotenv()

# =============================
# LLM SETUP
# =============================
if USE_OLLAMA:
    from langchain_ollama import ChatOllama
    llm = ChatOllama(
        model="llama3",
        temperature=0
    )
else:
    from langchain.chat_models import ChatOpenAI
    llm = ChatOpenAI(
        model_name="gpt-3.5-turbo",
        temperature=0
    )

# =============================
# STREAMLIT UI
# =============================
st.set_page_config(page_title="Chat with Multiple PDFs", layout="wide")
st.title("📄 Chat with Multiple PDFs (LLM + FAISS)")

# -----------------------------
# STEP 1: Upload PDFs
# -----------------------------
uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    # -----------------------------
    # STEP 2: Read all PDFs
    # -----------------------------
    text = ""

    for uploaded_file in uploaded_files:
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    st.success("PDFs loaded successfully")

    # -----------------------------
    # STEP 3: Split into chunks
    # -----------------------------
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_text(text)
    st.write(f"Number of text chunks: {len(chunks)}")

    # -----------------------------
    # STEP 4: Create embeddings + FAISS
    # -----------------------------
    embeddings = HuggingFaceEmbeddings()
    vector_store = FAISS.from_texts(chunks, embeddings)

    st.success("FAISS vector store created")
    st.write(f"Documents in vector store: {len(vector_store.docstore._dict)}")

    # -----------------------------
    # STEP 5: Ask Question
    # -----------------------------
    st.subheader("Ask a question from the PDFs")
    user_question = st.text_input("Enter your question")

    if user_question:
        retrieved_docs = vector_store.similarity_search(
            user_question,
            k=3
        )

        context = "\n\n".join([doc.page_content for doc in retrieved_docs])

        prompt = f"""
        Answer the question ONLY using the context below.
        If the answer is not in the context, say "I don't know".

        Context:
        {context}

        Question:
        {user_question}
        """

        response = llm.predict(prompt)

        st.subheader("Answer")
        st.write(response)
