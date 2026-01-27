import streamlit as st
from pypdf import PdfReader
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

# Load env (not required for offline but safe)
load_dotenv()

st.set_page_config(page_title="Chat with PDFs (Offline)", layout="wide")
st.title("📄 Chat with Multiple PDFs (Offline – Ollama)")

# Initialize LLM (OFFLINE)
llm = ChatOllama(
    model="llama3",
    temperature=0.2
)

# Upload PDFs
uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    text = ""

    for uploaded_file in uploaded_files:
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    st.success("PDFs loaded successfully")

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(text)
    st.write(f"Chunks created: {len(chunks)}")

    # Create embeddings + FAISS
    embeddings = HuggingFaceEmbeddings()
    vector_store = FAISS.from_texts(chunks, embeddings)
    st.success("Vector store ready")

    # Ask question
    st.subheader("Ask a question")
    user_question = st.text_input("Enter your question")

    if user_question:
        docs = vector_store.similarity_search(user_question, k=3)
        context = "\n\n".join([doc.page_content for doc in docs])

        prompt = f"""
        Answer ONLY using the context below.
        If the answer is not in the context, say "I don't know".

        Context:
        {context}

        Question:
        {user_question}
        """

        response = llm.predict(prompt)

        st.subheader("Answer")
        st.write(response)
