import os
import streamlit as st
import pdfplumber
from dotenv import load_dotenv
import google.generativeai as genai
import numpy as np
import faiss
from io import BytesIO
import hashlib
from sentence_transformers import SentenceTransformer
import pickle

# ------------------ CONFIG ------------------
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

st.set_page_config(page_title="PDF Chatbot", page_icon="📄")
st.title("📄 Chat with your PDF (Gemini + Local RAG)")

# ------------------ EMBEDDING MODEL ------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

embedding_model = load_embedding_model()

# ------------------ PDF EXTRACTION ------------------
def extract_text_from_pdf(pdf_file):
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()

# ------------------ CHUNKING ------------------
def split_text_into_chunks(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))

    return chunks

# ------------------ EMBEDDINGS ------------------
def get_embedding(text):
    return embedding_model.encode([text])[0].astype(np.float32)

# ------------------ VECTOR STORE ------------------
def build_vector_store(chunks):
    embeddings = np.array([get_embedding(c) for c in chunks])
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index

# ------------------ SEARCH ------------------
def search_similar_chunks(query, index, chunks, top_k=7):
    query_vec = get_embedding(query)
    distances, indices = index.search(np.array([query_vec]), top_k)
    return [chunks[i] for i in indices[0] if i < len(chunks)]

# ------------------ GEMINI ------------------
def ask_gemini(question, context_chunks):
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are a helpful assistant.

Use the context below to answer the question.
- If partially available, infer carefully.
- If not available, say you don’t know.

Context:
{context}

Question: {question}

Answer:
"""

    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text

# ------------------ PROCESS PDF ------------------
@st.cache_data
def process_pdf(file_id, file_bytes):
    cache_path = f"./cache/{file_id}.pkl"
    os.makedirs("./cache", exist_ok=True)

    # ✅ FIXED: Always return 3 values
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            index, chunks = pickle.load(f)
        return index, chunks, None

    pdf_file = BytesIO(file_bytes)

    text = extract_text_from_pdf(pdf_file)
    if not text:
        return None, None, "❌ No readable text found (maybe scanned PDF)"

    chunks = split_text_into_chunks(text)
    if not chunks:
        return None, None, "❌ Failed to create chunks"

    index = build_vector_store(chunks)

    with open(cache_path, "wb") as f:
        pickle.dump((index, chunks), f)

    return index, chunks, None

# ------------------ UI ------------------
uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    pdf_bytes = uploaded_file.getvalue()
    file_id = hashlib.md5(uploaded_file.name.encode() + pdf_bytes).hexdigest()

    with st.spinner("Processing PDF..."):
        index, chunks, error = process_pdf(file_id, pdf_bytes)

    if error:
        st.error(error)
        st.stop()

    st.success(f"✅ Ready! {len(chunks)} chunks loaded")

    # DEBUG PANEL
    with st.expander("🔍 Debug: Extracted Text Sample"):
        st.write(chunks[0][:500])

    # CHAT HISTORY
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # USER INPUT
    if question := st.chat_input("Ask something about your PDF"):
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                relevant_chunks = search_similar_chunks(question, index, chunks)

                # DEBUG CONTEXT
                with st.expander("📖 Retrieved Chunks"):
                    for i, chunk in enumerate(relevant_chunks):
                        st.write(f"Chunk {i+1}: {chunk[:300]}...")

                if not relevant_chunks:
                    answer = "❌ No relevant information found."
                else:
                    answer = ask_gemini(question, relevant_chunks)

                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})