import streamlit as st
import fitz
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
import uuid

st.title("Hybrid RAG - PDF Q&A")
st.sidebar.text_input("Groq API Key", type="password", key="groq_key")

model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("pdf_docs")

uploaded = st.file_uploader("Upload PDF", type="pdf")
if uploaded:
    doc = fitz.open(stream=uploaded.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
    ids = [str(uuid.uuid4()) for _ in chunks]
    embs = model.encode(chunks).tolist()
    collection.add(documents=chunks, embeddings=embs, ids=ids)
    st.success(f"Uploaded {len(chunks)} chunks!")

question = st.text_input("Ask a question about your PDF")
if question:
    q_emb = model.encode(question).tolist()
    results = collection.query(query_embeddings=[q_emb], n_results=2)
    st.subheader("AI Answer:")
    groq_key = st.session_state.get("groq_key", "")
    if groq_key:
        client_groq = Groq(api_key=groq_key)
        context = "\n".join(results['documents'][0])
        prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"
        chat = client_groq.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}]
        )
        st.write(chat.choices[0].message.content)
    else:
        st.warning("Sidebar lo Groq API Key ivvu")