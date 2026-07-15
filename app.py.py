import streamlit as st
import os
from src.embedder import build_vector_store
from src.rag_chain import load_rag_chain

st.set_page_config(page_title="SmartRetail Support AI", layout="centered")
st.title("🛍️ SmartRetail Customer Support AI")
st.subheader("Powered by Llama 3.2 & RAG Architecture")

# Database initialization toggle
DB_FAISS_PATH = os.path.join(os.path.dirname(__file__), 'vectorstore', 'db_faiss')
if not os.path.exists(DB_FAISS_PATH):
    with st.spinner("Initializing Vector Database from store documents..."):
        build_vector_store()
    st.success("Database Initialized!")

# Load the AI pipeline
@st.cache_resource
def get_chain():
    return load_rag_chain()

try:
    qa_pipeline = get_chain()
except Exception as e:
    st.error(f"Failed to start system: {e}. Please ensure Ollama is running 'llama3.2'")
    st.stop()

# User Interaction UI
user_query = st.text_input("Ask a question about store returns, shipping, or loyalty rewards:")

if user_query:
    with st.spinner("Searching knowledge base and generating response..."):
        response = qa_pipeline.invoke({"query": user_query})
        
        st.markdown("### 🤖 Assistant Response:")
        st.write(response["result"])
        
        # Expandable window to verify source documents transparency
        with st.expander("🔍 View Verifiable Data Sources Used"):
            for doc in response["source_documents"]:
                st.caption(f"Source Content: {doc.page_content}")